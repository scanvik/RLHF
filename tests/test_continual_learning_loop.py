"""Regression tests for end-to-end continual learning loop, review API, curation, and routing."""

from __future__ import annotations

import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from apps.learning_jobs import LearningJobManager
from apps.live_knowledge import LiveKnowledgeService
from apps.server import create_app
from apps.serving_manager import ModelServingManager
from core.schemas import ScrapedDocumentSchema
from curation.filters import C4QualityFilter
from evaluation.benchmark_suite import GoldenBenchmarkSuite
from ingestion.router import QueryIntent, classify_intent
from ingestion.sources.openstreetmap import OpenStreetMapSource
from ingestion.sources.wikipedia import WikipediaSource
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from retrieval.hybrid import HybridRetriever
from training.m3_sft.hf_worker import _read_web_examples


class TestSupervisionReviewAndRollbackSafety(unittest.TestCase):
    def _sample_article(self) -> str:
        return " ".join(
            [
                "Direct Preference Optimization aligns language models directly on pairwise preference data.",
                "Instead of fitting a standalone reward model and running actor-critic rollouts,",
                "it optimizes a closed-form classification objective relative to a frozen reference policy.",
                "Each training pair compares a preferred assistant answer against a rejected answer.",
                "This formulation lowers training variance and simplifies distributed optimization.",
                "Curated provenance metadata keeps every training passage traceable to its original URL.",
                "Human review attaches concise grounded question-answer supervision before fine-tuning.",
            ]
        )

    def test_knowledge_review_endpoints_unblock_hf_worker_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orch = ContinualLearningOrchestrator(active_model="qwen2.5:0.5b")
            mgr = ModelServingManager(active_model="qwen2.5:0.5b", anchor_model="qwen2.5:0.5b")
            service = LiveKnowledgeService(
                orch.retriever,
                corpus_path=root / "corpus.jsonl",
                provenance_path=root / "provenance.jsonl",
            )
            doc = ScrapedDocumentSchema(
                url="https://example.test/dpo-guide",
                raw_html=self._sample_article(),
                clean_markdown=self._sample_article(),
            )
            service.router.route_and_fetch = AsyncMock(
                return_value=(QueryIntent.ACADEMIC_RESEARCH, [doc])
            )
            asyncio.run(service.collect_and_index("Direct Preference Optimization"))

            app = create_app(orchestrator=orch, serving_manager=mgr, live_knowledge=service)
            client = TestClient(app)

            # Before review: record is listed as unreviewed and HF worker sees 0 supervised pairs
            res_list = client.get("/knowledge/records", params={"status": "unreviewed"})
            self.assertEqual(res_list.status_code, 200)
            records = res_list.json()["records"]
            self.assertEqual(len(records), 1)
            self.assertEqual(res_list.json()["supervision"], {"total": 1, "reviewed": 0, "unreviewed": 1})
            self.assertEqual(_read_web_examples(service.corpus_path), [])
            sha = records[0]["sha256_hash"]

            # Invalid filter, unknown hash, verbatim copy, and benchmark leak are all rejected
            self.assertEqual(client.get("/knowledge/records", params={"status": "bogus"}).status_code, 400)
            self.assertEqual(
                client.post(
                    "/knowledge/review",
                    json={"sha256_hash": "deadbeef", "instruction": "Q?", "answer": "A."},
                ).status_code,
                404,
            )
            self.assertEqual(
                client.post(
                    "/knowledge/review",
                    json={
                        "sha256_hash": sha,
                        "instruction": "Summarize DPO.",
                        "answer": self._sample_article(),
                    },
                ).status_code,
                422,
            )
            leaked_ctx = GoldenBenchmarkSuite.load_default_suite().cases[0].ground_truth_context
            self.assertEqual(
                client.post(
                    "/knowledge/review",
                    json={
                        "sha256_hash": sha,
                        "instruction": "Explain Baur-Strassen.",
                        "answer": leaked_ctx,
                    },
                ).status_code,
                422,
            )

            # Valid review persists atomically and unlocks HuggingFaceLoRAWorker
            res_review = client.post(
                "/knowledge/review",
                json={
                    "sha256_hash": sha,
                    "instruction": "How does DPO simplify preference alignment?",
                    "answer": "DPO optimizes a closed-form objective directly on preference pairs without a separate reward model.",
                },
            )
            self.assertEqual(res_review.status_code, 200)
            self.assertEqual(res_review.json()["status"], "REVIEWED")
            self.assertEqual(res_review.json()["supervision"], {"total": 1, "reviewed": 1, "unreviewed": 0})
            self.assertEqual(client.get("/status").json()["supervision"]["reviewed"], 1)

            examples = _read_web_examples(service.corpus_path)
            self.assertEqual(len(examples), 1)
            prompt, answer = examples[0]
            self.assertIn("How does DPO simplify preference alignment?", prompt)
            self.assertTrue(answer.endswith("Source: https://example.test/dpo-guide"))

    def test_rollback_during_inflight_training_blocks_stale_promotion_and_caps_jobs(self):
        started = threading.Event()
        release = threading.Event()

        class _SlowApprovingWorker:
            def train_evaluate_and_package(self, baseline_model=None):
                started.set()
                release.wait(timeout=5)
                return {
                    "status": "APPROVED",
                    "ollama_model": "rlhf-candidate-stale",
                    "baseline_model": baseline_model,
                }

        orch = ContinualLearningOrchestrator(active_model="v1-model", anchor_model="anchor-model")
        mgr = ModelServingManager(active_model="v1-model", anchor_model="anchor-model", model_version=1)
        jobs = LearningJobManager(max_jobs=3)

        class _ReadyKnowledge:
            replay_buffer = MagicMock(get_stats=lambda: {"web_count": 5, "anchor_count": 3})

        app = create_app(
            orchestrator=orch,
            serving_manager=mgr,
            live_knowledge=_ReadyKnowledge(),
            training_worker=_SlowApprovingWorker(),
            learning_jobs=jobs,
        )
        client = TestClient(app)

        trigger = client.post("/trigger_learning", json={"force": True})
        self.assertEqual(trigger.status_code, 200)
        job_id = trigger.json()["job_id"]
        self.assertTrue(started.wait(timeout=2))

        # Operator triggers emergency rollback while training is still running
        rb = client.post("/models/rollback")
        self.assertEqual(rb.status_code, 200)
        self.assertEqual(mgr.model_version, 0)
        self.assertEqual(mgr.get_active_model(), "anchor-model")

        # Training finishes after rollback -> must NOT overwrite anchor
        release.set()
        deadline = time.monotonic() + 2
        job = None
        while time.monotonic() < deadline:
            job = client.get(f"/learning/jobs/{job_id}").json()
            if job["status"] not in {"QUEUED", "RUNNING"}:
                break
            time.sleep(0.01)

        self.assertEqual(job["status"], "BLOCKED")
        self.assertEqual(job["result"]["reason"], "SUPERSEDED_BY_ROLLBACK")
        self.assertEqual(mgr.model_version, 0)
        self.assertEqual(mgr.get_active_model(), "anchor-model")

        # Verify max_jobs cap evicts oldest completed jobs
        for _ in range(5):
            jid, _ = jobs.submit(lambda: {"status": "BLOCKED"}, lambda _m: 1)
            end = time.monotonic() + 2
            while time.monotonic() < end and jobs.active_job_id() is not None:
                time.sleep(0.005)
        self.assertLessEqual(len(jobs._jobs), 3)


class TestCurationFiltersRoutingAndClustering(unittest.TestCase):
    def test_c4_filter_accepts_wikipedia_and_osm_and_rejects_multiword_loops(self):
        filt = C4QualityFilter()

        # 1. WikipediaSource output with italic description subtitle
        wiki = WikipediaSource()
        mock_client = AsyncMock()
        mock_resp = MagicMock(status_code=200, text="{}")
        mock_resp.json.return_value = {
            "title": "Transformer (deep learning architecture)",
            "description": "Deep learning architecture based on self-attention",
            "extract": (
                "A transformer is a deep learning architecture developed by researchers at Google "
                "and is based on the multi-head attention mechanism proposed in 2017. "
                "Input text is converted into numerical tokens, and each token is mapped to a dense "
                "vector through an embedding table. At every layer, tokens exchange information "
                "across the context window in parallel without sequential recurrence."
            ),
            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Transformer"}},
        }
        mock_client.get = AsyncMock(return_value=mock_resp)
        wiki_doc = asyncio.run(wiki._fetch_summary(mock_client, "Transformer"))
        ok_wiki, reason_wiki, _ = filt.evaluate(wiki_doc.clean_markdown)
        self.assertTrue(ok_wiki, f"Wikipedia doc rejected: {reason_wiki}")

        # 2. OpenStreetMapSource output with address and surrounding POIs
        osm = OpenStreetMapSource()
        osm_client = AsyncMock()
        osm_client.post = AsyncMock(
            return_value=MagicMock(
                status_code=200,
                json=lambda: {
                    "elements": [
                        {"tags": {"name": f"Landmark {i}", "tourism": "attraction"}}
                        for i in range(10)
                    ]
                },
            )
        )
        place = {
            "display_name": "Eiffel Tower, 5, Avenue Anatole France, 7th Arrondissement, Paris, France",
            "lat": "48.8583701",
            "lon": "2.2944813",
            "type": "attraction",
            "class": "tourism",
            "osm_type": "way",
            "osm_id": 5013364,
            "boundingbox": ["48.8574", "48.8592", "2.2933", "2.2956"],
            "address": {"city": "Paris", "state": "Ile-de-France", "country": "France"},
        }
        osm_doc = asyncio.run(osm._process_place(osm_client, place))
        ok_osm, reason_osm, _ = filt.evaluate(osm_doc.clean_markdown)
        self.assertTrue(ok_osm, f"OSM doc rejected: {reason_osm}")

        # Bullet-wrapped SEO spam with zero prose must still be rejected
        bullet_spam = "# Deals\n" + "\n".join(
            f"- cheap shoes discount footwear sale promo item{i} brand{i} deal{i}"
            for i in range(10)
        )
        ok_spam, reason_spam, _ = filt.evaluate(bullet_spam)
        self.assertFalse(ok_spam)
        self.assertIn("LOW_STOPWORD_DENSITY", reason_spam)

        # 3. Degenerate multi-word loops must be rejected
        for loop in ("the loop " * 60 + ".", "the model is a test " * 20 + "."):
            ok_loop, reason_loop, _ = filt.evaluate(loop)
            self.assertFalse(ok_loop)
            self.assertIn("EXCESSIVE_NGRAM_REPETITION", reason_loop)

    def test_intent_router_prioritizes_academic_and_ignores_hyphenated_near(self):
        self.assertNotEqual(
            classify_intent("How does MinHash LSH detect near-duplicate documents?"),
            QueryIntent.MAP_GEOSPATIAL,
        )
        self.assertEqual(
            classify_intent("arxiv paper on near-duplicate detection and topological quantum qubits"),
            QueryIntent.ACADEMIC_RESEARCH,
        )
        self.assertEqual(
            classify_intent("Pre-LN residual highway transformer architecture"),
            QueryIntent.ACADEMIC_RESEARCH,
        )
        self.assertEqual(
            classify_intent("restaurants near Eiffel Tower"),
            QueryIntent.MAP_GEOSPATIAL,
        )

    def test_deferred_lsh_allows_cluster_deduplicator_to_elect_higher_quality_canonical(self):
        shared_body = (
            "Transformers rely on multi-head self-attention mechanisms to project sequence tokens "
            "into query, key, and value subspaces in parallel. Scaling dot products by one over "
            "the square root of head dimension preserves unit variance and prevents softmax "
            "saturation during backpropagation across deep layers. Empirical evaluations confirm "
            "faster convergence and stronger representation quality across language benchmarks."
        )
        # Shorter, slightly noisier duplicate arrives FIRST
        doc_first = ScrapedDocumentSchema(
            url="https://blog.test/brief",
            raw_html=shared_body,
            clean_markdown=shared_body,
        )
        # Higher-quality, richer near-duplicate arrives SECOND
        richer_body = (
            f"{shared_body} In addition to this, residual connections and pre-layer normalization "
            "help to stabilize the flow of gradients through very deep stacks when they are trained."
        )
        doc_better = ScrapedDocumentSchema(
            url="https://arxiv.test/canonical",
            raw_html=richer_body,
            clean_markdown=richer_body,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = LiveKnowledgeService(
                HybridRetriever(),
                corpus_path=root / "corpus.jsonl",
                provenance_path=root / "provenance.jsonl",
            )
            service.curation.minhash_lsh.threshold = 0.65
            service.router.route_and_fetch = AsyncMock(
                return_value=(QueryIntent.ACADEMIC_RESEARCH, [doc_first, doc_better])
            )
            res = asyncio.run(service.collect_and_index("Transformer attention"))

            self.assertEqual(res["accepted"], 2)
            self.assertEqual(res["cluster_stats"]["multi_doc_clusters"], 1)
            self.assertEqual(res["cluster_stats"]["pruned_duplicates"], 1)
            self.assertEqual(res["indexed"], 1)

            records = service.list_corpus_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["url"], "https://arxiv.test/canonical")

            # Subsequent batch containing the same near-duplicate is rejected against historical LSH
            service.router.route_and_fetch = AsyncMock(
                return_value=(QueryIntent.ACADEMIC_RESEARCH, [doc_first])
            )
            res2 = asyncio.run(service.collect_and_index("Transformer attention repeat"))
            self.assertEqual(res2["indexed"], 0)
            self.assertEqual(res2["filter_stats"]["rejected_near_duplicate"], 1)


if __name__ == "__main__":
    unittest.main()
