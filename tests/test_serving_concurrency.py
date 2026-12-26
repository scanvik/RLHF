"""Regression tests for serving deadlock prevention, L1 cache ordering/epoching, and thread-safe retrieval."""

import asyncio
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import torch
from fastapi.testclient import TestClient

from apps.live_knowledge import LiveKnowledgeService
from apps.server import create_app
from apps.serving_manager import ModelServingManager
from core.schemas import ScrapedDocumentSchema
from ingestion.router import QueryIntent
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from orchestration.semantic_cache import SemanticCache
from retrieval import BM25Index, DenseEmbeddingIndex, HybridRetriever, RetrievalDocument


class _CountingKnowledge:
    def __init__(self, indexed: int = 0):
        self.indexed = indexed
        self.calls: list[str] = []
        self.replay_buffer = SimpleNamespace(get_stats=lambda: {"web_count": 0, "anchor_count": 3})

    async def collect_and_index(self, query: str) -> dict:
        self.calls.append(query)
        return {"indexed": self.indexed, "replay_stats": self.replay_buffer.get_stats()}


class TestServingConcurrencyAndCache(unittest.TestCase):
    """Verify deadlock-free async serving, cache ordering/epoching, and locked retrieval."""

    def test_concurrent_query_and_rollback_do_not_deadlock_event_loop(self):
        """A slow in-flight /query plus concurrent /models/rollback and /health must complete cleanly."""
        started = threading.Event()
        release = threading.Event()

        class SlowV1Model:
            def generate(self, prompt: str) -> str:
                started.set()
                release.wait(timeout=2.0)
                return "Direct Preference Optimization eliminates the reward model [1]."

        class FastAnchorModel:
            def generate(self, prompt: str) -> str:
                return "Anchor answer: Direct Preference Optimization eliminates the reward model [1]."

        orch = ContinualLearningOrchestrator(active_model=SlowV1Model(), anchor_model=FastAnchorModel())
        orch.retriever.add_document(
            RetrievalDocument(
                doc_id="dpo-1",
                text="Direct Preference Optimization eliminates the reward model.",
                url="https://example.org/dpo",
            )
        )
        mgr = ModelServingManager(
            active_model=orch.active_model,
            anchor_model=orch.anchor_model,
            model_version=1,
        )
        app = create_app(orchestrator=orch, serving_manager=mgr)

        async def run_scenario():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                query_task = asyncio.create_task(
                    client.post("/query", json={"query": "How does DPO work?", "top_k": 1})
                )
                # Wait until SlowV1Model is actively inside mgr.read_context() in the threadpool
                await asyncio.to_thread(started.wait, 2.0)
                self.assertTrue(started.is_set())

                # Start rollback concurrently while reader is active
                rollback_task = asyncio.create_task(client.post("/models/rollback"))
                await asyncio.sleep(0.02)

                # Event loop must stay responsive while rollback waits for in-flight reader
                health_resp = await asyncio.wait_for(client.get("/health"), timeout=1.0)
                self.assertEqual(health_resp.status_code, 200)

                # Release slow reader; both /query and /models/rollback must finish cleanly
                release.set()
                query_resp, rollback_resp = await asyncio.wait_for(
                    asyncio.gather(query_task, rollback_task),
                    timeout=2.0,
                )
                self.assertEqual(query_resp.status_code, 200)
                self.assertEqual(query_resp.json()["model_version"], 1)
                self.assertEqual(rollback_resp.status_code, 200)
                self.assertEqual(rollback_resp.json()["model_version"], 0)

                # Post-rollback query must NOT serve stale V1 cached answer
                after_resp = await client.post("/query", json={"query": "How does DPO work?", "top_k": 1})
                self.assertEqual(after_resp.status_code, 200)
                self.assertFalse(after_resp.json()["cached"])
                self.assertEqual(after_resp.json()["model_version"], 0)
                self.assertIn("Anchor answer", after_resp.json()["response"])

        asyncio.run(run_scenario())

    def test_l1_cache_hit_skips_live_web_scraping_without_double_counting(self):
        class GroundedModel:
            def generate(self, prompt: str) -> str:
                return "DPO aligns models directly from human preferences [1]."

        orch = ContinualLearningOrchestrator(active_model=GroundedModel())
        orch.retriever.add_document(
            RetrievalDocument(
                doc_id="d1",
                text="DPO aligns models directly from human preferences.",
                url="https://example.org/dpo",
            )
        )
        mgr = ModelServingManager(active_model=orch.active_model, anchor_model=orch.active_model)
        knowledge = _CountingKnowledge(indexed=0)
        client = TestClient(create_app(orchestrator=orch, serving_manager=mgr, live_knowledge=knowledge))

        r1 = client.post("/query", json={"query": "How does DPO align models?", "top_k": 1})
        self.assertEqual(r1.status_code, 200)
        self.assertFalse(r1.json()["cached"])
        self.assertEqual(len(knowledge.calls), 1)

        r2 = client.post("/query", json={"query": "How does DPO align models?", "top_k": 1})
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["cached"])
        self.assertEqual(r2.json()["response"], r1.json()["response"])
        # Second request hit L1 cache and skipped live web scraping
        self.assertEqual(len(knowledge.calls), 1)
        self.assertEqual(orch.total_queries_served, 2)
        stats = orch.semantic_cache.get_stats()
        self.assertEqual(stats["total_lookups"], 2)
        self.assertEqual(stats["total_hits"], 1)
        self.assertEqual(stats["total_misses"], 1)

    def test_in_flight_query_cannot_repoison_cache_after_rollback(self):
        entered = threading.Event()
        proceed = threading.Event()

        orch = ContinualLearningOrchestrator(active_model="v1", anchor_model="v0")
        orch.retriever.add_document(
            RetrievalDocument(doc_id="d1", text="LoRA freezes pretrained weights.", url="https://example.org/lora")
        )

        def slow_gen(query, evidence, model):
            entered.set()
            proceed.wait(timeout=2.0)
            return "LoRA freezes pretrained weights [1]."

        result_holder = {}

        def run_query():
            result_holder["res"] = orch.process_query("Explain LoRA", top_k=1, generator_fn=slow_gen)

        t = threading.Thread(target=run_query)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))

        # Rollback clears cache & increments cache generation while query is still in flight
        orch.rollback_to_anchor(reason="test epoch invalidation")
        proceed.set()
        t.join(timeout=2.0)

        self.assertIn("res", result_holder)
        self.assertEqual(result_holder["res"]["model_version"], 1)
        self.assertIsNone(orch.semantic_cache.lookup("Explain LoRA"))

    def test_empty_evidence_fallback_is_not_cached(self):
        orch = ContinualLearningOrchestrator(active_model="v1")
        r1 = orch.process_query(
            "What is QLoRA?",
            generator_fn=lambda *_: "Should not run",
        )
        self.assertIn("couldn't find source evidence", r1["response"])
        self.assertEqual(len(orch.semantic_cache), 0)

        orch.retriever.add_document(
            RetrievalDocument(doc_id="q1", text="QLoRA quantizes base weights to 4-bit NormalFloat.", url="https://example.org/qlora")
        )
        r2 = orch.process_query(
            "What is QLoRA?",
            generator_fn=lambda *_: "QLoRA quantizes base weights to 4-bit NormalFloat [1].",
        )
        self.assertFalse(r2["cached"])
        self.assertIn("4-bit NormalFloat", r2["response"])

    def test_semantic_cache_validation_nan_guard_deepcopy_and_monotonic_ttl(self):
        with self.assertRaises(ValueError):
            SemanticCache(max_entries=0)

        # NaN embeddings are ignored cleanly without poisoning cache hits
        nan_cache = SemanticCache(embedder=lambda q: torch.tensor([float("nan"), 1.0]))
        self.assertFalse(nan_cache.put("q", "resp"))
        self.assertIsNone(nan_cache.lookup("q"))

        # 1D (dim=1) embeddings do not collapse to 0-D scalar
        one_d = SemanticCache(embedder=lambda q: torch.tensor([1.0]))
        self.assertTrue(one_d.put("hello", "world", metadata={"evidence": [{"doc_id": "1"}]}))
        hit = one_d.lookup("hello")
        self.assertIsNotNone(hit)
        hit[2]["evidence"].append({"doc_id": "mutated"})
        # Cached metadata must remain unmutated
        hit2 = one_d.lookup("hello")
        self.assertEqual(len(hit2[2]["evidence"]), 1)

        # 2D non-vector embeddings and mismatched dimensions are rejected cleanly
        bad_shape_cache = SemanticCache(embedder=lambda q: torch.ones((2, 3)))
        self.assertFalse(bad_shape_cache.put("q", "resp"))
        self.assertIsNone(bad_shape_cache.lookup("q"))

        varying_cache = SemanticCache(
            embedder=lambda q: torch.ones(2) if q == "a" else torch.ones(3)
        )
        self.assertTrue(varying_cache.put("a", "resp_a"))
        self.assertFalse(varying_cache.put("b", "resp_b"))
        self.assertIsNone(varying_cache.lookup("b"))

        # Monotonic TTL expiry
        ttl_cache = SemanticCache(ttl_seconds=0.05)
        self.assertTrue(ttl_cache.put("ephemeral", "value"))
        time.sleep(0.08)
        self.assertIsNone(ttl_cache.lookup("ephemeral"))

    def test_hybrid_retriever_thread_safety_atomicity_and_prepopulated_sync(self):
        # 1. Pre-populated indices sync documents properly
        bm25 = BM25Index()
        dense = DenseEmbeddingIndex(dim=4)
        seed_doc = RetrievalDocument(doc_id="seed", text="seed knowledge text")
        bm25.add_document(seed_doc)
        dense.add_document(seed_doc, embedding=[1.0, 0.0, 0.0, 0.0])
        synced = HybridRetriever(bm25_index=bm25, dense_index=dense)
        self.assertEqual(len(synced), 1)
        self.assertEqual(synced.retrieve("seed", query_embedding=[1.0, 0.0, 0.0, 0.0], top_k=1)[0].doc_id, "seed")

        # 2. Invalid/NaN embedding fails atomically without desyncing BM25 or documents
        with self.assertRaises(ValueError):
            synced.add_document(RetrievalDocument(doc_id="bad", text="bad"), embedding=[float("nan"), 0.0, 0.0, 0.0])
        self.assertNotIn("bad", synced.documents)
        self.assertNotIn("bad", synced.bm25.documents)
        self.assertEqual(len(synced), 1)

        # 2b. 0-D scalar rejected on dim=1, and batch add_documents overwrites existing IDs cleanly
        one_dim = DenseEmbeddingIndex(dim=1)
        with self.assertRaises(ValueError):
            one_dim.add_document(RetrievalDocument(doc_id="s", text="s"), embedding=torch.tensor(1.0))
        one_dim.add_documents(
            [RetrievalDocument(doc_id="a", text="a"), RetrievalDocument(doc_id="b", text="b")],
            embeddings=[[1.0], [-1.0]],
        )
        one_dim.add_documents(
            [RetrievalDocument(doc_id="a", text="a_new"), RetrievalDocument(doc_id="c", text="c")],
            embeddings=[[-1.0], [1.0]],
        )
        self.assertEqual(len(one_dim), 3)
        self.assertEqual(one_dim.documents["a"].text, "a_new")

        # 3. Concurrent reads and writes produce zero race exceptions
        retriever = HybridRetriever()
        retriever.add_document(RetrievalDocument(doc_id="init", text="transformer attention mechanism"))
        errors: list[Exception] = []

        def writer(worker_id: int) -> None:
            try:
                for i in range(25):
                    doc = RetrievalDocument(
                        doc_id=f"w{worker_id}_{i}",
                        text=f"continual learning transformer attention batch {worker_id} item {i}",
                    )
                    retriever.add_document(doc)
                    if i % 5 == 0:
                        retriever.remove_document(doc.doc_id)
            except Exception as exc:
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(40):
                    retriever.retrieve("transformer attention", top_k=3)
            except Exception as exc:
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(writer, wid) for wid in range(4)] + [pool.submit(reader) for _ in range(4)]
            for fut in futures:
                fut.result()

        self.assertEqual(errors, [])

    def test_live_knowledge_skips_corrupt_corpus_lines_and_runs_fetches_concurrently(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus = root / "corpus.jsonl"
            valid = {"url": "https://example.org/ok", "text": "Valid curated document.", "sha256_hash": "hash-ok"}
            wrong_types = {"url": 123, "text": None, "sha256_hash": "bad"}
            corpus.write_text(
                "{truncated json\n" + json.dumps(wrong_types) + "\n" + json.dumps(valid) + "\n",
                encoding="utf-8",
            )

            retriever = HybridRetriever()
            service = LiveKnowledgeService(
                retriever,
                corpus_path=corpus,
                provenance_path=root / "provenance.jsonl",
            )
            self.assertEqual(len(retriever), 1)

            # Verify two concurrent route_and_fetch calls overlap (lock not held across network await)
            active_fetches = 0
            max_concurrent = 0

            async def slow_fetch(query: str, max_results: int = 5):
                nonlocal active_fetches, max_concurrent
                active_fetches += 1
                max_concurrent = max(max_concurrent, active_fetches)
                await asyncio.sleep(0.05)
                active_fetches -= 1
                return QueryIntent.GENERAL_WEB, [
                    ScrapedDocumentSchema(url=f"https://example.org/{query}", raw_html="", clean_markdown="")
                ]

            service.router.route_and_fetch = slow_fetch

            async def run_parallel():
                await asyncio.gather(
                    service.collect_and_index("q1"),
                    service.collect_and_index("q2"),
                )

            asyncio.run(run_parallel())
            self.assertEqual(max_concurrent, 2)


if __name__ == "__main__":
    unittest.main()
