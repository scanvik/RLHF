"""Regression tests for SSRF protection, safe checkpoint loading, API auth, and atomic state."""

import asyncio
import os
import socket
import subprocess
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import torch
from fastapi.testclient import TestClient

from apps.server import create_app
from apps.serving_manager import ModelServingManager
from core.schemas import ScrapedDocumentSchema
from evaluation.rollback_orchestrator import RollbackOrchestrator
from ingestion.provenance import ProvenanceLogger
from ingestion.router import IngestionRouter, QueryIntent
from ingestion.sources.base import canonicalize_url, is_safe_public_url
from ingestion.sources.crawler import MAX_RESPONSE_BYTES, SitemapCrawlerSource
from ingestion.sources.openstreetmap import OpenStreetMapSource
from ingestion.sources.wikipedia import WikipediaSource
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from retrieval import RetrievalDocument
from training.m1_bigram.tokenizer import CharTokenizer
from training.m1_transformer.config import GPTConfig
from training.m1_transformer.generate import generate_text
from training.m1_transformer.model import MiniGPT
from training.m3_sft.hf_worker import HuggingFaceLoRAWorker
from training.m5_preference.critic import CriticModel
from training.m5_preference.dpo_trainer import DPOTrainer
from training.m5_preference.grpo_trainer import GRPOTrainer
from training.m5_preference.ppo_trainer import PPOTrainer
from training.m5_preference.reward_model import RewardModel
from training.m5_preference.reward_trainer import RewardTrainer


class _FakeStreamResponse:
    def __init__(self, status_code=200, headers=None, chunks=None, encoding="utf-8"):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.encoding = encoding

    async def aiter_bytes(self, chunk_size=None):
        for chunk in self._chunks:
            yield chunk


class _FakeStreamClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requested_urls = []

    @asynccontextmanager
    async def stream(self, method, url):
        self.requested_urls.append(url)
        yield self._responses.pop(0)


class TestSecurityHardening(unittest.TestCase):
    """Verify SSRF guards, weights_only checkpoints, admin auth, and symlink-safe state."""

    def test_canonicalize_url_strict_host_userinfo_and_scheme_ports(self):
        self.assertIsNone(canonicalize_url("https://"))
        self.assertIsNone(canonicalize_url("https://user:pass@example.com/docs"))
        self.assertEqual(canonicalize_url("https://example.com:80/a"), "https://example.com:80/a")
        self.assertEqual(canonicalize_url("http://example.com:443/a"), "http://example.com:443/a")
        self.assertEqual(canonicalize_url("http://example.com:80/a"), "http://example.com/a")
        self.assertEqual(canonicalize_url("https://example.com:443/a"), "https://example.com/a")

    def test_is_safe_public_url_blocks_private_loopback_metadata_and_ipv6_mapped(self):
        unsafe_urls = [
            "http://127.0.0.1:11434/api/tags",
            "http://10.0.0.1/internal",
            "http://192.168.1.10/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:8000/status",
            "http://[::ffff:127.0.0.1]/secret",
            "http://[64:ff9b::127.0.0.1]/nat64",
            "http://224.0.0.1/multicast",
            "http://localhost:8000/health",
            "http://service.internal/docs",
            "http://printer.local/docs",
            "file:///etc/passwd",
            "https://user@93.184.216.34/page",
        ]
        for url in unsafe_urls:
            self.assertFalse(is_safe_public_url(url), msg=f"Expected unsafe URL blocked: {url}")

        self.assertTrue(is_safe_public_url("https://93.184.216.34/page"))

        fake_public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        fake_private_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with patch("ingestion.sources.base.socket.getaddrinfo", return_value=fake_public_dns):
            self.assertTrue(is_safe_public_url("https://docs.example.org/guide"))
        with patch("ingestion.sources.base.socket.getaddrinfo", return_value=fake_private_dns):
            self.assertFalse(is_safe_public_url("https://rebind.example.org/guide"))

    def test_crawler_blocks_ssrf_redirect_binary_type_and_oversized_body(self):
        crawler = SitemapCrawlerSource()
        fake_public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        # 1. Redirect from public host to loopback IP must be blocked before fetching target
        redirect_client = _FakeStreamClient(
            [
                _FakeStreamResponse(
                    status_code=302,
                    headers={"location": "http://127.0.0.1:11434/api/tags"},
                )
            ]
        )
        with patch("ingestion.sources.base.socket.getaddrinfo", return_value=fake_public_dns):
            doc = asyncio.run(crawler.fetch_single_url(redirect_client, "https://docs.example.org/go"))
        self.assertIsNone(doc)
        self.assertEqual(redirect_client.requested_urls, ["https://docs.example.org/go"])

        # 2. Disallowed Content-Type is rejected
        pdf_client = _FakeStreamClient(
            [
                _FakeStreamResponse(
                    status_code=200,
                    headers={"content-type": "application/pdf"},
                    chunks=[b"%PDF-1.7"],
                )
            ]
        )
        with patch("ingestion.sources.base.socket.getaddrinfo", return_value=fake_public_dns):
            doc = asyncio.run(crawler.fetch_single_url(pdf_client, "https://docs.example.org/file"))
        self.assertIsNone(doc)

        # 3. Streamed response exceeding MAX_RESPONSE_BYTES is aborted
        huge_chunk = b"a" * (MAX_RESPONSE_BYTES + 1)
        huge_client = _FakeStreamClient(
            [
                _FakeStreamResponse(
                    status_code=200,
                    headers={"content-type": "text/html"},
                    chunks=[huge_chunk],
                )
            ]
        )
        with patch("ingestion.sources.base.socket.getaddrinfo", return_value=fake_public_dns):
            doc = asyncio.run(crawler.fetch_single_url(huge_client, "https://docs.example.org/huge"))
        self.assertIsNone(doc)

    def test_router_drops_disallowed_urls_without_raw_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prov = ProvenanceLogger(manifest_path=str(Path(tmpdir) / "manifest.jsonl"), auto_load=False)
            router = IngestionRouter(provenance_logger=prov)
            bad_doc = ScrapedDocumentSchema(
                url="https://example.org/manual.pdf",
                raw_html="pdf bytes",
                clean_markdown="Some text",
            )
            router.ddg_source.fetch = AsyncMock(return_value=[bad_doc])
            _, docs = asyncio.run(
                router.route_and_fetch("random topic", forced_intent=QueryIntent.GENERAL_WEB)
            )
            self.assertEqual(docs, [])

    def test_wikipedia_encodes_slash_and_rejects_traversal(self):
        wiki = WikipediaSource()
        mock_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "{}"
        mock_resp.json.return_value = {
            "title": "TCP/IP",
            "extract": "Internet protocol suite overview.",
            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/TCP%2FIP"}},
        }
        mock_client.get = AsyncMock(return_value=mock_resp)

        # Traversal rejected without issuing HTTP request
        self.assertIsNone(asyncio.run(wiki._fetch_summary(mock_client, "../../api/rest_v1/feed")))
        self.assertIsNone(asyncio.run(wiki._fetch_summary(mock_client, "..\\secret")))
        mock_client.get.assert_not_called()

        # Legitimate slash title percent-encodes '/'
        doc = asyncio.run(wiki._fetch_summary(mock_client, "TCP/IP"))
        self.assertIsNotNone(doc)
        requested_url = mock_client.get.call_args.args[0]
        self.assertTrue(requested_url.endswith("/TCP%2FIP"))

    def test_openstreetmap_overpass_rejects_ql_injection(self):
        osm = OpenStreetMapSource()
        mock_client = AsyncMock()
        for bad_tag in ('amenity"];out;node["x', '"amenity"="cafe\nnode[x]"', '"unclosed'):
            docs = asyncio.run(osm._fetch_overpass(mock_client, bad_tag, max_results=5))
            self.assertEqual(docs, [])
        mock_client.post.assert_not_called()

    def test_all_checkpoints_roundtrip_with_weights_only_true(self):
        vocab = "abcdefghijklmnopqrstuvwxyz \n"
        tokenizer = CharTokenizer(vocab)
        cfg = GPTConfig(block_size=16, vocab_size=tokenizer.vocab_size, n_layer=1, n_head=2, d_model=16, dropout=0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # 1. MiniGPT checkpoint saved with dict config loads cleanly via generate_text (weights_only=True)
            gpt = MiniGPT(cfg)
            gpt_ckpt = root / "minigpt.pt"

            torch.save(
                {
                    "config": asdict(cfg),
                    "model_state_dict": gpt.state_dict(),
                    "vocab": tokenizer.vocab,
                    "final_val_loss": 1.0,
                },
                gpt_ckpt,
            )
            generated = generate_text(gpt_ckpt, prompt="abc", max_new_tokens=4)
            self.assertGreaterEqual(len(generated), 3)

            # 2. RewardTrainer
            rm_trainer = RewardTrainer(RewardModel(MiniGPT(cfg)), device="cpu")
            rm_path = root / "rm.pt"
            rm_trainer.save_checkpoint(rm_path)
            rm_trainer.load_checkpoint(rm_path)

            # 3. DPOTrainer
            dpo_trainer = DPOTrainer(MiniGPT(cfg), device="cpu")
            dpo_path = root / "dpo.pt"
            dpo_trainer.save_checkpoint(dpo_path)
            dpo_trainer.load_checkpoint(dpo_path)

            # 4. PPOTrainer
            ppo_trainer = PPOTrainer(MiniGPT(cfg), CriticModel(MiniGPT(cfg)), device="cpu")
            ppo_path = root / "ppo.pt"
            ppo_trainer.save_checkpoint(ppo_path)
            ppo_trainer.load_checkpoint(ppo_path)

            # 5. GRPOTrainer
            grpo_trainer = GRPOTrainer(MiniGPT(cfg), device="cpu")
            grpo_path = root / "grpo.pt"
            grpo_trainer.save_checkpoint(grpo_path)
            grpo_trainer.load_checkpoint(grpo_path)

    def test_hf_worker_rejects_invalid_ollama_url(self):
        with self.assertRaises(ValueError):
            HuggingFaceLoRAWorker(corpus_path=Path("unused.jsonl"), ollama_url="file:///etc/passwd")
        with self.assertRaises(ValueError):
            HuggingFaceLoRAWorker(corpus_path=Path("unused.jsonl"), ollama_url="http://localhost:11434\nSYSTEM pwn")

    def test_server_optional_api_key_auth_query_cap_and_generic_500(self):
        orch = ContinualLearningOrchestrator(active_model="v1", anchor_model="v0")
        orch.candidate_model = "v2"
        orch.retriever.add_document(
            RetrievalDocument(doc_id="d1", text="DPO removes the reward model.", url="https://example.org/dpo")
        )
        mgr = ModelServingManager(active_model="v1", anchor_model="v0", model_version=1)
        app = create_app(orchestrator=orch, serving_manager=mgr)
        client = TestClient(app)

        with patch.dict(os.environ, {"API_KEY": "super-secret-key"}):
            # Health remains open
            self.assertEqual(client.get("/health").status_code, 200)

            # Oversized query rejected with 422
            self.assertEqual(client.post("/query", json={"query": "x" * 5000}).status_code, 422)

            # Mutating endpoints require valid key
            for path, payload in [
                ("/trigger_learning", {"force": True}),
                ("/models/promote", {"version": 2}),
                ("/models/rollback", None),
            ]:
                self.assertEqual(client.post(path, json=payload).status_code, 401)
                self.assertEqual(
                    client.post(path, json=payload, headers={"X-API-Key": "wrong"}).status_code,
                    401,
                )

            # Valid X-API-Key and Authorization: Bearer succeed
            self.assertEqual(
                client.post("/models/promote", json={"version": 2}, headers={"X-API-Key": "super-secret-key"}).status_code,
                200,
            )
            self.assertEqual(
                client.post(
                    "/models/rollback",
                    headers={"Authorization": "Bearer super-secret-key"},
                ).status_code,
                200,
            )

        # Internal exception detail is NOT leaked in 500 response
        with patch.object(orch, "process_query", side_effect=RuntimeError("secret_db_path=/var/private")):
            resp = client.post("/query", json={"query": "trigger error"})
            self.assertEqual(resp.status_code, 500)
            self.assertEqual(resp.json()["detail"], "Internal server error.")
            self.assertNotIn("secret_db_path", resp.text)

    def test_run_tunnel_refuses_unauthenticated_exposure_without_api_key(self):
        script = Path(__file__).resolve().parent.parent / "scripts" / "run_tunnel.sh"
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        res = subprocess.run(["bash", str(script), "8000"], env=env, capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("API_KEY", res.stderr)

    def test_rollback_orchestrator_symlink_safety_corrupt_quarantine_and_empty_anchor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            meta_dir = root / "meta"
            meta_dir.mkdir()
            victim = root / "victim.txt"
            victim.write_text("do-not-overwrite", encoding="utf-8")

            # Place a symlink at the legacy predictable .tmp filename
            legacy_tmp = meta_dir / "active_deployment.json.tmp"
            legacy_tmp.symlink_to(victim)

            orch = RollbackOrchestrator(metadata_dir=meta_dir)
            # Rolling back before registering an anchor must fail closed
            with self.assertRaises(RuntimeError):
                orch.rollback_to_anchor()

            # Control characters in checkpoint path are rejected
            with self.assertRaises(ValueError):
                orch.register_golden_anchor("anchor", "/tmp/bad\npath.pt")

            # Normal registration must not touch the symlink target
            orch.register_golden_anchor("anchor_v1", str(root / "anchor.pt"))
            self.assertEqual(victim.read_text(encoding="utf-8"), "do-not-overwrite")
            self.assertFalse((meta_dir / "active_deployment.json").is_symlink())

            # Corrupt state file is quarantined rather than silently erased
            (meta_dir / "active_deployment.json").write_text("{corrupt json", encoding="utf-8")
            RollbackOrchestrator(metadata_dir=meta_dir)
            quarantined = list(meta_dir.glob("active_deployment.json.corrupt.*"))
            self.assertEqual(len(quarantined), 1)
            self.assertEqual(quarantined[0].read_text(encoding="utf-8"), "{corrupt json")


if __name__ == "__main__":
    unittest.main()
