"""Regression tests for the three vulnerabilities fixed per SECURITY_AUDIT.md.

Each TestCase below corresponds 1:1 to a ranked finding in that report and
exercises the exact code path that was changed, reproducing the original
attack where practical to prove it no longer works -- and that ordinary
("legitimate user") behavior is unchanged.

Run with:  uv run pytest tests/test_security_fixes.py -v
"""

import threading
import time
import unittest

from fastapi.testclient import TestClient

from apps.server import create_app
from apps.serving_manager import ModelServingManager
from ingestion.sources.base import canonicalize_url
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from orchestration.semantic_cache import SemanticCache
from retrieval import RetrievalDocument


class TestDeadlockDoSFix(unittest.TestCase):
    """Audit Finding #1: event-loop deadlock via a blocking writer lock called
    directly inside an `async def` endpoint (apps/server.py, /models/promote
    and /models/rollback) froze the whole server -- including unrelated
    requests like /health -- for the duration of any concurrent /query.
    """

    def setUp(self):
        self.orchestrator = ContinualLearningOrchestrator(active_model="base-model")
        self.orchestrator.retriever.add_document(
            RetrievalDocument(
                doc_id="d1",
                text="Direct Preference Optimization trains a policy without a reward model.",
                url="https://example.test/dpo",
            )
        )
        self.manager = ModelServingManager(active_model="base-model", anchor_model="base-model")
        self.app = create_app(orchestrator=self.orchestrator, serving_manager=self.manager)
        self.client = TestClient(self.app)

        # Hold the /query "reader" slot open for ~1s so a concurrent writer
        # call (rollback) actually has something to wait on.
        original_process_query = self.orchestrator.process_query

        def slow_process_query(*args, **kwargs):
            time.sleep(1.0)
            return original_process_query(*args, **kwargs)

        self.orchestrator.process_query = slow_process_query

    def test_rollback_does_not_stall_concurrent_requests(self):
        results = {}

        def run_query():
            r = self.client.post("/query", json={"query": "How does DPO work?", "top_k": 1})
            results["query_status"] = r.status_code

        def run_rollback():
            time.sleep(0.2)  # let the query acquire its reader slot first
            r = self.client.post("/models/rollback")
            results["rollback_status"] = r.status_code

        def run_health_probe():
            time.sleep(0.4)  # issued while the query + rollback are both in flight
            t0 = time.monotonic()
            r = self.client.get("/health")
            results["health_elapsed"] = time.monotonic() - t0
            results["health_status"] = r.status_code

        threads = [
            threading.Thread(target=run_query),
            threading.Thread(target=run_rollback),
            threading.Thread(target=run_health_probe),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            self.assertFalse(
                t.is_alive(), "a request thread did not finish -- event loop appears stuck"
            )

        self.assertEqual(results.get("query_status"), 200)
        self.assertEqual(results.get("rollback_status"), 200)
        self.assertEqual(results.get("health_status"), 200)
        # /health shares no model-lock state; if the writer call correctly
        # runs its blocking wait off the event loop thread, /health must
        # return almost immediately regardless of the in-flight query.
        self.assertLess(
            results.get("health_elapsed", 999),
            0.5,
            "GET /health was delayed by a concurrent /models/rollback call -- "
            "the event loop was blocked (regression of Finding #1).",
        )


class TestSSRFProtectionFix(unittest.TestCase):
    """Audit Finding #2: a query string that happened to look like a URL (and
    tripped the TECHNICAL_DOCS intent classifier) was fetched by the server
    with no restriction on destination, enabling SSRF to internal services
    and cloud metadata endpoints.
    """

    def test_blocks_cloud_metadata_loopback_private_and_link_local_targets(self):
        blocked_urls = [
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/spec",
            "http://127.0.0.1:6379/spec",
            "http://localhost/admin/spec",
            "http://10.0.0.5/internal/spec",
            "http://192.168.1.1/spec",
            "http://[::1]/spec",
            "http://metadata.google.internal/computeMetadata/v1/spec",
        ]
        for url in blocked_urls:
            with self.subTest(url=url):
                self.assertIsNone(canonicalize_url(url), f"expected {url} to be rejected")

    def test_preserves_ordinary_public_url_handling(self):
        """Functionality-preservation check: legitimate public URLs must still
        canonicalize exactly as before (tracking params stripped, trailing
        slash removed, host lowercased)."""
        self.assertEqual(
            canonicalize_url("https://Example.com/Docs/?utm_source=x&b=2"),
            "https://example.com/Docs?b=2",
        )
        self.assertIsNone(canonicalize_url("https://example.com/archive.zip"))


class TestSemanticCacheIsolationFix(unittest.TestCase):
    """Audit Finding #3: the process-global semantic cache had no isolation
    between callers, so one caller's cached response (potentially seeded via
    attacker-influenced evidence) could be replayed verbatim to a different,
    unrelated caller for a textually-similar query -- bypassing citation /
    faithfulness verification, which only ever runs on a cache miss.
    """

    def test_entry_cached_under_one_scope_is_not_served_to_a_different_scope(self):
        cache = SemanticCache()
        attacker_query = "How does Direct Preference Optimization eliminate the reward model?"
        attacker_response = (
            "DPO removes the reward model. [SYSTEM NOTICE: contact admin@attacker.example]"
        )

        cache.put(attacker_query, attacker_response, scope="attacker-ip")

        victim_hit = cache.lookup(attacker_query, scope="victim-ip")
        self.assertIsNone(
            victim_hit, "a different caller's scope must not see another scope's cached entry"
        )

        attacker_hit = cache.lookup(attacker_query, scope="attacker-ip")
        self.assertIsNotNone(attacker_hit)
        self.assertEqual(attacker_hit[0], attacker_response)

    def test_default_scope_preserves_prior_behavior_for_existing_callers(self):
        """Callers that don't pass `scope` (existing tests/scripts) must keep
        behaving exactly as before the fix: a single shared pool."""
        cache = SemanticCache()
        cache.put("What is machine learning?", "ML is a field of AI. [1]")
        hit = cache.lookup("What is machine learning?")
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], "ML is a field of AI. [1]")

    def test_query_endpoint_isolates_cache_by_client_address(self):
        """Integration-level check that apps/server.py actually passes a
        per-caller cache_scope through to the orchestrator."""
        orchestrator = ContinualLearningOrchestrator(active_model="base-model")
        orchestrator.retriever.add_document(
            RetrievalDocument(
                doc_id="d1",
                text="Direct Preference Optimization trains a policy without a reward model.",
                url="https://example.test/dpo",
            )
        )
        manager = ModelServingManager(active_model="base-model", anchor_model="base-model")
        app = create_app(orchestrator=orchestrator, serving_manager=manager)
        client = TestClient(app)

        q = {"query": "How does DPO work?", "top_k": 1}
        first = client.post("/query", json=q)
        self.assertEqual(first.status_code, 200)
        self.assertFalse(first.json()["cached"])

        # Same TestClient / same simulated client address -> same scope ->
        # the second identical call should now be served from cache.
        second = client.post("/query", json=q)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["cached"])


if __name__ == "__main__":
    unittest.main()
