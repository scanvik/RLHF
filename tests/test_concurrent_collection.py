import asyncio

from apps.live_knowledge import LiveKnowledgeService
from ingestion.router import QueryIntent
from retrieval import HybridRetriever


def test_web_fetches_for_different_queries_overlap(tmp_path):
    service = LiveKnowledgeService(
        HybridRetriever(), tmp_path / "corpus.jsonl", tmp_path / "provenance.jsonl"
    )

    async def scenario():
        fetching = 0
        ready = asyncio.Event()

        async def fetch(query, max_results):
            nonlocal fetching
            fetching += 1
            if fetching == 3:
                ready.set()
            await ready.wait()
            return QueryIntent.GENERAL_WEB, []

        service.router.route_and_fetch = fetch
        await asyncio.wait_for(
            asyncio.gather(*(service.collect_and_index(f"query {n}") for n in range(3))),
            timeout=5,
        )

    asyncio.run(scenario())
