import json

from apps.live_knowledge import LiveKnowledgeService
from retrieval import HybridRetriever


def test_interrupted_write_does_not_stop_startup(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    good = {
        "url": "https://example.test/a",
        "text": "Reverse-mode differentiation computes every gradient in one backward pass.",
        "sha256_hash": "a",
    }
    corpus.write_text(json.dumps(good) + '\n{"url": "https://example.test/b", "te', encoding="utf-8")

    service = LiveKnowledgeService(HybridRetriever(), corpus, tmp_path / "provenance.jsonl")

    assert list(service.retriever.documents) == ["a"]
    # The next appended record starts on its own line.
    assert corpus.read_text(encoding="utf-8").endswith("\n")
