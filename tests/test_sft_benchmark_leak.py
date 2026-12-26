import json

import pytest

from evaluation.benchmark_suite import GoldenBenchmarkSuite
from training.m3_sft.hf_worker import _read_web_examples


@pytest.mark.parametrize(
    "case", GoldenBenchmarkSuite.load_default_suite().cases, ids=lambda case: case.case_id
)
def test_reviewed_record_that_leaks_benchmark_is_rejected(case, tmp_path):
    record = {
        "url": "https://example.test/leak",
        "text": "Unrelated page text.",
        "instruction": case.question,
        "answer": case.reference_answer,
        "supervision_status": "reviewed",
    }
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="release benchmark"):
        _read_web_examples(corpus)
