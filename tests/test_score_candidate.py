from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from evaluation.benchmark_suite import GoldenBenchmarkSuite
from training.m3_sft.hf_worker import HuggingFaceLoRAWorker


class EchoModel(torch.nn.Module):
    """Returns the prompt plus one known token, and needs a tensor prompt like generate() does."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.zeros(input_ids.shape[0], 1, dtype=torch.long)], dim=1)


def test_score_candidate_scores_every_case():
    backend = Tokenizer(models.WordLevel({"answer": 0, "[UNK]": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    suite = GoldenBenchmarkSuite.load_default_suite()

    worker = HuggingFaceLoRAWorker(corpus_path=Path("unused.jsonl"))
    scores = worker._score_candidate(EchoModel(), tokenizer, suite)

    assert set(scores) == {case.case_id for case in suite.cases}
