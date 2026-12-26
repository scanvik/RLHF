import pytest
import torch

from training.m1_transformer.config import GPTConfig
from training.m1_transformer.model import MiniGPT


@pytest.mark.parametrize("prompt_len,new_tokens", [(4, 13), (4, 14), (10, 20), (24, 3)])
def test_cached_generation_matches_uncached_past_context_window(prompt_len, new_tokens):
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, d_model=16))
    prompt = torch.randint(0, 20, (1, prompt_len))
    cached = model.generate(prompt, new_tokens, temperature=0.0, use_cache=True)
    uncached = model.generate(prompt, new_tokens, temperature=0.0, use_cache=False)
    assert cached.shape == (1, prompt_len + new_tokens)
    assert torch.equal(cached, uncached)
