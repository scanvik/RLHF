"""Regression tests for RL loss numerics, trainer invariants, SFT worker, KV-cache, and MiniGPT."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from collections import UserDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluation.benchmark_suite import GoldenBenchmarkSuite, GoldenTestCase
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from retrieval.schemas import RetrievalDocument
from training.m1_attention.kv_cache import CausalAttentionWithKVCache, KVCache
from training.m1_autograd.engine import Value
from training.m1_bigram.tokenizer import CharTokenizer
from training.m1_transformer.config import GPTConfig
from training.m1_transformer.model import MiniGPT
from training.m3_sft.hf_worker import (
    HuggingFaceLoRAWorker,
    _anchor_examples,
    _build_training_mix,
    _read_web_examples,
)
from training.m5_preference.critic import CriticModel
from training.m5_preference.dataset import PreferenceCollator, PreferenceDataset
from training.m5_preference.dpo_trainer import DPOTrainer
from training.m5_preference.grpo_loss import GRPOLoss, compute_group_advantages
from training.m5_preference.grpo_trainer import GRPOTrainer
from training.m5_preference.ppo_loss import PPOLoss
from training.m5_preference.ppo_trainer import PPOTrainer
from training.m5_preference.reward_model import BradleyTerryLoss, RewardModel
from training.m5_preference.reward_trainer import RewardTrainer
from training.m5_preference.schemas import PreferenceSample
from training.m5_preference.verifiable_reward import VerifiableRewardEngine


class _FakeBatchEncoding(UserDict):
    """Simulates transformers>=5 BatchEncoding (Mapping with .to(), no .shape)."""

    def to(self, device):
        return _FakeBatchEncoding({k: v.to(device) for k, v in self.items()})


class TestRLLossAndTrainerCorrectness(unittest.TestCase):
    def setUp(self):
        corpus = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 <|>_:\n.,!?-+*/"
        self.tokenizer = CharTokenizer(corpus)

    def test_ppo_and_grpo_losses_do_not_nan_on_extreme_or_masked_log_ratios(self):
        # Masked position (idx 0) has huge log_ratio=200 and advantage=0 (previously inf * 0 = NaN)
        policy_lp = torch.tensor([[0.0, -1.0, -0.5]], requires_grad=True)
        old_lp = torch.tensor([[-200.0, -1.2, -200.0]])
        ref_lp = torch.tensor([[200.0, -1.1, 200.0]])
        mask = torch.tensor([[0.0, 1.0, 1.0]])
        values = torch.tensor([[0.0, 0.5, 0.5]], requires_grad=True)
        old_values = torch.zeros_like(values)
        adv_ppo = torch.tensor([[0.0, 1.0, -1.0]])
        returns = torch.tensor([[0.0, 1.0, 0.0]])

        ppo_loss, _ = PPOLoss()(policy_lp, old_lp, values, old_values, adv_ppo, returns, mask)
        self.assertTrue(torch.isfinite(ppo_loss))
        ppo_loss.backward()
        self.assertTrue(torch.isfinite(policy_lp.grad).all())
        self.assertEqual(policy_lp.grad[0, 0].item(), 0.0)

        policy_lp2 = torch.tensor([[0.0, -1.0, -0.5]], requires_grad=True)
        grpo_loss, metrics = GRPOLoss(kl_coef=0.1)(
            policy_lp2, old_lp, torch.tensor([1.0]), mask, ref_log_probs=ref_lp
        )
        self.assertTrue(torch.isfinite(grpo_loss))
        self.assertGreaterEqual(metrics["mean_kl"], 0.0)
        grpo_loss.backward()
        self.assertTrue(torch.isfinite(policy_lp2.grad).all())
        self.assertEqual(policy_lp2.grad[0, 0].item(), 0.0)

        # group_size == 1 must not emit NaN advantages
        adv_single = compute_group_advantages(torch.tensor([1.0, 2.0]), group_size=1)
        self.assertTrue(torch.isfinite(adv_single).all())
        self.assertTrue((adv_single == 0.0).all())

    def test_ppo_and_grpo_step0_ratio_invariant_with_dropout(self):
        cfg = GPTConfig(
            vocab_size=len(self.tokenizer),
            block_size=64,
            d_model=32,
            n_head=2,
            n_layer=2,
            dropout=0.5,
        )
        actor = MiniGPT(cfg)
        critic = CriticModel(MiniGPT(cfg))
        ref_model = MiniGPT(cfg)
        ref_model.load_state_dict(actor.state_dict())

        input_ids = torch.randint(0, len(self.tokenizer), (4, 16))
        attn_mask = torch.ones((4, 16), dtype=torch.long)
        prompt_lens = torch.tensor([6, 6, 6, 6], dtype=torch.long)

        # PPO step 0 with identical weights must have ratio == 1.0, approx_kl == 0.0
        ppo = PPOTrainer(
            actor=actor,
            critic=critic,
            ref_model=ref_model,
            device=torch.device("cpu"),
        )
        rollout = ppo.build_rollout_batch(
            input_ids, attn_mask, prompt_lens, terminal_rewards=torch.tensor([1.0, -1.0, 0.5, 0.0])
        )
        before_w = actor.lm_head.weight.detach().clone()
        ppo_metrics = ppo.train_step(rollout)
        self.assertAlmostEqual(ppo_metrics["mean_ratio"], 1.0, places=5)
        self.assertAlmostEqual(ppo_metrics["approx_kl"], 0.0, places=5)
        self.assertEqual(ppo_metrics["clip_fraction"], 0.0)
        self.assertFalse(torch.equal(before_w, actor.lm_head.weight))

        # GRPO step 0 with actor == ref must have ratio == 1.0, mean_kl == 0.0
        actor2 = MiniGPT(cfg)
        ref2 = MiniGPT(cfg)
        ref2.load_state_dict(actor2.state_dict())
        grpo = GRPOTrainer(actor=actor2, ref_model=ref2, group_size=4, device=torch.device("cpu"))
        group_batch = grpo.build_group_batch(
            input_ids, attn_mask, prompt_lens, rewards=torch.tensor([1.5, 0.0, 1.0, 0.5])
        )
        before_w2 = actor2.lm_head.weight.detach().clone()
        grpo_metrics = grpo.train_step(group_batch)
        self.assertAlmostEqual(grpo_metrics["mean_ratio"], 1.0, places=5)
        self.assertAlmostEqual(grpo_metrics["mean_kl"], 0.0, places=5)
        self.assertEqual(grpo_metrics["clip_fraction"], 0.0)
        self.assertFalse(torch.equal(before_w2, actor2.lm_head.weight))

    def test_collator_default_zero_margins_do_not_override_bradley_terry_margin(self):
        collator = PreferenceCollator(self.tokenizer, max_seq_len=128)
        samples = [
            PreferenceSample(prompt="Q1", chosen="Good answer", rejected="Bad", margin=0.0),
            PreferenceSample(prompt="Q2", chosen="Great answer", rejected="Poor", margin=0.5),
        ]
        batch = collator(samples)
        r_w = torch.tensor([2.0, 2.0])
        r_l = torch.tensor([1.0, 1.0])

        loss_no_margin, _ = BradleyTerryLoss(margin=0.0, l2_reg=0.0)(r_w, r_l, batch.margins)
        loss_with_margin, _ = BradleyTerryLoss(margin=2.0, l2_reg=0.0)(r_w, r_l, batch.margins)
        # Sample 0 falls back to loss.margin=2.0 (increasing loss), sample 1 keeps explicit 0.5
        self.assertGreater(loss_with_margin.item(), loss_no_margin.item())

    def test_dpo_and_reward_trainers_skip_duplicate_end_of_epoch_eval(self):
        cfg = GPTConfig(
            vocab_size=len(self.tokenizer),
            block_size=128,
            d_model=16,
            n_head=2,
            n_layer=1,
            dropout=0.0,
        )
        collator = PreferenceCollator(self.tokenizer, max_seq_len=64)
        samples = [
            PreferenceSample(prompt="Q1", chosen="Good answer 1", rejected="Bad 1", margin=1.0),
            PreferenceSample(prompt="Q2", chosen="Good answer 2", rejected="Bad 2", margin=1.0),
        ]
        loader = DataLoader(PreferenceDataset(samples), batch_size=1, collate_fn=collator)

        dpo = DPOTrainer(model=MiniGPT(cfg), device=torch.device("cpu"))
        dpo_hist = dpo.train(
            train_loader=loader,
            val_loader=loader,
            epochs=2,
            eval_every_steps=2,
            early_stopping_patience=1,
        )
        # 2 batches/epoch with eval_every_steps=2 -> exactly 1 eval per epoch, never duplicated
        self.assertEqual(len(dpo_hist["val_loss"]), 2)
        self.assertEqual(len(dpo_hist["train_loss"]), 4)

        rm = RewardTrainer(model=RewardModel(MiniGPT(cfg)), device=torch.device("cpu"))
        rm_hist = rm.train(
            train_loader=loader,
            val_loader=loader,
            epochs=2,
            eval_every_steps=2,
            early_stopping_patience=1,
        )
        self.assertEqual(len(rm_hist["val_loss"]), 2)
        self.assertEqual(len(rm_hist["train_loss"]), 4)


class TestVerifiableRewardHardening(unittest.TestCase):
    def test_final_answer_extraction_number_formats_and_linear_time(self):
        engine = VerifiableRewardEngine()

        # Final answer wins over draft inside <think> and earlier <answer>
        text = "<think>First try <answer>10</answer>, let me redo.</think><answer>1,250</answer>"
        self.assertEqual(engine.compute_format_reward(text), 1.0)
        self.assertEqual(engine.extract_answer(text), "1,250")
        self.assertEqual(engine.compute_accuracy_reward(text, "1250"), 1.0)

        # Nested \boxed{} and final \boxed{}
        boxed = r"Draft \boxed{10}, final result is \boxed{\frac{3}{4}}."
        self.assertEqual(engine.extract_answer(boxed), r"\frac{3}{4}")
        self.assertEqual(engine.compute_accuracy_reward(boxed, "0.75"), 1.0)

        # Currency, percentage, fraction, and list non-confusion
        self.assertEqual(engine.compute_accuracy_reward("<answer>$42.00</answer>", "42"), 1.0)
        self.assertEqual(engine.compute_accuracy_reward("<answer>50%</answer>", "0.5"), 1.0)
        self.assertEqual(engine.compute_accuracy_reward("<answer>50%</answer>", "50"), 0.0)
        self.assertEqual(engine.compute_accuracy_reward("<answer>1, 2</answer>", "12"), 0.0)

        # Adversarial unclosed tags must stay O(N), not quadratic ReDoS
        start = time.monotonic()
        self.assertEqual(engine.compute_format_reward("<think>" * 20000), 0.0)
        self.assertLess(time.monotonic() - start, 0.5)


class TestHFWorkerAndM1Correctness(unittest.TestCase):
    def test_hf_worker_mix_visits_every_web_record_and_blocks_benchmark_leak(self):
        anchor = _anchor_examples()
        for n_web in (2, 5, 10):
            web = [(f"web_q_{i}", f"web_a_{i}") for i in range(n_web)]
            mix = _build_training_mix(anchor, web)
            web_in_mix = [p for p in mix if p[0].startswith("web_q_")]
            self.assertEqual(len(web_in_mix) / len(mix), 0.3)
            self.assertEqual({p[0] for p in web_in_mix}, {p[0] for p in web})

        # Reviewed record leaking a golden benchmark case must be rejected
        leaked_case = GoldenBenchmarkSuite.load_default_suite().cases[0]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            corpus.write_text(
                json.dumps(
                    {
                        "url": "https://example.test/leak",
                        "text": leaked_case.ground_truth_context,
                        "instruction": leaked_case.question,
                        "answer": "Short summary answer.",
                        "supervision_status": "reviewed",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "leaks a golden release benchmark"):
                _read_web_examples(corpus)

    def test_hf_worker_score_candidate_handles_transformers5_batch_encoding(self):
        case = GoldenTestCase(
            case_id="t1",
            category="ml_theory",
            bucket="core_domain",
            question="What does AdamW decouple?",
            ground_truth_context="AdamW decouples weight decay from gradient updates.",
            reference_answer="AdamW decouples weight decay [Loshchilov & Hutter, 2019].",
            required_citations=["Loshchilov & Hutter, 2019"],
            golden_keywords=["AdamW", "weight decay"],
        )

        class _FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def apply_chat_template(self, messages, **_kwargs):
                return _FakeBatchEncoding(
                    {
                        "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                        "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                    }
                )

            def decode(self, token_ids, skip_special_tokens=True):
                assert list(token_ids.tolist()) == [99, 100]
                return "AdamW decouples weight decay from gradient updates [Loshchilov & Hutter, 2019]."

        class _FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros(1))

            def generate(self, input_ids, **kwargs):
                assert "attention_mask" in kwargs
                return torch.cat([input_ids, torch.tensor([[99, 100]], dtype=torch.long)], dim=1)

        worker = HuggingFaceLoRAWorker(corpus_path=Path("unused.jsonl"))
        scores = worker._score_candidate(_FakeModel(), _FakeTokenizer(), GoldenBenchmarkSuite([case]))
        self.assertGreaterEqual(scores["t1"], 4.5)

    def test_minigpt_generate_past_block_size_matches_uncached_and_kv_chunked_prefill(self):
        torch.manual_seed(0)
        cfg = GPTConfig(vocab_size=32, block_size=8, d_model=16, n_head=2, n_layer=2, dropout=0.0)
        model = MiniGPT(cfg)
        prompt = torch.randint(0, 32, (1, 5))

        # Generate 10 tokens past block_size=8 (total length 15)
        cached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
        uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=False)
        self.assertEqual(cached.shape, (1, 15))
        self.assertTrue(torch.equal(cached, uncached))

        # Prompt initially longer than block_size=8
        long_prompt = torch.randint(0, 32, (1, 12))
        cached_long = model.generate(long_prompt, max_new_tokens=4, temperature=0.0, use_cache=True)
        uncached_long = model.generate(long_prompt, max_new_tokens=4, temperature=0.0, use_cache=False)
        self.assertTrue(torch.equal(cached_long, uncached_long))

        # CausalAttentionWithKVCache chunked continuation (T_past=3, T_new=4)
        attn = CausalAttentionWithKVCache(d_model=16, n_heads=2, block_size=16)
        x = torch.randn(1, 7, 16)
        with torch.no_grad():
            full_out = attn(x, kv_cache=None)
            cache = KVCache()
            out_p1 = attn(x[:, :3, :], kv_cache=cache)
            out_p2 = attn(x[:, 3:, :], kv_cache=cache)
            chunked_out = torch.cat([out_p1, out_p2], dim=1)
        self.assertTrue(torch.allclose(full_out, chunked_out, atol=1e-5))

    def test_autograd_zero_pow_zero_backward_and_bool_exponent(self):
        x = Value(0.0)
        y = x**0
        self.assertEqual(y.data, 1.0)
        y.backward()
        self.assertEqual(x.grad, 0.0)

        with self.assertRaises(TypeError):
            _ = Value(2.0) ** True

    def test_orchestrator_runs_with_real_minigpt_without_attached_tokenizer(self):
        cfg = GPTConfig(vocab_size=64, block_size=32, d_model=16, n_head=2, n_layer=1, dropout=0.0)
        model = MiniGPT(cfg)
        orch = ContinualLearningOrchestrator(active_model=model, training_trigger_threshold=1)
        orch.retriever.add_document(
            RetrievalDocument(
                doc_id="d1",
                text="LoRA freezes base weights and updates low-rank matrices.",
                url="https://example.test/lora",
            )
        )
        res = orch.process_query("What does LoRA freeze?")
        self.assertIsInstance(res["response"], str)
        self.assertGreater(len(res["response"]), 0)

        orch.replay_buffer.add_anchor_data(["Anchor demonstration."])
        cycle = orch.execute_continual_learning_cycle(
            force=True,
            train_fn=lambda m, _b: m,
        )
        self.assertIn(cycle["status"], {"PROMOTED", "REJECTED"})


if __name__ == "__main__":
    unittest.main()
