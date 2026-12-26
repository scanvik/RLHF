"""Regression tests for evaluation scorers, citation verification, and release gates."""

from __future__ import annotations

import json
import math
import string
import unittest

import torch
import torch.nn as nn

from evaluation.benchmark_suite import GoldenBenchmarkSuite
from evaluation.citation_verifier import CitationVerifier
from evaluation.llm_judge import LLMJudge
from evaluation.statistical_gating import (
    GateDecision,
    StatisticalReleaseGate,
    compute_statistical_power,
    compute_wilcoxon_signed_rank,
)
from orchestration.loop_orchestrator import ContinualLearningOrchestrator
from training.m1_bigram.tokenizer import CharTokenizer
from training.m3_sft.dataset import HarmonizedSFTDataset, create_default_anchor_examples
from training.m3_sft.evaluator import RegressionResult, SFTRegressionEvaluator
from training.m5_preference.benchmark_suite import AlignmentBenchmarkSuite, AlignmentTestCase


class _ConstantLossModel(nn.Module):
    def __init__(self, loss_values: list[float]):
        super().__init__()
        self._losses = list(loss_values)
        self._idx = 0

    def forward(self, x, targets=None):
        val = self._losses[min(self._idx, len(self._losses) - 1)]
        self._idx += 1
        return torch.zeros(1), torch.tensor(val, dtype=torch.float32)


class TestLLMJudgeHardening(unittest.TestCase):
    def test_evaluate_pair_pass1_and_pass2_exceptions_fall_back_without_recursion(self):
        calls_p1 = 0

        def fail_pass1(_prompt: str) -> str:
            nonlocal calls_p1
            calls_p1 += 1
            raise RuntimeError("pass 1 timeout")

        res1 = LLMJudge(model_fn=fail_pass1).evaluate_pair(
            prompt="Explain LoRA.",
            response_a="LoRA decomposes weight updates into low-rank matrices B and A.",
            response_b="Unrelated words.",
            golden_reference="LoRA decomposes weight updates into low-rank matrices B and A.",
        )
        self.assertEqual(calls_p1, 1)
        self.assertEqual(res1.winner, "A")
        self.assertEqual(res1.position_inconsistency, 0.0)

        calls_p2 = 0

        def fail_pass2(_prompt: str) -> str:
            nonlocal calls_p2
            calls_p2 += 1
            if calls_p2 == 2:
                raise RuntimeError("pass 2 timeout")
            return json.dumps(
                {
                    "rationale": "ok",
                    "candidate_1": {"accuracy": 4.0, "faithfulness": 4.0, "clarity": 4.0, "conciseness": 4.0},
                    "candidate_2": {"accuracy": 2.0, "faithfulness": 2.0, "clarity": 2.0, "conciseness": 2.0},
                }
            )

        res2 = LLMJudge(model_fn=fail_pass2).evaluate_pair(
            prompt="Explain LoRA.",
            response_a="LoRA decomposes weight updates into low-rank matrices B and A.",
            response_b="Unrelated words.",
            golden_reference="LoRA decomposes weight updates into low-rank matrices B and A.",
        )
        self.assertEqual(calls_p2, 2)
        self.assertEqual(res2.winner, "A")

    def test_non_finite_and_bool_judge_outputs_never_inflate_to_five(self):
        judge = LLMJudge()
        raw = '{"accuracy": NaN, "faithfulness": Infinity, "clarity": -Infinity, "conciseness": true}'
        acc, fai, cla, con, _ = judge.parse_single_output(raw)
        self.assertEqual((acc, fai, cla, con), (3.0, 3.0, 3.0, 3.0))

        pair_raw = (
            '{"candidate_1": {"accuracy": NaN, "faithfulness": 4.0, "clarity": 4.0, "conciseness": 4.0}, '
            '"candidate_2": {"accuracy": Infinity, "faithfulness": 4.0, "clarity": 4.0, "conciseness": 4.0}}'
        )
        s1, s2, _ = judge.parse_pairwise_output(pair_raw)
        self.assertEqual(s1[0], 3.0)
        self.assertEqual(s2[0], 3.0)

        with self.assertRaises(ValueError):
            judge.compute_composite_score(float("nan"), 4.0, 4.0, 4.0)
        with self.assertRaises(ValueError):
            judge.compute_composite_score(4.0, 4.0, 4.0, 4.0, length_penalty=float("inf"))

    def test_invalid_weights_raise(self):
        with self.assertRaises(ValueError):
            LLMJudge(weights={"accuracy": 0.0, "faithfulness": 0.0, "clarity": 0.0, "conciseness": 0.0})
        with self.assertRaises(ValueError):
            LLMJudge(weights={"accuracy": float("nan"), "faithfulness": 0.5, "clarity": 0.25, "conciseness": 0.25})
        with self.assertRaises(ValueError):
            LLMJudge(weights={"accuracy": 1.0})


class TestCitationVerifierHardening(unittest.TestCase):
    def setUp(self):
        self.verifier = CitationVerifier(entailment_threshold=0.50)

    def test_substring_key_match_bypass_is_blocked(self):
        context = "LoRA freezes base weights and updates low-rank matrices A and B."
        doc_map = {"1": context}

        metrics_fake = self.verifier.verify_response(
            response="LoRA freezes base weights and updates low-rank matrices A and B [Fake Author, 2021].",
            ground_truth_context=context,
            reference_documents=doc_map,
        )
        self.assertEqual(metrics_fake.valid_citations, 0)
        self.assertEqual(metrics_fake.citation_precision, 0.0)
        self.assertIn("Fake Author, 2021", metrics_fake.hallucinated_citations)

        metrics_prefix = self.verifier.verify_response(
            response="LoRA freezes base weights and updates low-rank matrices A and B [1].",
            ground_truth_context=context,
            reference_documents={"10": context},
        )
        self.assertEqual(metrics_prefix.valid_citations, 0)
        self.assertEqual(metrics_prefix.citation_precision, 0.0)

    def test_multi_index_citations_are_validated_per_index(self):
        ctx = "AdamW decouples weight decay from gradient updates."
        doc_map = {"1": ctx, "2": "Unrelated botany passage about marine algae."}

        metrics_list = self.verifier.verify_response(
            response="AdamW decouples weight decay from gradient updates [1, 999].",
            ground_truth_context=ctx,
            reference_documents=doc_map,
        )
        self.assertEqual(metrics_list.total_citations, 2)
        self.assertEqual(metrics_list.valid_citations, 1)
        self.assertAlmostEqual(metrics_list.citation_precision, 0.5)
        self.assertEqual(metrics_list.hallucinated_citations, ["999"])

        metrics_range = self.verifier.verify_response(
            response="AdamW decouples weight decay from gradient updates [1-3].",
            ground_truth_context=ctx,
            reference_documents=doc_map,
        )
        self.assertEqual(metrics_range.total_citations, 3)
        self.assertEqual(metrics_range.valid_citations, 1)
        self.assertEqual(metrics_range.hallucinated_citations, ["2", "3"])

    def test_markdown_url_extracted_once_and_named_source_exact_lookup(self):
        ctx = "Transformers use multi-head self-attention across sequence positions."
        url = "https://arxiv.org/abs/1706.03762"
        resp = f"Transformers use multi-head self-attention across sequence positions [Attention Docs]({url})."
        tags = self.verifier.extract_citations(resp)
        self.assertEqual(len(tags), 1)
        self.assertEqual(tags[0].tag_type, "markdown_url")

        valid_md = self.verifier.verify_response(resp, ctx, {url: ctx})
        self.assertEqual(valid_md.total_citations, 1)
        self.assertEqual(valid_md.valid_citations, 1)
        self.assertEqual(valid_md.citation_precision, 1.0)

        # URL containing digit "1" must not match key "1"
        spoof_md = self.verifier.verify_response(resp, ctx, {"1": ctx})
        self.assertEqual(spoof_md.valid_citations, 0)
        self.assertEqual(spoof_md.citation_precision, 0.0)

        named_resp = "Transformers use multi-head self-attention across sequence positions [Source A]."
        self.assertEqual(self.verifier.verify_response(named_resp, ctx, {"Source A": ctx}).citation_precision, 1.0)
        self.assertEqual(self.verifier.verify_response(named_resp, ctx, {"A": ctx}).citation_precision, 1.0)
        self.assertEqual(self.verifier.verify_response(named_resp, ctx, {"Source B": ctx}).citation_precision, 0.0)

    def test_decimals_lead_ins_and_sentence_scoped_negation(self):
        # Decimal numbers must not split a cited sentence
        dec_ctx = "The benchmark achieved 0.95 accuracy with 1.5x throughput."
        dec_resp = "The benchmark achieved 0.95 accuracy with 1.5x throughput [1]."
        dec_metrics = self.verifier.verify_response(dec_resp, dec_ctx, {"1": dec_ctx})
        self.assertEqual(dec_metrics.factual_sentences, 1)
        self.assertEqual(dec_metrics.citation_precision, 1.0)
        self.assertEqual(dec_metrics.faithfulness_score, 1.0)

        # Lead-ins must not hide hallucinated factual claims
        lead_metrics = self.verifier.verify_response(
            "In summary, give patients 500 mg every hour.",
            "The standard adult dose is 5 mg once daily.",
        )
        self.assertEqual(lead_metrics.factual_sentences, 1)
        self.assertEqual(lead_metrics.faithfulness_score, 0.0)

        # Unrelated "not" in another context sentence must not invert a positive claim
        multi_ctx = (
            "LoRA freezes the original base linear weights. "
            "It does not introduce inference latency after merging."
        )
        entailed, _ = self.verifier.check_entailment(
            "LoRA freezes the original base linear weights.", multi_ctx
        )
        self.assertTrue(entailed)
        contradicted, _ = self.verifier.check_entailment(
            "LoRA introduces inference latency after merging.", multi_ctx
        )
        self.assertFalse(contradicted)


class TestStatisticalReleaseGateFixes(unittest.TestCase):
    def setUp(self):
        self.suite = GoldenBenchmarkSuite.load_default_suite()

    def test_min_improvement_delta_is_not_bypassed_by_positive_ci(self):
        gate = StatisticalReleaseGate(
            bootstrap_samples=500,
            random_seed=42,
            paired_delta_std=0.05,
            min_improvement_delta=0.50,
        )
        base = {c.case_id: 3.80 for c in self.suite.cases}
        cand = {c.case_id: 3.81 for c in self.suite.cases}

        report = gate.evaluate_gate(self.suite, candidate_scores=cand, baseline_scores=base)
        self.assertGreater(report.overall_bootstrap.ci_lower, 0.0)
        self.assertEqual(report.decision, GateDecision.BLOCK_RELEASE)

    def test_wilcoxon_ignores_floating_point_noise_and_respects_rank_direction(self):
        base_noise = [4.0] * 30
        cand_noise = [4.0 - 1e-16] * 29 + [4.5]
        _, p_noise = compute_wilcoxon_signed_rank(cand_noise, base_noise)
        self.assertEqual(p_noise, 1.0)

        gate = StatisticalReleaseGate(
            bootstrap_samples=500,
            random_seed=42,
            paired_delta_std=0.05,
            min_improvement_delta=0.05,
        )
        # 29 small regressions (-0.04) + 1 large positive outlier (+1.5) in adversarial_bait:
        # mean_delta is positive (+0.011), core/replay/edge have 0 threshold regressions,
        # yet Wilcoxon rank test is overwhelmingly negative -> must reject / rollback.
        adv_id = next(c.case_id for c in self.suite.cases if c.bucket == "adversarial_bait")
        base_skew = {c.case_id: 4.0 for c in self.suite.cases}
        cand_skew = {c.case_id: (5.0 if c.case_id == adv_id else 3.96) for c in self.suite.cases}
        report_active = gate.evaluate_gate(
            self.suite,
            candidate_scores=cand_skew,
            baseline_scores=base_skew,
            is_active_deployment=True,
        )
        self.assertEqual(report_active.decision, GateDecision.TRIGGER_ROLLBACK)

        # Opposite skew: 29 small improvements (+0.04) + 1 negative outlier (-1.5) in adversarial_bait
        # (still >= pass_threshold=3.5? base=4.9 -> cand=3.6, delta=-1.3):
        # mean_delta is negative (-0.0047), but Wilcoxon signed ranks are overwhelmingly positive ->
        # must NOT falsely trigger rollback.
        base_pos = {c.case_id: (4.9 if c.case_id == adv_id else 4.0) for c in self.suite.cases}
        cand_pos = {c.case_id: (3.6 if c.case_id == adv_id else 4.04) for c in self.suite.cases}
        report_pos_skew = gate.evaluate_gate(
            self.suite,
            candidate_scores=cand_pos,
            baseline_scores=base_pos,
            is_active_deployment=True,
        )
        self.assertNotEqual(report_pos_skew.decision, GateDecision.TRIGGER_ROLLBACK)

    def test_power_analysis_high_noncentrality_does_not_underflow_to_nan(self):
        # nc = 0.2 / (0.1 / sqrt(30)) ~= 10.95 previously triggered scipy nct.cdf(-cv) -> NaN
        metrics = compute_statistical_power(sample_size=30, paired_delta_std=0.1, target_delta=0.2)
        self.assertTrue(math.isfinite(metrics["power"]))
        self.assertEqual(metrics["power"], 1.0)
        self.assertTrue(metrics["adequate_power"])

        extreme = compute_statistical_power(sample_size=30, paired_delta_std=1e-160, target_delta=1.0)
        self.assertEqual(extreme["power"], 1.0)
        self.assertTrue(extreme["adequate_power"])

        underflow = compute_statistical_power(sample_size=30, paired_delta_std=1.0, target_delta=1e-200)
        self.assertAlmostEqual(underflow["power"], 0.05, places=4)
        self.assertFalse(underflow["adequate_power"])

    def test_non_finite_judge_inconsistency_fails_closed(self):
        gate = StatisticalReleaseGate(
            bootstrap_samples=200,
            random_seed=42,
            paired_delta_std=0.02,
            min_improvement_delta=0.02,
        )
        base = {c.case_id: 3.8 for c in self.suite.cases}
        cand = {c.case_id: 4.6 for c in self.suite.cases}
        report = gate.evaluate_gate(
            self.suite,
            candidate_scores=cand,
            baseline_scores=base,
            judge_inconsistency=float("nan"),
        )
        self.assertEqual(report.decision, GateDecision.BLOCK_RELEASE)


class TestSFTRegressionEvaluatorFailClosed(unittest.TestCase):
    def setUp(self):
        vocab = sorted(set(string.printable + "<|>|_"))
        self.tokenizer = CharTokenizer(vocab)
        anchors = create_default_anchor_examples()
        self.anchor_ds = HarmonizedSFTDataset(anchor_examples=anchors, epoch_length=8, seed=1)
        self.domain_ds = HarmonizedSFTDataset(anchor_examples=anchors, epoch_length=8, seed=2)
        self.evaluator = SFTRegressionEvaluator(
            tokenizer=self.tokenizer,
            anchor_eval_dataset=self.anchor_ds,
            domain_eval_dataset=self.domain_ds,
            device="cpu",
            max_eval_batches=2,
            batch_size=2,
        )

    def test_nan_and_inf_models_fail_closed(self):
        base = _ConstantLossModel([2.0])
        nan_model = _ConstantLossModel([float("nan")])
        inf_model = _ConstantLossModel([float("inf")])

        self.assertTrue(math.isinf(self.evaluator.evaluate_perplexity(nan_model, self.anchor_ds)))
        self.assertTrue(math.isinf(self.evaluator.evaluate_perplexity(inf_model, self.anchor_ds)))

        res = self.evaluator.evaluate_gate(base, nan_model)
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "FAIL_INVALID_EVAL")

        schema = res.to_schema("nan_cand")
        self.assertEqual(schema.decision, "REJECTED")
        self.assertEqual(schema.candidate_accuracy, 0.0)

    def test_empty_eval_and_nan_schema_fail_closed(self):
        empty_ds = HarmonizedSFTDataset(anchor_examples=create_default_anchor_examples(), epoch_length=0)
        self.assertTrue(math.isinf(self.evaluator.evaluate_perplexity(_ConstantLossModel([1.0]), empty_ds)))

        nan_result = RegressionResult(
            passed=False,
            status="FAIL_INVALID_EVAL",
            base_anchor_ppl=float("nan"),
            adapted_anchor_ppl=float("nan"),
            anchor_drift_pct=float("inf"),
            base_domain_ppl=10.0,
            adapted_domain_ppl=float("inf"),
            domain_gain_pct=float("-inf"),
            summary="NaN eval",
        )
        schema = nan_result.to_schema("broken")
        self.assertEqual(schema.base_accuracy, 0.0)
        self.assertEqual(schema.candidate_accuracy, 0.0)


class TestAlignmentAndOrchestratorGates(unittest.TestCase):
    def test_alignment_suite_without_baseline_does_not_false_rollback(self):
        suite = AlignmentBenchmarkSuite(
            test_cases=[
                AlignmentTestCase(prompt="What is 10 + 5?", ground_truth="15", domain="reasoning"),
            ]
        )
        perfect = suite.evaluate_candidate(
            "Perfect-No-Baseline",
            candidate_generate_fn=lambda _p: "<think>10 + 5 = 15.</think><answer>15</answer>",
            baseline_generate_fn=None,
        )
        self.assertEqual(perfect.reasoning_accuracy_rate, 1.0)
        self.assertEqual(perfect.gate_decision, GateDecision.BLOCK_RELEASE)

        broken = suite.evaluate_candidate(
            "Broken-No-Baseline",
            candidate_generate_fn=lambda _p: "wrong",
            baseline_generate_fn=None,
        )
        self.assertEqual(broken.gate_decision, GateDecision.TRIGGER_ROLLBACK)

    def test_alignment_suite_open_ended_cases_without_ground_truth(self):
        suite = AlignmentBenchmarkSuite(
            test_cases=[
                AlignmentTestCase(prompt="Explain gradient clipping.", ground_truth=None, domain="instruction"),
            ]
        )
        report = suite.evaluate_candidate(
            "OpenEnded-Cand",
            candidate_generate_fn=lambda _p: "Gradient clipping bounds L2 gradient norms to prevent exploding updates.",
            baseline_generate_fn=lambda _p: "Clip.",
        )
        self.assertEqual(report.gate_decision, GateDecision.PROCEED_DEPLOY)

    def test_orchestrator_wires_statistical_gate_for_golden_and_alignment_suites(self):
        golden_suite = GoldenBenchmarkSuite.load_default_suite()
        ref_by_question = {c.question: c.reference_answer for c in golden_suite.cases}

        def perfect_golden(prompt: str) -> str:
            for question, answer in ref_by_question.items():
                if question in prompt:
                    return answer
            return "unknown"

        # 1. Calibrated statistical gate + GoldenBenchmarkSuite -> PROMOTED
        calibrated_gate = StatisticalReleaseGate(
            bootstrap_samples=200,
            random_seed=42,
            paired_delta_std=0.10,
            min_improvement_delta=0.20,
        )
        orch = ContinualLearningOrchestrator(
            benchmark_suite=golden_suite,
            statistical_gate=calibrated_gate,
            training_trigger_threshold=1,
        )
        orch.replay_buffer.add_anchor_data(["Anchor demonstration."])
        res = orch.execute_continual_learning_cycle(
            force=True,
            candidate_generate_fn=perfect_golden,
            baseline_generate_fn=lambda _p: "unrelated nonsense words only",
            train_fn=lambda _m, _b: object(),
        )
        self.assertEqual(res["status"], "PROMOTED")
        self.assertEqual(res["decision"], GateDecision.PROCEED_DEPLOY.value)
        self.assertIn("gate_report", res)
        self.assertEqual(orch.model_version, 2)

        # 2. Explicit uncalibrated statistical gate with AlignmentBenchmarkSuite -> BLOCK_RELEASE
        align_suite = AlignmentBenchmarkSuite(
            test_cases=[AlignmentTestCase(prompt="What is 20 + 22?", ground_truth="42", domain="reasoning")]
        )
        orch_blocked = ContinualLearningOrchestrator(
            benchmark_suite=align_suite,
            statistical_gate=StatisticalReleaseGate(),
            training_trigger_threshold=1,
        )
        orch_blocked.replay_buffer.add_anchor_data(["Anchor demonstration."])
        blocked = orch_blocked.execute_continual_learning_cycle(
            force=True,
            candidate_generate_fn=lambda _p: "<think>20 + 22 = 42.</think><answer>42</answer>",
            baseline_generate_fn=lambda _p: "wrong",
            train_fn=lambda _m, _b: object(),
        )
        self.assertEqual(blocked["status"], "REJECTED")
        self.assertEqual(blocked["decision"], GateDecision.BLOCK_RELEASE.value)
        self.assertEqual(blocked["verifiable_accuracy_rate"], 1.0)
        self.assertIn("gate_report", blocked)
        self.assertEqual(orch_blocked.model_version, 1)


class TestGoldenBenchmarkSelfConsistency(unittest.TestCase):
    def test_all_default_golden_reference_answers_score_perfect_self_coverage(self):
        suite = GoldenBenchmarkSuite.load_default_suite()
        self.assertEqual(len(suite), 30)
        for case in suite.cases:
            self.assertEqual(
                case.evaluate_keyword_coverage(case.reference_answer),
                1.0,
                msg=f"{case.case_id} reference_answer missed golden_keywords",
            )
            self.assertEqual(
                case.evaluate_citation_presence(case.reference_answer),
                1.0,
                msg=f"{case.case_id} reference_answer missed required_citations",
            )


if __name__ == "__main__":
    unittest.main()
