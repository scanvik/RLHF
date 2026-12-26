"""Verifiable rule-based reward functions for reasoning tasks (DeepSeek-R1 style)."""

from __future__ import annotations

from fractions import Fraction
import math
import re
from typing import Optional


class VerifiableRewardEngine:
    """Deterministic rule-based reward verification for reasoning trajectories.

    Implements:
    1. Format Reward: Enforces <think>...</think><answer>...</answer> structural XML tags.
    2. Accuracy Reward: Extracts predicted answer from <answer> or \\boxed{} and compares with ground truth.
    """

    _FRAC_RE = re.compile(r"^([+-]?)\\frac\{([^{}]+)\}\{([^{}]+)\}$")
    _THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")

    def __init__(
        self,
        format_weight: float = 0.5,
        accuracy_weight: float = 1.0,
    ):
        """Initialize the VerifiableRewardEngine.

        Args:
            format_weight: Weight assigned to valid structural format (default 0.5).
            accuracy_weight: Weight assigned to correct final answer (default 1.0).
        """
        self.format_weight = float(format_weight)
        self.accuracy_weight = float(accuracy_weight)

    @staticmethod
    def _find_tag_spans(text: str, open_tag: str, close_tag: str) -> list[tuple[int, int, str]]:
        """Find non-overlapping <tag>...</tag> spans in O(N) time without regex backtracking."""
        spans: list[tuple[int, int, str]] = []
        pos = 0
        open_len = len(open_tag)
        close_len = len(close_tag)
        while True:
            start = text.find(open_tag, pos)
            if start == -1:
                break
            content_start = start + open_len
            end = text.find(close_tag, content_start)
            if end == -1:
                break
            spans.append((start, end + close_len, text[content_start:end]))
            pos = end + close_len
        return spans

    @staticmethod
    def _extract_last_boxed(text: str) -> Optional[str]:
        """Extract the final \\boxed{...} expression supporting nested braces in O(N) time."""
        marker = "\\boxed{"
        pos = 0
        last: Optional[str] = None
        while True:
            start = text.find(marker, pos)
            if start == -1:
                break
            idx = start + len(marker)
            depth = 1
            while idx < len(text) and depth > 0:
                if text[idx] == "{":
                    depth += 1
                elif text[idx] == "}":
                    depth -= 1
                idx += 1
            if depth != 0:
                break
            last = text[start + len(marker) : idx - 1].strip()
            pos = idx
        return last

    @classmethod
    def _parse_number(cls, raw: str) -> Optional[float]:
        """Parse common scalar answer formats (integers, decimals, commas, $, %, fractions)."""
        s = raw.strip().rstrip(".")
        if not s:
            return None
        s = re.sub(r"^([+-]?)\$\s*", r"\1", s)
        s = cls._THOUSANDS_COMMA_RE.sub("", s)
        is_percent = s.endswith("%")
        if is_percent:
            s = s[:-1].strip()
        if not s:
            return None

        frac_match = cls._FRAC_RE.match(s)
        try:
            if frac_match:
                sign, num_s, den_s = frac_match.groups()
                val = float(Fraction(num_s.strip()) / Fraction(den_s.strip()))
                if sign == "-":
                    val = -val
            elif s.count("/") == 1:
                num_s, den_s = s.split("/", 1)
                val = float(Fraction(num_s.strip()) / Fraction(den_s.strip()))
            else:
                val = float(s)
        except (ValueError, ZeroDivisionError):
            return None

        if not math.isfinite(val):
            return None
        if is_percent:
            val /= 100.0
        return val

    def compute_format_reward(self, text: str) -> float:
        """Evaluate whether completion contains properly formed and ordered thinking and answer tags.

        Requirements:
        1. Contains <think> and </think> with non-empty content.
        2. Contains <answer> and </answer> with non-empty content.
        3. <think> precedes <answer>.

        Returns:
            1.0 if fully compliant, 0.0 otherwise.
        """
        think_spans = self._find_tag_spans(text, "<think>", "</think>")
        answer_spans = self._find_tag_spans(text, "<answer>", "</answer>")

        if not think_spans or not answer_spans:
            return 0.0

        _, think_end, think_content = think_spans[-1]
        answer_start, _, answer_content = answer_spans[-1]

        if not think_content.strip() or not answer_content.strip():
            return 0.0

        # Verify ordering: thinking block must finish before final answer block begins
        if think_end > answer_start:
            return 0.0

        return 1.0

    def extract_answer(self, text: str) -> Optional[str]:
        """Extract final predicted answer from <answer> tags or \\boxed{} notation.

        Prefers matches after the last </think> tag so draft answers inside reasoning
        blocks do not shadow the final answer.

        Returns:
            Normalized extracted answer string, or None if no tag found.
        """
        think_spans = self._find_tag_spans(text, "<think>", "</think>")
        search_regions = [text[think_spans[-1][1] :], text] if think_spans else [text]

        for region in search_regions:
            answer_spans = self._find_tag_spans(region, "<answer>", "</answer>")
            if answer_spans:
                return answer_spans[-1][2].strip()
            boxed = self._extract_last_boxed(region)
            if boxed is not None:
                return boxed

        return None

    def compute_accuracy_reward(self, text: str, ground_truth: str) -> float:
        """Evaluate mathematical or exact match accuracy of extracted answer against ground truth.

        Supports:
        - String exact match (case/whitespace/trailing-period insensitive).
        - Numerical equivalence across decimals, thousands separators, currency, %, and fractions.

        Returns:
            1.0 if match confirmed, 0.0 otherwise.
        """
        predicted = self.extract_answer(text)
        if predicted is None:
            return 0.0

        pred_clean = predicted.strip().rstrip(".").lower()
        gt_clean = str(ground_truth).strip().rstrip(".").lower()

        # 1. Exact string match
        if pred_clean == gt_clean:
            return 1.0

        # 2. Numerical equivalence check
        val_pred = self._parse_number(predicted)
        val_gt = self._parse_number(str(ground_truth))
        if val_pred is not None and val_gt is not None and abs(val_pred - val_gt) < 1e-5:
            return 1.0

        return 0.0

    def score_completion(
        self,
        completion: str,
        ground_truth: Optional[str] = None,
    ) -> dict[str, float]:
        """Compute composite verifiable reward and sub-metric breakdown.

        Returns:
            Dictionary containing "total_reward", "format_reward", and "accuracy_reward".
        """
        format_r = self.compute_format_reward(completion)

        if ground_truth is not None:
            accuracy_r = self.compute_accuracy_reward(completion, ground_truth)
        else:
            accuracy_r = 0.0

        total_reward = self.format_weight * format_r + self.accuracy_weight * accuracy_r

        return {
            "total_reward": total_reward,
            "format_reward": format_r,
            "accuracy_reward": accuracy_r,
        }

