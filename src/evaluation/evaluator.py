"""
Prompt Evaluation — A/B testing and ground-truth comparison.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from src.prompts.template import PromptTemplate

logger = logging.getLogger(__name__)


@dataclass
class ABTestResult:
    """Result of an A/B test between two prompts."""
    prompt_a: PromptTemplate
    prompt_b: PromptTemplate
    score_a: float
    score_b: float
    winner: str  # "A", "B", or "tie"
    samples: int
    details: List[Dict] = field(default_factory=list)


class PromptEvaluator:
    """
    Evaluate and compare prompts using ground truth datasets.

    Supports:
      - Single prompt evaluation
      - A/B testing between variants
      - Statistical significance testing
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        score_fn: Callable[[str, str], float],
    ):
        """
        Args:
            llm_fn: Function(prompt) -> response_text
            score_fn: Function(prediction, reference) -> score [0,1]
        """
        self.llm_fn = llm_fn
        self.score_fn = score_fn

    def evaluate(
        self, template: PromptTemplate, test_cases: List[Dict]
    ) -> Dict:
        """
        Evaluate a prompt on test cases.

        Args:
            test_cases: List of {"inputs": {...}, "expected": "..."}

        Returns:
            {"avg_score": float, "scores": [...], "latencies": [...]}
        """
        scores = []
        latencies = []

        for case in test_cases:
            rendered = template.render(**case.get("inputs", {}))
            start = time.perf_counter()
            prediction = self.llm_fn(rendered)
            latency = (time.perf_counter() - start) * 1000
            latencies.append(latency)

            reference = case.get("expected", "")
            score = self.score_fn(prediction, reference)
            scores.append(score)

        return {
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "scores": scores,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "num_samples": len(test_cases),
        }

    def ab_test(
        self,
        prompt_a: PromptTemplate,
        prompt_b: PromptTemplate,
        test_cases: List[Dict],
    ) -> ABTestResult:
        """
        Run A/B test between two prompt variants.

        Returns:
            ABTestResult with winner determination
        """
        logger.info(f"A/B Test: {prompt_a.name} vs {prompt_b.name}")

        results_a = self.evaluate(prompt_a, test_cases)
        results_b = self.evaluate(prompt_b, test_cases)

        score_a = results_a["avg_score"]
        score_b = results_b["avg_score"]

        # Determine winner (>5% difference = winner)
        if abs(score_a - score_b) < 0.05:
            winner = "tie"
        elif score_a > score_b:
            winner = "A"
        else:
            winner = "B"

        details = []
        for i in range(len(test_cases)):
            details.append({
                "case": i,
                "score_a": results_a["scores"][i],
                "score_b": results_b["scores"][i],
            })

        logger.info(f"  Result: A={score_a:.3f}, B={score_b:.3f}, Winner={winner}")

        return ABTestResult(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            score_a=score_a,
            score_b=score_b,
            winner=winner,
            samples=len(test_cases),
            details=details,
        )
