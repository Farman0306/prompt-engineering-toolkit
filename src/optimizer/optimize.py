"""
Prompt Optimizer — automatic prompt improvement using DSPy-inspired techniques.
Supports: iterative refinement, meta-prompting, and A/B variant generation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.prompts.template import PromptTemplate

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Result of a prompt optimization run."""
    original_prompt: PromptTemplate
    optimized_prompt: PromptTemplate
    original_score: float
    optimized_score: float
    improvement: float
    iterations: int
    history: List[Dict] = field(default_factory=list)


class PromptOptimizer:
    """
    Automatic prompt optimization via iterative refinement.

    Strategies:
      1. Meta-prompting: Ask LLM to improve the prompt
      2. Few-shot selection: Pick best examples from candidates
      3. Instruction refinement: Clarify ambiguous instructions
      4. Format optimization: Test different output formats
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        eval_fn: Callable[[str, str], float],
        max_iterations: int = 5,
    ):
        """
        Args:
            llm_fn: Function that takes a prompt and returns response text
            eval_fn: Function that takes (prediction, reference) and returns score
            max_iterations: Max optimization iterations
        """
        self.llm_fn = llm_fn
        self.eval_fn = eval_fn
        self.max_iterations = max_iterations

    def _meta_prompt(self, current_template: str, score: float, task: str) -> str:
        """Use meta-prompting to improve the prompt."""
        meta = f"""You are a prompt engineering expert. Improve this prompt template.

Current prompt template:
---
{current_template}
---

Current score: {score:.3f} (out of 1.0)
Task: {task}

Rules:
- Keep the same {{variable}} placeholders
- Make instructions clearer and more specific
- Add constraints to reduce ambiguity
- Optimize for accuracy

Return ONLY the improved prompt template (no explanation):"""

        return self.llm_fn(meta)

    def _evaluate_prompt(
        self, template: PromptTemplate, test_cases: List[Dict]
    ) -> float:
        """Evaluate a prompt on test cases."""
        scores = []
        for case in test_cases:
            rendered = template.render(**case.get("inputs", {}))
            prediction = self.llm_fn(rendered)
            reference = case.get("expected", "")
            score = self.eval_fn(prediction, reference)
            scores.append(score)
        return sum(scores) / len(scores) if scores else 0.0

    def optimize(
        self,
        template: PromptTemplate,
        test_cases: List[Dict],
        task_description: str = "",
    ) -> OptimizationResult:
        """
        Optimize a prompt template.

        Args:
            template: The prompt to optimize
            test_cases: List of {"inputs": {...}, "expected": "..."}
            task_description: Description of what the prompt should do

        Returns:
            OptimizationResult with best prompt found
        """
        task = task_description or template.description or "general task"

        # Evaluate original
        original_score = self._evaluate_prompt(template, test_cases)
        logger.info(f"Original score: {original_score:.3f}")

        best_template = template
        best_score = original_score
        history = [{"iteration": 0, "score": original_score, "template": template.template}]

        for i in range(1, self.max_iterations + 1):
            # Get improved prompt via meta-prompting
            improved_text = self._meta_prompt(
                best_template.template, best_score, task
            )

            # Create new template with improved text
            candidate = PromptTemplate(
                name=f"{template.name}_v{i}",
                template=improved_text.strip(),
                description=template.description,
                version=f"1.0.{i}",
                system_prompt=template.system_prompt,
                few_shot_examples=template.few_shot_examples,
                tags=template.tags,
            )

            # Evaluate candidate
            candidate_score = self._evaluate_prompt(candidate, test_cases)
            logger.info(f"Iteration {i}: score={candidate_score:.3f}")

            history.append({
                "iteration": i,
                "score": candidate_score,
                "template": improved_text.strip()[:200],
            })

            # Keep if better
            if candidate_score > best_score:
                best_template = candidate
                best_score = candidate_score
                logger.info(f"  ✓ Improvement: {best_score:.3f}")

        return OptimizationResult(
            original_prompt=template,
            optimized_prompt=best_template,
            original_score=original_score,
            optimized_score=best_score,
            improvement=best_score - original_score,
            iterations=self.max_iterations,
            history=history,
        )


class VariantGenerator:
    """Generate A/B test variants of a prompt."""

    def __init__(self, llm_fn: Callable[[str], str]):
        self.llm_fn = llm_fn

    def generate_variants(
        self, template: PromptTemplate, num_variants: int = 3
    ) -> List[PromptTemplate]:
        """Generate diverse prompt variants for A/B testing."""
        meta = f"""Generate {num_variants} different versions of this prompt.
Each should accomplish the same task but use different approaches:
1. More concise version
2. More detailed/explicit version
3. Creative/alternative framing

Original prompt:
---
{template.template}
---

Return each variant separated by "---VARIANT---":"""

        response = self.llm_fn(meta)
        variants = []

        for i, variant_text in enumerate(response.split("---VARIANT---")):
            variant_text = variant_text.strip()
            if variant_text:
                variants.append(PromptTemplate(
                    name=f"{template.name}_variant_{i+1}",
                    template=variant_text,
                    description=f"Variant {i+1} of {template.name}",
                    version=f"1.0.0-variant.{i+1}",
                    system_prompt=template.system_prompt,
                    tags=template.tags + ["variant"],
                ))

        return variants[:num_variants]
