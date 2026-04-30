"""Prompts module — template engine."""

from src.prompts.template import (
    PromptTemplate,
    FewShotExample,
    chain_of_thought,
    structured_output,
    role_based,
)

__all__ = [
    "PromptTemplate", "FewShotExample",
    "chain_of_thought", "structured_output", "role_based",
]
