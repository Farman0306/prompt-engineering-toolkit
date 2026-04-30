"""
Prompt Template Engine — structured prompt management with variables,
few-shot examples, and chain-of-thought patterns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class FewShotExample:
    """A single few-shot example."""
    input: str
    output: str
    explanation: str = ""


@dataclass
class PromptTemplate:
    """
    A versioned, parameterized prompt template.

    Supports:
      - Variable substitution: {variable_name}
      - Few-shot examples injection
      - Chain-of-thought instruction
      - System/user message separation
      - Metadata and tagging
    """

    name: str
    template: str
    description: str = ""
    version: str = "1.0.0"
    variables: List[str] = field(default_factory=list)
    few_shot_examples: List[FewShotExample] = field(default_factory=list)
    system_prompt: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Auto-detect variables from template
        if not self.variables:
            self.variables = re.findall(r'\{(\w+)\}', self.template)

    def render(self, **kwargs) -> str:
        """
        Render the template with provided variables.

        Args:
            **kwargs: Variable values to substitute

        Returns:
            Rendered prompt string
        """
        prompt_parts = []

        # Add few-shot examples if present
        if self.few_shot_examples:
            prompt_parts.append("Here are some examples:\n")
            for i, ex in enumerate(self.few_shot_examples, 1):
                prompt_parts.append(f"Example {i}:")
                prompt_parts.append(f"  Input: {ex.input}")
                prompt_parts.append(f"  Output: {ex.output}")
                if ex.explanation:
                    prompt_parts.append(f"  Reasoning: {ex.explanation}")
                prompt_parts.append("")

            prompt_parts.append("Now handle this:\n")

        # Render main template
        rendered = self.template
        for var in self.variables:
            if var in kwargs:
                rendered = rendered.replace(f"{{{var}}}", str(kwargs[var]))

        prompt_parts.append(rendered)
        return "\n".join(prompt_parts)

    def render_messages(self, **kwargs) -> List[Dict[str, str]]:
        """Render as chat messages (system + user)."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.render(**kwargs)})
        return messages

    def add_example(self, input: str, output: str, explanation: str = "") -> None:
        """Add a few-shot example."""
        self.few_shot_examples.append(
            FewShotExample(input=input, output=output, explanation=explanation)
        )

    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "template": self.template,
            "description": self.description,
            "version": self.version,
            "variables": self.variables,
            "few_shot_examples": [
                {"input": e.input, "output": e.output, "explanation": e.explanation}
                for e in self.few_shot_examples
            ],
            "system_prompt": self.system_prompt,
            "tags": self.tags,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PromptTemplate":
        """Deserialize from dictionary."""
        examples = [
            FewShotExample(**ex) for ex in data.get("few_shot_examples", [])
        ]
        return cls(
            name=data["name"],
            template=data["template"],
            description=data.get("description", ""),
            version=data.get("version", "1.0.0"),
            variables=data.get("variables", []),
            few_shot_examples=examples,
            system_prompt=data.get("system_prompt", ""),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_file(cls, path: str) -> "PromptTemplate":
        """Load from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str) -> None:
        """Save to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# ─── Built-in Patterns ────────────────────────────────────────────────────────


def chain_of_thought(task: str, question: str) -> PromptTemplate:
    """Create a chain-of-thought prompt template."""
    return PromptTemplate(
        name=f"cot_{task}",
        template=(
            f"Task: {task}\n\n"
            "Think step by step:\n"
            "1. First, identify the key information.\n"
            "2. Then, reason through the problem.\n"
            "3. Finally, provide your answer.\n\n"
            "Question: {question}\n\n"
            "Let's think step by step:"
        ),
        description=f"Chain-of-thought prompt for {task}",
        tags=["cot", task],
    )


def structured_output(schema_description: str) -> PromptTemplate:
    """Create a structured output prompt template."""
    return PromptTemplate(
        name="structured_output",
        template=(
            "Extract the following information and return ONLY valid JSON.\n\n"
            f"Schema: {schema_description}\n\n"
            "Input: {input}\n\n"
            "Output (JSON only):"
        ),
        system_prompt="You are a precise data extraction assistant. Return only valid JSON.",
        description="Structured JSON output extraction",
        tags=["structured", "json"],
    )


def role_based(role: str, task: str) -> PromptTemplate:
    """Create a role-based prompt template."""
    return PromptTemplate(
        name=f"role_{role}",
        template="{input}",
        system_prompt=f"You are a {role}. {task}",
        description=f"Role-based prompt: {role}",
        tags=["role", role],
    )
