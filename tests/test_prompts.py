"""Tests for prompt template and versioning."""

import pytest
import tempfile
from src.prompts.template import PromptTemplate, FewShotExample, chain_of_thought
from src.versioning.registry import PromptRegistry


class TestPromptTemplate:
    def test_basic_render(self):
        t = PromptTemplate(name="test", template="Hello {name}, you are {role}.")
        result = t.render(name="Alice", role="engineer")
        assert result == "Hello Alice, you are engineer."

    def test_auto_detect_variables(self):
        t = PromptTemplate(name="test", template="{a} and {b}")
        assert set(t.variables) == {"a", "b"}

    def test_few_shot(self):
        t = PromptTemplate(name="test", template="Classify: {text}")
        t.add_example("I love it", "positive")
        t.add_example("I hate it", "negative")
        rendered = t.render(text="It's okay")
        assert "Example 1" in rendered
        assert "positive" in rendered
        assert "Classify: It's okay" in rendered

    def test_render_messages(self):
        t = PromptTemplate(
            name="test",
            template="Tell me about {topic}",
            system_prompt="You are helpful.",
        )
        msgs = t.render_messages(topic="Python")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["content"] == "Tell me about Python"

    def test_serialization(self):
        t = PromptTemplate(name="test", template="Hi {name}", tags=["greet"])
        d = t.to_dict()
        t2 = PromptTemplate.from_dict(d)
        assert t2.name == "test"
        assert t2.tags == ["greet"]


class TestPromptRegistry:
    def test_register_and_retrieve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = PromptRegistry(storage_dir=tmpdir)
            t = PromptTemplate(name="greeting", template="Hi {name}")
            reg.register(t, score=0.9)

            latest = reg.get_latest("greeting")
            assert latest is not None
            assert "Hi {name}" in latest.template

    def test_get_best(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = PromptRegistry(storage_dir=tmpdir)
            t1 = PromptTemplate(name="qa", template="v1: {q}")
            t2 = PromptTemplate(name="qa", template="v2: {q}")
            reg.register(t1, score=0.6)
            reg.register(t2, score=0.9)

            best = reg.get_best("qa")
            assert "v2" in best.template


class TestBuiltinPatterns:
    def test_chain_of_thought(self):
        t = chain_of_thought("math", "What is 2+2?")
        assert "step by step" in t.template.lower()
        assert "{question}" in t.template
