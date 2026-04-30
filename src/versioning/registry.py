"""
Prompt Version Control — track prompt versions, compare performance over time.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.prompts.template import PromptTemplate

logger = logging.getLogger(__name__)


class PromptVersion:
    """A versioned snapshot of a prompt with its evaluation score."""

    def __init__(
        self,
        template: PromptTemplate,
        score: Optional[float] = None,
        notes: str = "",
    ):
        self.template = template
        self.score = score
        self.notes = notes
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        return {
            "template": self.template.to_dict(),
            "score": self.score,
            "notes": self.notes,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PromptVersion":
        v = cls(
            template=PromptTemplate.from_dict(data["template"]),
            score=data.get("score"),
            notes=data.get("notes", ""),
        )
        v.timestamp = data.get("timestamp", v.timestamp)
        return v


class PromptRegistry:
    """
    Registry for managing prompt versions.

    Features:
      - Version history per prompt name
      - Score tracking across versions
      - Save/load from disk
      - Rollback to previous versions
    """

    def __init__(self, storage_dir: str = "data/experiments"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._registry: Dict[str, List[PromptVersion]] = {}
        self._load()

    def _load(self):
        """Load registry from disk."""
        index_file = self.storage_dir / "registry.json"
        if index_file.exists():
            with open(index_file) as f:
                data = json.load(f)
            for name, versions in data.items():
                self._registry[name] = [
                    PromptVersion.from_dict(v) for v in versions
                ]

    def _save(self):
        """Persist registry to disk."""
        data = {}
        for name, versions in self._registry.items():
            data[name] = [v.to_dict() for v in versions]

        with open(self.storage_dir / "registry.json", "w") as f:
            json.dump(data, f, indent=2)

    def register(
        self,
        template: PromptTemplate,
        score: Optional[float] = None,
        notes: str = "",
    ) -> str:
        """
        Register a new version of a prompt.

        Returns:
            Version string (e.g., "1.0.3")
        """
        name = template.name

        if name not in self._registry:
            self._registry[name] = []

        version_num = len(self._registry[name]) + 1
        template.version = f"1.0.{version_num}"

        version = PromptVersion(template=template, score=score, notes=notes)
        self._registry[name].append(version)
        self._save()

        logger.info(f"Registered {name} v{template.version} (score={score})")
        return template.version

    def get_latest(self, name: str) -> Optional[PromptTemplate]:
        """Get the latest version of a prompt."""
        if name not in self._registry or not self._registry[name]:
            return None
        return self._registry[name][-1].template

    def get_best(self, name: str) -> Optional[PromptTemplate]:
        """Get the version with the highest score."""
        if name not in self._registry:
            return None

        versions_with_scores = [
            v for v in self._registry[name] if v.score is not None
        ]
        if not versions_with_scores:
            return self.get_latest(name)

        best = max(versions_with_scores, key=lambda v: v.score)
        return best.template

    def get_history(self, name: str) -> List[Dict]:
        """Get version history for a prompt."""
        if name not in self._registry:
            return []

        return [
            {
                "version": v.template.version,
                "score": v.score,
                "notes": v.notes,
                "timestamp": v.timestamp,
            }
            for v in self._registry[name]
        ]

    def list_prompts(self) -> List[str]:
        """List all registered prompt names."""
        return list(self._registry.keys())

    def rollback(self, name: str, version: str) -> Optional[PromptTemplate]:
        """Rollback to a specific version."""
        if name not in self._registry:
            return None

        for v in self._registry[name]:
            if v.template.version == version:
                return v.template
        return None
