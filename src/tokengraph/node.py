"""Atomic token node for TokenGraph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenNode:
    id: int
    surface: str
    frequency: int = 0
    language_count: dict[str, int] = field(default_factory=dict)
    depth: int = 0
    word_count: int = 0
    shared: bool = False
    primary_languages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "surface": self.surface,
            "frequency": self.frequency,
            "language_count": dict(self.language_count),
            "depth": self.depth,
            "word_count": self.word_count,
            "shared": self.shared,
            "primary_languages": list(self.primary_languages),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenNode:
        return cls(
            id=int(data["id"]),
            surface=str(data["surface"]),
            frequency=int(data.get("frequency", 0)),
            language_count={str(k): int(v) for k, v in data.get("language_count", {}).items()},
            depth=int(data.get("depth", 0)),
            word_count=int(data.get("word_count", 0)),
            shared=bool(data.get("shared", False)),
            primary_languages=[str(x) for x in data.get("primary_languages", [])],
        )
