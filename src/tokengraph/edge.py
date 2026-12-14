"""Token edges for TokenGraph (v0.2+)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TokenEdge:
    source: int
    target: int
    relation: str  # "composition" | "continuation"
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "weight": float(self.weight),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenEdge:
        return cls(
            source=int(data["source"]),
            target=int(data["target"]),
            relation=str(data["relation"]),
            weight=float(data.get("weight", 1.0)),
        )
