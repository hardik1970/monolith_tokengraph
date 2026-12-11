"""Token graph container (v0.1 nodes; v0.2+ edges)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .edge import TokenEdge
from .node import TokenNode

UNK_SURFACE = "<UNK>"
UNK_ID = 0


@dataclass
class TokenGraph:
    version: str = "0.1"
    unicode_form: str = "NFC"
    languages: list[str] = field(default_factory=list)
    nodes: dict[int, TokenNode] = field(default_factory=dict)
    surface_to_id: dict[str, int] = field(default_factory=dict)
    edges: list[TokenEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: TokenNode) -> None:
        self.nodes[node.id] = node
        self.surface_to_id[node.surface] = node.id

    def add_edge(self, edge: TokenEdge) -> None:
        self.edges.append(edge)

    def get_id(self, surface: str, default: Optional[int] = None) -> int:
        if surface in self.surface_to_id:
            return self.surface_to_id[surface]
        if default is not None:
            return default
        return self.surface_to_id.get(UNK_SURFACE, UNK_ID)

    def get_surface(self, node_id: int) -> str:
        node = self.nodes.get(node_id)
        if node is None:
            return UNK_SURFACE
        return node.surface

    @property
    def vocab_size(self) -> int:
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "unicode_form": self.unicode_form,
            "languages": list(self.languages),
            "nodes": [self.nodes[i].to_dict() for i in sorted(self.nodes)],
            "edges": [e.to_dict() for e in self.edges],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenGraph:
        g = cls(
            version=str(data.get("version", "0.1")),
            unicode_form=str(data.get("unicode_form", "NFC")),
            languages=list(data.get("languages", [])),
            metadata=dict(data.get("metadata", {})),
        )
        for nd in data.get("nodes", []):
            g.add_node(TokenNode.from_dict(nd))
        for ed in data.get("edges", []):
            g.add_edge(TokenEdge.from_dict(ed))
        return g

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TokenGraph:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
