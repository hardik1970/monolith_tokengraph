"""v0.3 graph-based DP segmentation over token surfaces."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .graph import UNK_ID, UNK_SURFACE, TokenGraph


@dataclass
class _TrieNode:
    children: dict[str, _TrieNode] = field(default_factory=dict)
    node_id: Optional[int] = None
    frequency: int = 0
    length: int = 0


def build_surface_trie(graph: TokenGraph) -> _TrieNode:
    """Prefix trie of all node surfaces except UNK."""
    root = _TrieNode()
    for node in graph.nodes.values():
        if node.surface == UNK_SURFACE:
            continue
        if not node.surface:
            continue
        cur = root
        for ch in node.surface:
            if ch not in cur.children:
                cur.children[ch] = _TrieNode()
            cur = cur.children[ch]
        cur.node_id = node.id
        cur.frequency = node.frequency
        cur.length = len(node.surface)
    return root


def find_matches(trie: _TrieNode, text: str, start: int) -> list[tuple[int, int, int, int]]:
    """
    All graph surfaces matching text[start:].

    Returns list of (end_index, node_id, length, frequency).
    """
    out: list[tuple[int, int, int, int]] = []
    cur = trie
    i = start
    n = len(text)
    while i < n and text[i] in cur.children:
        cur = cur.children[text[i]]
        i += 1
        if cur.node_id is not None:
            out.append((i, cur.node_id, cur.length, cur.frequency))
    return out


def dp_segment(text: str, graph: TokenGraph, trie: _TrieNode) -> list[int]:
    """
    Min-token-count DP segmentation with tie-break (longer, then higher freq).

    Cost key at each position: (token_count, -len_last, -freq_last); lower is better.
    """
    text = unicodedata.normalize("NFC", text)
    n = len(text)
    if n == 0:
        return []

    unk_id = graph.surface_to_id.get(UNK_SURFACE, UNK_ID)
    # best[i] = (count, -len, -freq) covering text[:i]
    best: list[Optional[tuple[int, int, int]]] = [None] * (n + 1)
    back: list[Optional[tuple[int, int]]] = [None] * (n + 1)  # (prev, node_id)
    best[0] = (0, 0, 0)

    for start in range(n):
        if best[start] is None:
            continue
        matches = find_matches(trie, text, start)
        if not matches:
            ch = text[start]
            nid = graph.surface_to_id.get(ch, unk_id)
            freq = 0
            if nid != unk_id and nid in graph.nodes:
                freq = graph.nodes[nid].frequency
            matches = [(start + 1, nid, 1, freq)]

        base_count = best[start][0]
        for end, nid, length, freq in matches:
            key = (base_count + 1, -length, -freq)
            if best[end] is None or key < best[end]:
                best[end] = key
                back[end] = (start, nid)

    if best[n] is None:
        # Should not happen with UNK fallback; defensive char walk
        return [unk_id] * n

    ids_rev: list[int] = []
    pos = n
    while pos > 0:
        prev, nid = back[pos]  # type: ignore[misc]
        ids_rev.append(nid)
        pos = prev
    ids_rev.reverse()
    return ids_rev


class GraphTokenizer:
    """v0.3 tokenizer: DP path search over graph node surfaces."""

    def __init__(self, graph: TokenGraph, trie: Optional[_TrieNode] = None):
        self.graph = graph
        self._trie = trie if trie is not None else build_surface_trie(graph)

    @property
    def unk_id(self) -> int:
        return self.graph.surface_to_id.get(UNK_SURFACE, UNK_ID)

    def encode(self, text: str) -> list[int]:
        return dp_segment(text, self.graph, self._trie)

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        for i in ids:
            surface = self.graph.get_surface(int(i))
            parts.append(surface)
        return "".join(parts)

    def roundtrip_ok(self, text: str) -> bool:
        text_nfc = unicodedata.normalize("NFC", text)
        ids = self.encode(text_nfc)
        if self.unk_id in ids:
            return False
        return self.decode(ids) == text_nfc

    @classmethod
    def load(cls, path: str | Path) -> GraphTokenizer:
        return cls(TokenGraph.load(path))

    def save(self, path: str | Path) -> None:
        self.graph.save(path)
