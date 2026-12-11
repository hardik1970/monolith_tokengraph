"""Character-level TokenGraph tokenizer (v0.1)."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

from .graph import UNK_ID, UNK_SURFACE, TokenGraph
from .node import TokenNode

DEFAULT_LANGS = ["en", "hi", "mr", "ta", "te", "kn"]


class CharacterTokenizer:
    """v0.1 tokenizer: one graph node per Unicode NFC character (+ UNK)."""

    def __init__(self, graph: TokenGraph):
        self.graph = graph

    @property
    def unk_id(self) -> int:
        return self.graph.surface_to_id.get(UNK_SURFACE, UNK_ID)

    def encode(self, text: str) -> list[int]:
        text = unicodedata.normalize("NFC", text)
        unk = self.unk_id
        stoi = self.graph.surface_to_id
        return [stoi.get(ch, unk) for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        for i in ids:
            surface = self.graph.get_surface(int(i))
            if surface == UNK_SURFACE:
                parts.append(UNK_SURFACE)
            else:
                parts.append(surface)
        return "".join(parts)

    def roundtrip_ok(self, text: str) -> bool:
        text_nfc = unicodedata.normalize("NFC", text)
        ids = self.encode(text_nfc)
        if self.unk_id in ids:
            return False
        return self.decode(ids) == text_nfc

    @classmethod
    def fit_from_corpus(
        cls,
        corpus_dir: str | Path,
        languages: Optional[list[str]] = None,
    ) -> CharacterTokenizer:
        corpus_dir = Path(corpus_dir)
        languages = list(languages or DEFAULT_LANGS)

        # surface -> total freq; surface -> lang -> freq
        freq: dict[str, int] = defaultdict(int)
        lang_freq: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        lines_seen = 0
        chars_seen = 0
        whitespace_tokens_seen = 0

        for lang in languages:
            path = corpus_dir / f"{lang}.train.txt"
            if not path.exists():
                raise FileNotFoundError(f"Missing training file: {path}")
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n\r")
                    if not line:
                        continue
                    line = unicodedata.normalize("NFC", line)
                    lines_seen += 1
                    whitespace_tokens_seen += len(line.split())
                    for ch in line:
                        freq[ch] += 1
                        lang_freq[ch][lang] += 1
                        chars_seen += 1

        # Stable ids: UNK=0, then frequency desc, surface asc
        ordered = sorted(freq.keys(), key=lambda s: (-freq[s], s))
        graph = TokenGraph(
            version="0.1",
            unicode_form="NFC",
            languages=languages,
            metadata={
                "train_lines": lines_seen,
                "train_chars": chars_seen,
                "train_whitespace_tokens": whitespace_tokens_seen,
                "vocab_chars": len(ordered),
            },
        )
        graph.add_node(
            TokenNode(
                id=UNK_ID,
                surface=UNK_SURFACE,
                frequency=0,
                language_count={},
                depth=0,
            )
        )
        for i, surface in enumerate(ordered, start=1):
            graph.add_node(
                TokenNode(
                    id=i,
                    surface=surface,
                    frequency=freq[surface],
                    language_count=dict(lang_freq[surface]),
                    depth=0,
                )
            )
        return cls(graph)

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        return cls(TokenGraph.load(path))

    def save(self, path: str | Path) -> None:
        self.graph.save(path)
