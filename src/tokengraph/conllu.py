"""Minimal CoNLL-U reader (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Union


@dataclass(frozen=True)
class ConlluWord:
    form: str
    lemma: str
    upos: str = "_"
    feats: str = "_"


def iter_conllu_sentences(path: Union[str, Path]) -> Iterator[List[ConlluWord]]:
    """Yield sentences as lists of atomic word tokens (skip multiword range lines)."""
    path = Path(path)
    current: List[ConlluWord] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n\r")
            if not line or line.startswith("#"):
                if not line and current:
                    yield current
                    current = []
                continue
            cols = line.split("\t")
            if len(cols) < 3:
                continue
            tok_id = cols[0]
            # Skip multiword tokens (e.g. 1-2) and empty nodes (e.g. 1.1)
            if "-" in tok_id or "." in tok_id:
                continue
            form = cols[1]
            lemma = cols[2] if len(cols) > 2 else "_"
            upos = cols[3] if len(cols) > 3 else "_"
            feats = cols[5] if len(cols) > 5 else "_"
            current.append(ConlluWord(form=form, lemma=lemma, upos=upos, feats=feats))
        if current:
            yield current


def load_conllu_files(paths: List[Path]) -> List[List[ConlluWord]]:
    sentences: List[List[ConlluWord]] = []
    for path in paths:
        if path.exists():
            sentences.extend(iter_conllu_sentences(path))
    return sentences


_OFFICIAL_SPLIT_SUFFIXES = (
    "-ud-train.conllu",
    "-ud-dev.conllu",
    "-ud-test.conllu",
)


def is_official_ud_conllu(path: Path) -> bool:
    """True for released UD split files (excludes not-to-release and other dumps)."""
    if "not-to-release" in path.parts:
        return False
    name = path.name.lower()
    return any(name.endswith(suf) for suf in _OFFICIAL_SPLIT_SUFFIXES)


def find_conllu_files(
    treebank_dir: Path,
    *,
    official_only: bool = True,
) -> List[Path]:
    """Collect .conllu under a treebank directory.

    By default only official ``*-ud-{train,dev,test}.conllu`` files outside
    ``not-to-release/`` are returned.
    """
    if not treebank_dir.is_dir():
        return []
    files = sorted(treebank_dir.rglob("*.conllu"))
    if official_only:
        files = [f for f in files if is_official_ud_conllu(f)]
    return files
