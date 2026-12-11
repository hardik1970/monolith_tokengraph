"""Information-theoretic metrics on tokenizer encode distributions."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from typing import Any, Callable, Dict, Iterable, Optional

EncodeFn = Callable[[str], list[int]]


def unigram_entropy(counts: Counter) -> float:
    """H(T) in bits from token id counts."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log2(p)
    return h


def normalized_entropy(h: float, vocab_size: int) -> float:
    if vocab_size <= 1:
        return 0.0
    return h / math.log2(vocab_size)


def unigram_bpc(h: float, n_tokens: int, n_chars: int) -> float:
    if n_chars <= 0:
        return 0.0
    return h * n_tokens / n_chars


def accumulate_token_counts(
    encode: EncodeFn,
    lines: Iterable[str],
    *,
    normalize: str = "NFC",
) -> tuple[Counter, int, int]:
    """
    Returns (token_id_counts, total_tokens, total_chars) over non-empty lines.
    """
    counts: Counter = Counter()
    n_tokens = 0
    n_chars = 0
    for line in lines:
        line = line.rstrip("\n\r")
        if not line:
            continue
        text = unicodedata.normalize(normalize, line)
        if not text:
            continue
        ids = encode(text)
        if not ids:
            continue
        counts.update(ids)
        n_tokens += len(ids)
        n_chars += len(text)
    return counts, n_tokens, n_chars


def info_metrics_from_counts(
    counts: Counter,
    n_tokens: int,
    n_chars: int,
    *,
    vocab_size: Optional[int] = None,
) -> Dict[str, Any]:
    h = unigram_entropy(counts)
    support = len(counts)
    v = vocab_size if vocab_size is not None else max(support, 1)
    return {
        "unigram_entropy_bits": h,
        "normalized_entropy": normalized_entropy(h, v),
        "vocab_size_ref": v,
        "support_size": support,
        "tokens": n_tokens,
        "chars": n_chars,
        "unigram_bpc": unigram_bpc(h, n_tokens, n_chars),
    }


def evaluate_information(
    encode: EncodeFn,
    lines: Iterable[str],
    *,
    vocab_size: Optional[int] = None,
    normalize: str = "NFC",
) -> Dict[str, Any]:
    counts, n_tokens, n_chars = accumulate_token_counts(
        encode, lines, normalize=normalize
    )
    return info_metrics_from_counts(
        counts, n_tokens, n_chars, vocab_size=vocab_size
    )
