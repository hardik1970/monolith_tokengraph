"""Evaluation metrics for TokenGraph tokenizers."""

from __future__ import annotations

import statistics
import unicodedata
from typing import Any, Iterable, Protocol, runtime_checkable


@runtime_checkable
class TokenizerProtocol(Protocol):
    @property
    def unk_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def evaluate_lines(
    tokenizer: TokenizerProtocol,
    lines: Iterable[str],
) -> dict[str, Any]:
    """
    Aggregate metrics over lines.

    tokens = encoded id length (spaces are tokens)
    words  = whitespace splits on the original line
    """
    total_tokens = 0
    total_words = 0
    total_bytes = 0
    total_chars = 0
    total_unk = 0
    seq_lens: list[int] = []
    line_count = 0
    unk_id = tokenizer.unk_id

    for line in lines:
        line = line.rstrip("\n\r")
        if not line:
            continue
        text = unicodedata.normalize("NFC", line)
        ids = tokenizer.encode(text)
        n_tok = len(ids)
        n_words = len(text.split())
        if n_words == 0:
            continue
        line_count += 1
        total_tokens += n_tok
        total_words += n_words
        total_bytes += len(text.encode("utf-8"))
        total_chars += len(text)
        total_unk += sum(1 for i in ids if i == unk_id)
        seq_lens.append(n_tok)

    if total_tokens == 0 or total_words == 0:
        return {
            "lines": 0,
            "tokens": 0,
            "words": 0,
            "fertility": 0.0,
            "bpt": 0.0,
            "cpt": 0.0,
            "unk_rate": 0.0,
            "seq_len": {"mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0},
        }

    seq_sorted = sorted(float(x) for x in seq_lens)
    return {
        "lines": line_count,
        "tokens": total_tokens,
        "words": total_words,
        "chars": total_chars,
        "utf8_bytes": total_bytes,
        "unk_tokens": total_unk,
        "fertility": total_tokens / total_words,
        "bpt": total_bytes / total_tokens,
        "cpt": total_chars / total_tokens,
        "unk_rate": total_unk / total_tokens,
        "seq_len": {
            "mean": statistics.fmean(seq_sorted),
            "median": statistics.median(seq_sorted),
            "p95": _percentile(seq_sorted, 95),
            "p99": _percentile(seq_sorted, 99),
        },
    }


def summarize_metrics(per_lang: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Macro-average key scalars across languages."""
    keys = ["fertility", "bpt", "cpt", "unk_rate"]
    macro: dict[str, float] = {}
    langs = list(per_lang.keys())
    if not langs:
        return {"per_language": per_lang, "macro": {}}
    for k in keys:
        macro[k] = sum(float(per_lang[l][k]) for l in langs) / len(langs)
    # Optional mean seq_len if present
    if all("seq_len" in per_lang[l] for l in langs):
        macro["seq_len_mean"] = sum(float(per_lang[l]["seq_len"]["mean"]) for l in langs) / len(langs)
    return {"per_language": per_lang, "macro": macro, "languages": langs}
