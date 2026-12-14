"""Morphological boundary evaluation (lemma-prefix gold; MBA / root / affix)."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Set, Tuple

from .conllu import ConlluWord


class SurfaceEncoder(Protocol):
    """Encode text to token ids; optionally map id → surface for cut recovery."""

    def encode(self, text: str) -> list[int]: ...


EncodeFn = Callable[[str], list[int]]
SurfaceFn = Callable[[int], str]


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def gold_cuts_lemma_prefix(form: str, lemma: str) -> Set[int]:
    """
    Character offsets (after position) that are gold morph cuts inside the word.
    Empty if lemma unusable or not a proper prefix.
    """
    form_n = nfc(form)
    lemma_n = nfc(lemma)
    if not lemma_n or lemma_n == "_" or lemma_n == form_n:
        return set()
    if not form_n.startswith(lemma_n):
        return set()
    return {len(lemma_n)}


def tokenizer_cuts(
    form: str,
    encode: EncodeFn,
    id_to_surface: SurfaceFn,
) -> Set[int]:
    """Interior cut positions from successive token surfaces covering FORM."""
    form_n = nfc(form)
    ids = encode(form_n)
    cuts: Set[int] = set()
    pos = 0
    for i, tid in enumerate(ids):
        surface = id_to_surface(int(tid))
        if not surface:
            # Unknown / empty — cannot align reliably
            return set()
        if form_n[pos : pos + len(surface)] != surface:
            # Misaligned (e.g. byte pieces) — fall back: no reliable cuts
            return set()
        pos += len(surface)
        if i < len(ids) - 1 and 0 < pos < len(form_n):
            cuts.add(pos)
    return cuts


def mba_stats(gold: Set[int], pred: Set[int]) -> Dict[str, float]:
    n_gold = len(gold)
    n_pred = len(pred)
    if n_gold == 0 and n_pred == 0:
        return {
            "recall": 1.0,
            "precision": 1.0,
            "f1": 1.0,
            "n_gold": 0,
            "n_pred": 0,
            "n_hit": 0,
        }
    hits = len(gold & pred)
    recall = hits / n_gold if n_gold else 0.0
    precision = hits / n_pred if n_pred else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "n_gold": float(n_gold),
        "n_pred": float(n_pred),
        "n_hit": float(hits),
    }


def covering_id_span(
    form: str,
    encode: EncodeFn,
    id_to_surface: SurfaceFn,
    start: int,
    end: int,
) -> Optional[Tuple[int, ...]]:
    """Token-id sequence whose surfaces exactly cover form[start:end]."""
    form_n = nfc(form)
    ids = encode(form_n)
    pos = 0
    span: List[int] = []
    for tid in ids:
        surface = id_to_surface(int(tid))
        if form_n[pos : pos + len(surface)] != surface:
            return None
        tok_start, tok_end = pos, pos + len(surface)
        pos = tok_end
        if tok_end <= start or tok_start >= end:
            continue
        if tok_start < start or tok_end > end:
            return None
        span.append(int(tid))
    if pos != len(form_n):
        return None
    return tuple(span)


def evaluate_morphology(
    sentences: Iterable[List[ConlluWord]],
    encode: EncodeFn,
    id_to_surface: SurfaceFn,
) -> Dict[str, Any]:
    """Aggregate morph metrics over UD sentences (per-word encode)."""
    total_words = 0
    usable = 0
    gold_all = 0
    pred_all = 0
    hit_all = 0

    # lemma -> list of (form, stem_ids or None, cut_respected)
    by_lemma: Dict[str, List[Tuple[str, Optional[Tuple[int, ...]], bool]]] = defaultdict(list)
    # suffix -> Counter of affix id sequences
    affix_seqs: Dict[str, Counter] = defaultdict(Counter)

    for sent in sentences:
        for word in sent:
            form = nfc(word.form)
            lemma = nfc(word.lemma)
            if not form:
                continue
            total_words += 1
            gold = gold_cuts_lemma_prefix(form, lemma)
            pred = tokenizer_cuts(form, encode, id_to_surface)
            stats = mba_stats(gold, pred)
            gold_all += int(stats["n_gold"])
            pred_all += int(stats["n_pred"])
            hit_all += int(stats["n_hit"])

            if gold:
                usable += 1
                cut = next(iter(gold))
                stem_ids = covering_id_span(form, encode, id_to_surface, 0, cut)
                affix = form[cut:]
                affix_ids = covering_id_span(form, encode, id_to_surface, cut, len(form))
                respected = cut in pred
                by_lemma[lemma].append((form, stem_ids, respected))
                if affix and affix_ids is not None:
                    affix_seqs[affix][affix_ids] += 1

    recall = hit_all / gold_all if gold_all else 0.0
    precision = hit_all / pred_all if pred_all else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Root preservation: lemmas with ≥2 forms that have stem_ids
    root_ok = 0
    root_n = 0
    stability_scores: List[float] = []
    for lemma, entries in by_lemma.items():
        forms_with_stem = [(f, s, r) for f, s, r in entries if s is not None]
        if len({f for f, _, _ in forms_with_stem}) < 2:
            continue
        root_n += 1
        stems = [s for _, s, _ in forms_with_stem]
        if stems and all(s == stems[0] for s in stems):
            root_ok += 1
        # Boundary stability: fraction of forms where gold cut respected
        if len(entries) >= 2:
            stability_scores.append(sum(1 for _, _, r in entries if r) / len(entries))

    # Affix consistency: for suffixes with ≥2 occurrences, mode fraction
    affix_scores: List[float] = []
    for _suf, counter in affix_seqs.items():
        total = sum(counter.values())
        if total < 2:
            continue
        mode = counter.most_common(1)[0][1]
        affix_scores.append(mode / total)

    return {
        "words": total_words,
        "lemma_prefix_coverage": usable / total_words if total_words else 0.0,
        "usable_words": usable,
        "mba_recall": recall,
        "mba_precision": precision,
        "mba_f1": f1,
        "n_gold_cuts": gold_all,
        "n_pred_cuts": pred_all,
        "n_hit_cuts": hit_all,
        "root_preservation": root_ok / root_n if root_n else 0.0,
        "root_preservation_n": root_n,
        "affix_consistency": sum(affix_scores) / len(affix_scores) if affix_scores else 0.0,
        "affix_consistency_n": len(affix_scores),
        "boundary_stability": (
            sum(stability_scores) / len(stability_scores) if stability_scores else 0.0
        ),
        "boundary_stability_n": len(stability_scores),
    }
