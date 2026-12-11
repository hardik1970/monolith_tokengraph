"""v0.4 multilingual composition learner (MG scoring + node tags)."""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from .composition import choose_primary_split
from .edge import TokenEdge
from .graph import UNK_SURFACE, TokenGraph
from .node import TokenNode
from .tokenizer import DEFAULT_LANGS

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable=None, **kwargs):  # type: ignore[misc]
        return iterable if iterable is not None else range(0)


def score_freq(freq: int, word_count: int) -> float:
    """v0.2 global frequency score."""
    return freq * math.log(1.0 + word_count)


def score_mg(
    freq_l: dict[str, int],
    word_count_l: dict[str, int],
    languages: list[str],
) -> float:
    """
    MG(t) = (1/N) * Σ_l s_l(t)
    s_l(t) = freq_l(t) * log(1 + word_count_l(t))
    """
    n = len(languages)
    if n == 0:
        return 0.0
    total = 0.0
    for lang in languages:
        fl = freq_l.get(lang, 0)
        wc = word_count_l.get(lang, 0)
        total += fl * math.log(1.0 + wc)
    return total / n


def _tag_languages(language_count: dict[str, int]) -> tuple[bool, list[str], int]:
    langs = [l for l, c in language_count.items() if c > 0]
    langs_sorted = sorted(langs, key=lambda l: (-language_count[l], l))
    lang_cov = len(langs_sorted)
    shared = lang_cov >= 2
    return shared, langs_sorted, lang_cov


def count_multilingual_candidates(
    corpus_dir: Path,
    languages: list[str],
    min_freq: int,
    max_len: int,
    existing_surfaces: set[str],
    preselect: int,
) -> dict[str, Any]:
    """
    Two-pass corpus count with tqdm.

    Returns dict with freq, word_count, freq_l, word_count_l, n_eligible, shortlist surfaces.
    """
    freq: dict[str, int] = defaultdict(int)

    print("Pass 1/2: global substring frequencies…")
    for lang in languages:
        path = corpus_dir / f"{lang}.train.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing training file: {path}")
        # Count lines for tqdm total if cheap — optional; use unit lines
        with path.open("r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"pass1:{lang}", unit="line"):
                line = unicodedata.normalize("NFC", line.rstrip("\n\r"))
                if not line:
                    continue
                for word in line.split():
                    n = len(word)
                    if n < 2:
                        continue
                    upper = min(max_len, n) + 1
                    for i in range(n):
                        for L in range(2, upper):
                            j = i + L
                            if j > n:
                                break
                            freq[word[i:j]] += 1

    eligible = [
        (s, c)
        for s, c in freq.items()
        if c >= min_freq and s not in existing_surfaces and len(s) >= 2
    ]
    eligible.sort(key=lambda t: (-t[1], t[0]))
    shortlist = [s for s, _ in eligible[:preselect]]
    shortlist_set = set(shortlist)
    freq_short = {s: freq[s] for s in shortlist_set}
    n_eligible = len(eligible)
    del freq
    del eligible

    word_types_global: dict[str, set[str]] = {s: set() for s in shortlist_set}
    word_types_l: dict[str, dict[str, set[str]]] = {
        s: {lang: set() for lang in languages} for s in shortlist_set
    }
    freq_l: dict[str, dict[str, int]] = {s: defaultdict(int) for s in shortlist_set}

    print("Pass 2/2: per-language freq + word_count…")
    for lang in languages:
        path = corpus_dir / f"{lang}.train.txt"
        with path.open("r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"pass2:{lang}", unit="line"):
                line = unicodedata.normalize("NFC", line.rstrip("\n\r"))
                if not line:
                    continue
                for word in line.split():
                    n = len(word)
                    if n < 2:
                        continue
                    upper = min(max_len, n) + 1
                    seen_in_word: set[str] = set()
                    for i in range(n):
                        for L in range(2, upper):
                            j = i + L
                            if j > n:
                                break
                            sub = word[i:j]
                            if sub not in shortlist_set:
                                continue
                            freq_l[sub][lang] += 1
                            if sub not in seen_in_word:
                                word_types_global[sub].add(word)
                                word_types_l[sub][lang].add(word)
                                seen_in_word.add(sub)

    word_count = {s: len(word_types_global[s]) for s in shortlist_set}
    word_count_l = {
        s: {lang: len(word_types_l[s][lang]) for lang in languages} for s in shortlist_set
    }
    freq_l_out = {s: dict(freq_l[s]) for s in shortlist_set}

    return {
        "freq": freq_short,
        "word_count": word_count,
        "freq_l": freq_l_out,
        "word_count_l": word_count_l,
        "n_eligible": n_eligible,
        "shortlist": shortlist,
        "languages": languages,
    }


def _shared_stats(nodes: dict[int, TokenNode]) -> tuple[float, dict[str, int], int]:
    comp = [n for n in nodes.values() if n.depth >= 1]
    if not comp:
        return 0.0, {}, 0
    shared_n = sum(1 for n in comp if n.shared)
    hist: dict[str, int] = defaultdict(int)
    for n in comp:
        cov = len([x for x in n.language_count.values() if x > 0])
        hist[str(cov)] += 1
    return shared_n / len(comp), dict(hist), len(comp)


def build_graph_from_counts(
    base_graph: TokenGraph,
    counts: dict[str, Any],
    score_mode: str = "mg",
    max_composition_nodes: int = 8000,
    min_freq: int = 5,
    max_len: int = 12,
) -> tuple[TokenGraph, dict[str, Any]]:
    """Rank shortlist by score_mode and build composition graph with tags."""
    languages: list[str] = list(counts["languages"])
    freq: dict[str, int] = counts["freq"]
    word_count: dict[str, int] = counts["word_count"]
    freq_l: dict[str, dict[str, int]] = counts["freq_l"]
    word_count_l: dict[str, dict[str, int]] = counts["word_count_l"]

    ranked: list[tuple] = []
    for surface, f in freq.items():
        wc = word_count.get(surface, 0)
        fl = freq_l.get(surface, {})
        wcl = word_count_l.get(surface, {})
        s_freq = score_freq(f, wc)
        s_mg = score_mg(fl, wcl, languages)
        score = s_mg if score_mode == "mg" else s_freq
        ranked.append((surface, f, wc, score, s_freq, s_mg, fl))

    ranked.sort(key=lambda t: (-t[3], -t[1], t[0]))
    selected = ranked[:max_composition_nodes]

    graph = TokenGraph.from_dict(base_graph.to_dict())
    graph.version = "0.4"
    graph.languages = languages
    graph.edges = []

    freq_lookup: dict[str, int] = {}
    for node in graph.nodes.values():
        if node.surface != UNK_SURFACE:
            freq_lookup[node.surface] = node.frequency
            # ensure char nodes have tag defaults
            if not hasattr(node, "shared"):
                pass

    next_id = max(graph.nodes.keys()) + 1 if graph.nodes else 1
    for surface, f, wc, score, s_freq, s_mg, fl in selected:
        freq_lookup[surface] = f

    for surface, f, wc, score, s_freq, s_mg, fl in selected:
        shared, primary, lang_cov = _tag_languages(fl)
        node = TokenNode(
            id=next_id,
            surface=surface,
            frequency=f,
            language_count=dict(fl),
            depth=1,
            word_count=wc,
            shared=shared,
            primary_languages=primary,
        )
        graph.add_node(node)
        next_id += 1

    n_edges = 0
    n_unsplit = 0
    for surface, f, wc, score, s_freq, s_mg, fl in selected:
        split = choose_primary_split(surface, graph.surface_to_id, freq_lookup)
        if split is None:
            n_unsplit += 1
            continue
        a, b = split
        parent_id = graph.surface_to_id[surface]
        graph.add_edge(
            TokenEdge(source=parent_id, target=graph.surface_to_id[a], relation="composition", weight=float(f))
        )
        graph.add_edge(
            TokenEdge(source=parent_id, target=graph.surface_to_id[b], relation="composition", weight=float(f))
        )
        n_edges += 2

    shared_ratio, lang_cov_hist, n_comp = _shared_stats(graph.nodes)
    depth_hist: dict[str, int] = defaultdict(int)
    for node in graph.nodes.values():
        depth_hist[str(node.depth)] += 1

    top_surfaces = [
        {
            "surface": s,
            "frequency": f,
            "word_count": wc,
            "score": score,
            "score_freq": s_freq,
            "score_mg": s_mg,
            "lang_cov": len([1 for c in fl.values() if c > 0]),
            "shared": len([1 for c in fl.values() if c > 0]) >= 2,
            "primary_languages": sorted(
                [L for L, c in fl.items() if c > 0],
                key=lambda L: (-fl.get(L, 0), L),
            ),
        }
        for s, f, wc, score, s_freq, s_mg, fl in selected[:50]
    ]

    report: dict[str, Any] = {
        "version": "0.4",
        "score_mode": score_mode,
        "languages": languages,
        "min_freq": min_freq,
        "max_len": max_len,
        "max_composition_nodes": max_composition_nodes,
        "candidates_eligible": counts["n_eligible"],
        "candidates_shortlisted": len(ranked),
        "composition_nodes_added": len(selected),
        "composition_edges": n_edges,
        "nodes_without_split": n_unsplit,
        "vocab_size": graph.vocab_size,
        "depth_histogram": dict(depth_hist),
        "shared_ratio": shared_ratio,
        "lang_cov_histogram": lang_cov_hist,
        "composition_nodes": n_comp,
        "top_composition_nodes": top_surfaces,
        "base_vocab_size": base_graph.vocab_size,
    }
    graph.metadata = {
        **dict(base_graph.metadata),
        "composition": {
            "score_mode": score_mode,
            "min_freq": min_freq,
            "max_len": max_len,
            "max_composition_nodes": max_composition_nodes,
            "composition_nodes_added": len(selected),
            "composition_edges": n_edges,
            "shared_ratio": shared_ratio,
        },
        "multilingual": {
            "weights": "uniform_1_over_N",
            "mg_formula": "mean_l freq_l * log(1+wc_l)",
        },
    }
    return graph, report


def build_multilingual_composition_graph(
    base_graph: TokenGraph,
    corpus_dir: str | Path,
    languages: Optional[list[str]] = None,
    min_freq: int = 5,
    max_len: int = 12,
    max_composition_nodes: int = 8000,
    score_mode: str = "mg",
    counts: Optional[dict[str, Any]] = None,
) -> tuple[TokenGraph, dict[str, Any]]:
    """
    Build v0.4 composition graph.

    If `counts` is provided, skips corpus scanning (reuse for ablation).
    """
    corpus_dir = Path(corpus_dir)
    languages = list(languages or base_graph.languages or DEFAULT_LANGS)
    existing = set(base_graph.surface_to_id.keys())
    preselect = max(max_composition_nodes * 5, 40_000)

    if counts is None:
        counts = count_multilingual_candidates(
            corpus_dir,
            languages,
            min_freq=min_freq,
            max_len=max_len,
            existing_surfaces=existing,
            preselect=preselect,
        )
    else:
        # ensure languages aligned
        counts = dict(counts)
        counts["languages"] = languages

    return build_graph_from_counts(
        base_graph,
        counts,
        score_mode=score_mode,
        max_composition_nodes=max_composition_nodes,
        min_freq=min_freq,
        max_len=max_len,
    )
