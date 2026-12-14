"""v0.2 composition-graph learner: multi-char nodes + composition edges."""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from .edge import TokenEdge
from .graph import UNK_SURFACE, TokenGraph
from .node import TokenNode
from .tokenizer import DEFAULT_LANGS


def _score(freq: int, word_count: int) -> float:
    return freq * math.log(1.0 + word_count)


def count_candidates(
    corpus_dir: Path,
    languages: list[str],
    min_freq: int,
    max_len: int,
    existing_surfaces: set[str],
    preselect: int,
) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, int]], int]:
    """
    Stream train files; count substring freq and distinct word types.

    Pass 1 counts frequencies. Pass 2 computes word_count / lang_freq only for
    the top-`preselect` new surfaces by frequency (memory bound).
    """
    freq: dict[str, int] = defaultdict(int)

    for lang in languages:
        path = corpus_dir / f"{lang}.train.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing training file: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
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
    shortlist = {s for s, _ in eligible[:preselect]}
    freq_short = {s: freq[s] for s in shortlist}
    del freq

    word_types: dict[str, set[str]] = {s: set() for s in shortlist}
    lang_freq: dict[str, dict[str, int]] = {s: defaultdict(int) for s in shortlist}

    for lang in languages:
        path = corpus_dir / f"{lang}.train.txt"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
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
                            if sub not in shortlist:
                                continue
                            lang_freq[sub][lang] += 1
                            if sub not in seen_in_word:
                                word_types[sub].add(word)
                                seen_in_word.add(sub)

    word_count = {s: len(word_types[s]) for s in shortlist}
    lang_out = {s: dict(lang_freq[s]) for s in shortlist}
    return freq_short, word_count, lang_out, len(eligible)


def choose_primary_split(
    surface: str,
    surface_to_id: dict[str, int],
    freq_lookup: dict[str, int],
) -> Optional[tuple[str, str]]:
    """
    Choose S = A + B maximizing min(freq(A), freq(B));
    both parts must exist as nodes; prefer longer |A| on ties.
    """
    best: Optional[tuple[str, str]] = None
    best_key: Optional[tuple[int, int]] = None  # (min_freq, len_A)
    n = len(surface)
    for i in range(1, n):
        a, b = surface[:i], surface[i:]
        if a not in surface_to_id or b not in surface_to_id:
            continue
        if a == UNK_SURFACE or b == UNK_SURFACE:
            continue
        fa = freq_lookup.get(a, 0)
        fb = freq_lookup.get(b, 0)
        key = (min(fa, fb), i)
        if best_key is None or key > best_key:
            best_key = key
            best = (a, b)
    return best


def build_composition_graph(
    base_graph: TokenGraph,
    corpus_dir: str | Path,
    languages: Optional[list[str]] = None,
    min_freq: int = 5,
    max_len: int = 12,
    max_composition_nodes: int = 8000,
) -> tuple[TokenGraph, dict[str, Any]]:
    """
    Extend a v0.1 character graph with composition nodes and edges.
    """
    corpus_dir = Path(corpus_dir)
    languages = list(languages or base_graph.languages or DEFAULT_LANGS)
    existing = set(base_graph.surface_to_id.keys())
    preselect = max(max_composition_nodes * 5, 40_000)

    freq, word_count, lang_freq, n_eligible = count_candidates(
        corpus_dir,
        languages,
        min_freq=min_freq,
        max_len=max_len,
        existing_surfaces=existing,
        preselect=preselect,
    )

    ranked = []
    for surface, f in freq.items():
        wc = word_count.get(surface, 0)
        ranked.append((surface, f, wc, _score(f, wc)))
    ranked.sort(key=lambda t: (-t[3], -t[1], t[0]))
    selected = ranked[:max_composition_nodes]

    # Clone base graph into v0.2
    graph = TokenGraph.from_dict(base_graph.to_dict())
    graph.version = "0.2"
    graph.languages = languages
    graph.edges = []

    freq_lookup: dict[str, int] = {}
    for node in graph.nodes.values():
        if node.surface != UNK_SURFACE:
            freq_lookup[node.surface] = node.frequency

    next_id = max(graph.nodes.keys()) + 1 if graph.nodes else 1
    for surface, f, wc, sc in selected:
        freq_lookup[surface] = f

    for surface, f, wc, sc in selected:
        node = TokenNode(
            id=next_id,
            surface=surface,
            frequency=f,
            language_count=lang_freq.get(surface, {}),
            depth=1,
            word_count=wc,
        )
        graph.add_node(node)
        next_id += 1

    n_edges = 0
    n_unsplit = 0
    for surface, f, wc, sc in selected:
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

    depth_hist: dict[str, int] = defaultdict(int)
    for node in graph.nodes.values():
        depth_hist[str(node.depth)] += 1

    top_surfaces = [
        {"surface": s, "frequency": f, "word_count": wc, "score": sc}
        for s, f, wc, sc in selected[:50]
    ]

    report: dict[str, Any] = {
        "version": "0.2",
        "languages": languages,
        "min_freq": min_freq,
        "max_len": max_len,
        "max_composition_nodes": max_composition_nodes,
        "candidates_eligible": n_eligible,
        "candidates_shortlisted": len(ranked),
        "composition_nodes_added": len(selected),
        "composition_edges": n_edges,
        "nodes_without_split": n_unsplit,
        "vocab_size": graph.vocab_size,
        "depth_histogram": dict(depth_hist),
        "top_composition_nodes": top_surfaces,
        "base_vocab_size": base_graph.vocab_size,
    }
    graph.metadata = {
        **dict(base_graph.metadata),
        "composition": {
            "min_freq": min_freq,
            "max_len": max_len,
            "max_composition_nodes": max_composition_nodes,
            "composition_nodes_added": len(selected),
            "composition_edges": n_edges,
        },
    }
    return graph, report
