#!/usr/bin/env python3
"""
TokenGraph v1.0 Phase A: unified train with total vocab budget (chars + composition).

Reuses v0.1 character graph + v0.4 MG composition with a hard composition cap so that
total nodes ≈ target budget (8k / 16k).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tokengraph import CharacterTokenizer, TokenGraph
from tokengraph.multilingual import build_graph_from_counts, count_multilingual_candidates
from tokengraph.tokenizer import DEFAULT_LANGS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TokenGraph at a target vocab budget")
    p.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=[8192, 16384],
        help="Target total node counts (default 8k and 16k)",
    )
    p.add_argument(
        "--graph-v01",
        type=Path,
        default=ROOT / "artifacts" / "v0.1" / "token_graph.json",
        help="Character graph base (or will fit if missing with --fit-chars)",
    )
    p.add_argument("--fit-chars", action="store_true", help="Fit char graph from corpus if missing")
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--out-root", type=Path, default=ROOT / "artifacts" / "v1.0")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--min-freq", type=int, default=5)
    p.add_argument("--max-len", type=int, default=12)
    p.add_argument("--score-mode", choices=["mg", "freq"], default="mg")
    return p.parse_args()


def ensure_char_graph(path: Path, corpus_dir: Path, langs: list[str], fit: bool) -> TokenGraph:
    if path.exists():
        return TokenGraph.load(path)
    if not fit:
        raise FileNotFoundError(f"Missing char graph {path}; pass --fit-chars to build")
    print("Fitting character graph from corpus…")
    tok = CharacterTokenizer.fit_from_corpus(corpus_dir, langs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    return tok.graph


def composition_budget(total_budget: int, char_vocab: int) -> int:
    """Composition nodes so char + composition ≈ total_budget (UNK already in char_vocab)."""
    return max(0, total_budget - char_vocab)


def stamp_segmentation(graph: TokenGraph, budget: int, score_mode: str) -> None:
    graph.version = "1.0"
    graph.metadata = {
        **dict(graph.metadata),
        "segmentation": {
            "cost": "min_tokens",
            "tie_break": "longer_then_freq",
            "matcher": "surface_trie_dp",
        },
        "v1_phase_a": {
            "target_budget": budget,
            "score_mode": score_mode,
            "actual_vocab_size": graph.vocab_size,
        },
    }


def main() -> int:
    args = parse_args()
    try:
        base = ensure_char_graph(args.graph_v01, args.corpus_dir, args.langs, args.fit_chars)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    langs = args.langs or list(base.languages) or list(DEFAULT_LANGS)
    existing = set(base.surface_to_id.keys())
    char_n = base.vocab_size
    print(f"Char base: {args.graph_v01} vocab={char_n}")
    print(f"Corpus: {args.corpus_dir}")
    print(f"Languages: {', '.join(langs)}")

    # Count once at max composition need across budgets
    max_comp = max(composition_budget(b, char_n) for b in args.budgets)
    preselect = max(max_comp * 5, 40_000)
    print(f"\nCounting candidates (max_composition needed={max_comp})…")
    counts = count_multilingual_candidates(
        args.corpus_dir,
        langs,
        min_freq=args.min_freq,
        max_len=args.max_len,
        existing_surfaces=existing,
        preselect=preselect,
    )
    print(f"Eligible: {counts['n_eligible']:,}  shortlisted: {len(counts['freq']):,}")

    for budget in args.budgets:
        n_comp = composition_budget(budget, char_n)
        print(f"\n=== Budget {budget} → composition_nodes={n_comp} score={args.score_mode} ===")
        # Fresh copy of char graph each time
        base_copy = TokenGraph.load(args.graph_v01)
        graph, report = build_graph_from_counts(
            base_copy,
            counts,
            score_mode=args.score_mode,
            max_composition_nodes=n_comp,
            min_freq=args.min_freq,
            max_len=args.max_len,
        )
        stamp_segmentation(graph, budget, args.score_mode)
        out_dir = args.out_root / str(budget)
        out_dir.mkdir(parents=True, exist_ok=True)
        graph_path = out_dir / "token_graph.json"
        graph.save(graph_path)
        report = {
            **report,
            "version": "1.0",
            "phase": "A",
            "target_budget": budget,
            "char_vocab": char_n,
            "composition_nodes_target": n_comp,
            "actual_vocab_size": graph.vocab_size,
            "score_mode": args.score_mode,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "graph_path": str(graph_path),
        }
        report_path = out_dir / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"  vocab={graph.vocab_size} shared_ratio={report.get('shared_ratio', 0):.4f}")
        print(f"  Wrote {graph_path}")
        print(f"  Wrote {report_path}")

    print("\nEval tip:")
    print('  python -u scripts/eval_compare.py --graph artifacts/v1.0/8192/token_graph.json \\')
    print("    --baselines-dir artifacts/baselines/8192 --out-dir artifacts/compare/8192")
    print('  python -u scripts/eval_compare.py --graph artifacts/v1.0/16384/token_graph.json \\')
    print("    --baselines-dir artifacts/baselines/16384 --out-dir artifacts/compare/16384")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
