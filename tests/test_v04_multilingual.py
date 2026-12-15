"""Unit tests for TokenGraph v0.4 multilingual MG selection."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from tokengraph import GraphTokenizer, TokenGraph, build_multilingual_composition_graph
from tokengraph.multilingual import build_graph_from_counts, score_freq, score_mg
from tokengraph.node import TokenNode


def _char_graph(chars: str, languages: list[str] | None = None) -> TokenGraph:
    g = TokenGraph(
        version="0.1",
        unicode_form="NFC",
        languages=languages or ["aa", "bb"],
    )
    g.add_node(TokenNode(id=0, surface="<UNK>", frequency=0, depth=0))
    for i, ch in enumerate(sorted(set(chars)), start=1):
        g.add_node(TokenNode(id=i, surface=ch, frequency=10, depth=0))
    return g


class TestV04Multilingual(unittest.TestCase):
    def test_score_mg_averages_languages(self) -> None:
        self.assertAlmostEqual(
            score_mg({"aa": 10}, {"aa": 1}, ["aa", "bb"]),
            0.5 * (10 * math.log(2)),
        )

    def test_mg_score_prefers_balanced_over_monolingual_spike(self) -> None:
        langs = ["aa", "bb"]
        # High freq, few word types, one language
        mg_spam = score_mg({"aa": 8000, "bb": 0}, {"aa": 2, "bb": 0}, langs)
        # Lower total freq, strong in both langs with higher wc_l
        mg_shared = score_mg({"aa": 1500, "bb": 1500}, {"aa": 50, "bb": 50}, langs)
        self.assertGreater(mg_shared, mg_spam)
        self.assertGreater(score_freq(8000, 2), score_freq(3000, 5))

    def test_build_from_counts_mg_vs_freq_and_tags(self) -> None:
        base = _char_graph("abqz")
        counts = {
            "languages": ["aa", "bb"],
            "freq": {"qq": 8000, "ab": 3000},
            "word_count": {"qq": 2, "ab": 5},
            "freq_l": {
                "qq": {"aa": 8000},
                "ab": {"aa": 1500, "bb": 1500},
            },
            "word_count_l": {
                "qq": {"aa": 2, "bb": 0},
                "ab": {"aa": 50, "bb": 50},
            },
            "n_eligible": 2,
            "shortlist": ["qq", "ab"],
        }
        _, r_freq = build_graph_from_counts(
            base, counts, score_mode="freq", max_composition_nodes=1
        )
        g_mg, r_mg = build_graph_from_counts(
            base, counts, score_mode="mg", max_composition_nodes=1
        )
        self.assertEqual(r_freq["top_composition_nodes"][0]["surface"], "qq")
        self.assertEqual(r_mg["top_composition_nodes"][0]["surface"], "ab")

        ab = next(n for n in g_mg.nodes.values() if n.surface == "ab")
        self.assertTrue(ab.shared)
        self.assertEqual(set(ab.primary_languages), {"aa", "bb"})
        self.assertGreater(r_mg["shared_ratio"], 0)

        g_freq, _ = build_graph_from_counts(
            base, counts, score_mode="freq", max_composition_nodes=1
        )
        qq = next(n for n in g_freq.nodes.values() if n.surface == "qq")
        self.assertFalse(qq.shared)
        self.assertEqual(qq.primary_languages, ["aa"])

    def test_roundtrip_with_graph_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            text = "ab ab cd cd ab cd\n" * 20
            (root / "aa.train.txt").write_text(text, encoding="utf-8")
            (root / "bb.train.txt").write_text(text, encoding="utf-8")
            base = _char_graph("abcd ")
            graph, _ = build_multilingual_composition_graph(
                base,
                root,
                languages=["aa", "bb"],
                min_freq=2,
                max_len=4,
                max_composition_nodes=10,
                score_mode="mg",
            )
            tok = GraphTokenizer(graph)
            self.assertTrue(tok.roundtrip_ok("ab cd"))
            self.assertEqual(tok.decode(tok.encode("ab cd")), "ab cd")


if __name__ == "__main__":
    unittest.main()
