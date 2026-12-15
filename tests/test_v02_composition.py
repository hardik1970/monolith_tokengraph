"""Unit tests for TokenGraph v0.2 composition learner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tokengraph import CharacterTokenizer, TokenGraph, build_composition_graph
from tokengraph.node import TokenNode


def _tiny_char_graph() -> TokenGraph:
    """Minimal character graph covering Latin letters used in the toy corpus."""
    g = TokenGraph(version="0.1", unicode_form="NFC", languages=["en"])
    g.add_node(TokenNode(id=0, surface="<UNK>", frequency=0, depth=0))
    # Include letters appearing in toy words + enough variety
    chars = "abcdefghijklmnopqrstuvwxyz"
    for i, ch in enumerate(chars, start=1):
        g.add_node(TokenNode(id=i, surface=ch, frequency=100, depth=0))
    return g


class TestV02Composition(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.corpus = Path(self.tmp.name)
        # Repeated morphological family so substrings pass min_freq
        words = [
            "walking walking walking walked walked walker walk walks",
            "running running runner runs ran",
            "talking talked talker talks talk",
        ]
        text = "\n".join(words * 20) + "\n"
        (self.corpus / "en.train.txt").write_text(text, encoding="utf-8")
        for lang in ("hi", "mr", "ta", "te", "kn"):
            (self.corpus / f"{lang}.train.txt").write_text(text, encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_composition_nodes_and_edges(self) -> None:
        base = _tiny_char_graph()
        graph, report = build_composition_graph(
            base,
            self.corpus,
            languages=["en"],
            min_freq=2,
            max_len=8,
            max_composition_nodes=50,
        )
        self.assertEqual(graph.version, "0.2")
        self.assertGreater(report["composition_nodes_added"], 0)
        depth1 = [n for n in graph.nodes.values() if n.depth >= 1]
        self.assertGreater(len(depth1), 0)
        self.assertGreater(len(graph.edges), 0)
        self.assertTrue(all(e.relation == "composition" for e in graph.edges))

    def test_char_roundtrip_preserved(self) -> None:
        base = _tiny_char_graph()
        graph, _ = build_composition_graph(
            base,
            self.corpus,
            languages=["en"],
            min_freq=2,
            max_len=8,
            max_composition_nodes=50,
        )
        tok = CharacterTokenizer(graph)
        self.assertTrue(tok.roundtrip_ok("walking"))
        self.assertEqual(tok.decode(tok.encode("talked")), "talked")

    def test_save_load_edges(self) -> None:
        base = _tiny_char_graph()
        graph, _ = build_composition_graph(
            base,
            self.corpus,
            languages=["en"],
            min_freq=2,
            max_len=8,
            max_composition_nodes=50,
        )
        path = self.corpus / "g.json"
        graph.save(path)
        loaded = TokenGraph.load(path)
        self.assertEqual(loaded.version, "0.2")
        self.assertEqual(len(loaded.edges), len(graph.edges))
        self.assertEqual(loaded.vocab_size, graph.vocab_size)
        self.assertIn("word_count", next(n for n in loaded.nodes.values() if n.depth >= 1).to_dict())


if __name__ == "__main__":
    unittest.main()
