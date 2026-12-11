"""Unit tests for TokenGraph v0.3 DP segmentation."""

from __future__ import annotations

import unittest

from tokengraph import CharacterTokenizer, GraphTokenizer, TokenGraph
from tokengraph.node import TokenNode


def _toy_graph() -> TokenGraph:
    g = TokenGraph(version="0.3", unicode_form="NFC", languages=["en"])
    g.add_node(TokenNode(id=0, surface="<UNK>", frequency=0, depth=0))
    # characters
    chars = {
        "w": 50,
        "a": 80,
        "l": 40,
        "k": 30,
        "i": 60,
        "n": 55,
        "g": 45,
        " ": 100,
        "b": 20,
        "x": 5,
    }
    nid = 1
    for ch, fr in chars.items():
        g.add_node(TokenNode(id=nid, surface=ch, frequency=fr, depth=0))
        nid += 1
    # composition-style multi-char nodes
    g.add_node(TokenNode(id=nid, surface="walk", frequency=20, depth=1, word_count=5))
    nid += 1
    g.add_node(TokenNode(id=nid, surface="ing", frequency=25, depth=1, word_count=8))
    nid += 1
    g.add_node(TokenNode(id=nid, surface="walking", frequency=15, depth=1, word_count=3))
    return g


class TestV03Segment(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = _toy_graph()
        self.gtok = GraphTokenizer(self.graph)
        self.ctok = CharacterTokenizer(self.graph)

    def test_fewer_tokens_than_chars(self) -> None:
        g_ids = self.gtok.encode("walking")
        c_ids = self.ctok.encode("walking")
        self.assertLess(len(g_ids), len(c_ids))
        self.assertEqual(self.gtok.decode(g_ids), "walking")

    def test_prefers_single_walking_token(self) -> None:
        ids = self.gtok.encode("walking")
        # Min token count => one id for "walking"
        self.assertEqual(len(ids), 1)
        self.assertEqual(self.graph.get_surface(ids[0]), "walking")

    def test_roundtrip(self) -> None:
        self.assertTrue(self.gtok.roundtrip_ok("walking"))
        self.assertTrue(self.gtok.roundtrip_ok("walk"))
        self.assertTrue(self.gtok.roundtrip_ok("a b"))

    def test_space_preserved(self) -> None:
        ids = self.gtok.encode("a b")
        self.assertEqual(self.gtok.decode(ids), "a b")

    def test_unk_for_unknown_char(self) -> None:
        ids = self.gtok.encode("walk☺")
        self.assertIn(self.gtok.unk_id, ids)
        self.assertFalse(self.gtok.roundtrip_ok("walk☺"))

    def test_save_load(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "g.json"
            self.gtok.save(path)
            loaded = GraphTokenizer.load(path)
            self.assertEqual(loaded.encode("walking"), self.gtok.encode("walking"))


if __name__ == "__main__":
    unittest.main()
