"""Unit tests for TokenGraph v0.1 character tokenizer."""

from __future__ import annotations

import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from tokengraph import CharacterTokenizer, evaluate_lines, summarize_metrics
from tokengraph.graph import UNK_ID, UNK_SURFACE


class TestV01Roundtrip(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.corpus = Path(self.tmp.name)
        # Tiny multilingual-ish toy corpus
        (self.corpus / "en.train.txt").write_text("hello world\ncat sat\n", encoding="utf-8")
        (self.corpus / "hi.train.txt").write_text("नमस्ते दुनिया\n", encoding="utf-8")
        for lang in ("mr", "ta", "te", "kn"):
            (self.corpus / f"{lang}.train.txt").write_text("abc\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fit_encode_decode_roundtrip(self) -> None:
        tok = CharacterTokenizer.fit_from_corpus(self.corpus)
        self.assertEqual(tok.unk_id, UNK_ID)
        self.assertEqual(tok.graph.nodes[UNK_ID].surface, UNK_SURFACE)
        self.assertGreater(tok.graph.vocab_size, 1)

        samples = ["hello world", "cat sat", "नमस्ते दुनिया", "a b c"]
        for s in samples:
            s_nfc = unicodedata.normalize("NFC", s)
            ids = tok.encode(s_nfc)
            self.assertNotIn(tok.unk_id, ids, msg=f"unexpected UNK in {s!r}")
            self.assertEqual(tok.decode(ids), s_nfc)
            self.assertTrue(tok.roundtrip_ok(s_nfc))

    def test_unk_for_unseen_char(self) -> None:
        tok = CharacterTokenizer.fit_from_corpus(self.corpus)
        ids = tok.encode("hello☺")  # ☺ unlikely in toy corpus
        self.assertIn(tok.unk_id, ids)
        self.assertFalse(tok.roundtrip_ok("hello☺"))

    def test_save_load(self) -> None:
        tok = CharacterTokenizer.fit_from_corpus(self.corpus)
        path = self.corpus / "graph.json"
        tok.save(path)
        tok2 = CharacterTokenizer.load(path)
        self.assertEqual(tok.encode("hello"), tok2.encode("hello"))
        self.assertEqual(tok.graph.vocab_size, tok2.graph.vocab_size)

    def test_metrics_shapes(self) -> None:
        tok = CharacterTokenizer.fit_from_corpus(self.corpus)
        m = evaluate_lines(tok, ["hello world", "cat sat"])
        self.assertGreater(m["tokens"], 0)
        self.assertGreater(m["fertility"], 0)
        self.assertAlmostEqual(m["cpt"], 1.0, places=5)
        summary = summarize_metrics({"en": m})
        self.assertIn("macro", summary)
        self.assertIn("fertility", summary["macro"])


if __name__ == "__main__":
    unittest.main()
