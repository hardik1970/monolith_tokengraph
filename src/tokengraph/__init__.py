"""TokenGraph — multilingual graph-based tokenizer."""

from .composition import build_composition_graph
from .conllu import (
    ConlluWord,
    find_conllu_files,
    is_official_ud_conllu,
    iter_conllu_sentences,
    load_conllu_files,
)
from .edge import TokenEdge
from .graph import TokenGraph
from .info_metrics import evaluate_information, unigram_entropy
from .metrics import TokenizerProtocol, evaluate_lines, summarize_metrics
from .morph_eval import evaluate_morphology, gold_cuts_lemma_prefix, mba_stats
from .multilingual import (
    build_multilingual_composition_graph,
    score_freq,
    score_mg,
)
from .node import TokenNode
from .segment import GraphTokenizer, build_surface_trie, dp_segment
from .tokenizer import CharacterTokenizer

__all__ = [
    "TokenNode",
    "TokenEdge",
    "TokenGraph",
    "CharacterTokenizer",
    "GraphTokenizer",
    "build_surface_trie",
    "dp_segment",
    "build_composition_graph",
    "build_multilingual_composition_graph",
    "score_freq",
    "score_mg",
    "evaluate_lines",
    "summarize_metrics",
    "TokenizerProtocol",
    "ConlluWord",
    "iter_conllu_sentences",
    "load_conllu_files",
    "find_conllu_files",
    "is_official_ud_conllu",
    "gold_cuts_lemma_prefix",
    "mba_stats",
    "evaluate_morphology",
    "unigram_entropy",
    "evaluate_information",
]

__version__ = "0.6.0"
