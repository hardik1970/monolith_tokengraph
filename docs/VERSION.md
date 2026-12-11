# TokenGraph Version Roadmap

This folder is the **implementation source of truth** for each TokenGraph milestone.
The long research essay lives in `New Tokenizer Design.txt`; these files are what you implement against.

> **On hold for exploration:** Active algorithm work moved to **[NPMI-BPE](../Explore/04_npmi_bpe.md)** (`npmi_bpe/`). Research log: [`Explore/`](../Explore/). TokenGraph, Topo, and E-BPE stay frozen for comparison.

## How to use

1. Read the version file for the milestone you are building.
2. Treat **Goal / In scope / Out of scope** as hard constraints.
3. Implement code to match **Data structures**, **Algorithms**, and **Acceptance tests**.
4. Only then move to the next version file.

## Roadmap

| Version | Doc | Status |
|---------|-----|--------|
| v0.1 | [v0.1_character_graph.md](v0.1_character_graph.md) | Complete — atomic character graph |
| v0.2 | [v0.2_composition_graph.md](v0.2_composition_graph.md) | Complete — composition nodes/edges |
| v0.3 | [v0.3_graph_segmentation.md](v0.3_graph_segmentation.md) | Complete — graph path / DP segmentation |
| v0.4 | [v0.4_multilingual_graph.md](v0.4_multilingual_graph.md) | Complete — shared vs language-specific / MG |
| v0.5 | [v0.5_morphology_eval.md](v0.5_morphology_eval.md) | Complete — UD morph + information metrics |
| v0.6 | [v0.6_results_package.md](v0.6_results_package.md) | Complete — fair compare + matched baselines |
| v1.0 | [v1.0_full_tokenizer.md](v1.0_full_tokenizer.md) | Phase A ready — pruning / multi-budget train CLI |
| v1.1 | [v1.1_context_aware.md](v1.1_context_aware.md) | Context-aware path scoring |

## Training data

Balanced IndicCorp subset (6 languages × ~5M whitespace tokens train):

- `data/corpus/{en,hi,mr,ta,te,kn}.train.txt`
- `data/corpus/{en,hi,mr,ta,te,kn}.valid.txt`
- `data/corpus/manifest.json`

## Artifacts

Trained graphs and metrics land under `artifacts/vX.Y/`. Comparisons: `artifacts/compare/`. Baselines: `artifacts/baselines/`.
