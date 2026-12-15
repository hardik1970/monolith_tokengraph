# TokenGraph

Graph-based multilingual tokenizer. Specs: `Version/v0.1`–`v1.1`. Essay: `New Tokenizer Design.txt`.

## Idea

Build a shared character/composition graph over the corpus, then **segment** text by finding a path (min-token DP) rather than learning BPE merges.

## Evolution

| Version | What | Outcome |
|---------|------|---------|
| v0.1 | Atomic character graph | Vocab ~2176; fertility ~7.25 (char-level) |
| v0.2 | Composition nodes (+~8k) | Graph richer; encode still weak without DP |
| v0.3 | Min-token DP segmentation | Macro fertility **~3.64** (clear win vs char) |
| v0.4 | Multilingual MG scoring | SharedRatio ~0.32; fertility ≈ v0.3 (MG ≈ null vs freq) |
| v0.5 | UD morph (lemma-prefix MBA) + info H(T)/BPC | Morph ≫ char but **≪ BPE/Unigram** |
| v0.6 | Official UD only; matched HF baselines; `eval_compare.py` | Fair package |
| v1.0A | Train budgets 8k / 16k | Fertility improves with budget; still ~1.5–1.65× BPE |

## Matched compare (fertility @ ~10k)

| System | Fertility | MBA F1 (macro) |
|--------|----------:|---------------:|
| Unigram | ~2.29 | ~0.123 |
| BPE | ~2.34 | ~0.085 |
| Graph v0.4 | ~3.65 | ~0.043 |
| Char v0.1 | ~7.25 | ~0.057 |

## Data / artifacts

- Train/valid: `data/corpus/`
- Graphs: `artifacts/v0.1` … `artifacts/v1.0/`
- Compare: `artifacts/compare/`

## Status

**Frozen.** Active work moved to NPMI-BPE (`Explore/04_npmi_bpe.md`). TokenGraph remains the reference graph ablation.
