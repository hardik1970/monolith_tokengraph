# monolith_tokengraph

**TokenGraph** — multilingual graph-based subword tokenizer.

Build a shared character/composition graph over Indic text (`en`, `hi`, `mr`, `ta`, `te`, `kn`), then segment with **min-token dynamic programming** instead of BPE merge replay.

## Status

Frozen reference implementation (v1.0A). Vocab budgets **8192** and **16384** are parameter variants in this repo.

## Layout

```text
src/tokengraph/   # installable package
scripts/          # train CLI
tests/            # fixture-backed unit tests
docs/             # version specs + research notes
configs/          # train budgets and score modes
data/fixtures/    # tiny NFC samples for tests
artifacts/        # local trained graphs (gitignored)
```

## Install

```bash
pip install -e ".[dev]"
```

## Train (local corpus)

Place balanced train/valid files under `data/corpus/{lang}.train.txt`, then:

```bash
python scripts/train_tokengraph.py --fit-chars --budgets 8192 16384
```

Defaults are also listed in `configs/train.yaml`.

## Docs

- `docs/research.md` — narrative and results summary
- `docs/VERSION.md` — milestone roadmap
- `docs/v0.1_*.md` … `v1.0_*.md` — implementation specs

## License

MIT