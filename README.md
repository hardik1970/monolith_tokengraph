# monolith_tokengraph

**TokenGraph** — multilingual graph-based subword tokenizer for Indic text (`en`, `hi`, `mr`, `ta`, `te`, `kn`).

Build a shared character/composition graph, then segment with **min-token dynamic programming** instead of BPE merge replay.

## Package

Installable code lives under `src/tokengraph/`:

- `TokenGraph` / `TokenNode` / `TokenEdge` — graph container
- `CharacterTokenizer` — NFC character inventory (v0.1)
- `GraphTokenizer` + `dp_segment` — min-token DP encode
- `build_composition_graph` / multilingual MG scoring
- Metrics helpers (fertility, MBA, information)

```bash
pip install -e .
```

## Status

Core package landed. Train CLI, configs, and docs come next.

## License

MIT