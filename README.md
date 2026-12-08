# retrieval-lab

Implement and benchmark retrieval methods (BM25, TF-IDF cosine, dense, hybrid RRF) from scratch, with numpy only in the core.

## Methods

- **BM25**: Okapi BM25 with k1=1.5, b=0.75
- **TF-IDF cosine**: TF-IDF vectors with cosine similarity
- **Dense**: Pluggable embedder interface with hashing embedder (deterministic, no dependencies) and brute-force + HNSW indexes
- **Hybrid RRF**: Reciprocal Rank Fusion combining multiple retrievers (Cormack et al. 2009, k=60)

## Setup

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest
```

## CLI

```bash
# Index a directory of text files
retrieval-lab index ./documents

# Query the index
retrieval-lab query "machine learning"

# Evaluate on a JSONL dataset
retrieval-lab eval queries.jsonl
```

## Dataset

Download the BEIR scifact dataset for benchmarking:

```bash
python scripts/fetch_scifact.py
```

## Tests

116 unit tests covering tokenizer, corpus, BM25, TF-IDF, dense retrieval, HNSW, metrics, evaluation, hybrid RRF, and answerability.

```bash
uv run pytest
```

## Answerability Evaluation (R4)

The library includes answerability evaluation: it measures whether the retriever can identify questions the corpus cannot answer. Reports refusal precision and recall alongside Recall@k.

## Benchmark

| Method | Recall@10 | MRR | nDCG@10 | Latency (ms) |
|--------|-----------|-----|---------|--------------|
| BM25 | - | - | - | - |
| TF-IDF | - | - | - | - |
| Dense (brute-force) | - | - | - | - |
| Dense (HNSW) | - | - | - | - |
| Hybrid RRF | - | - | - | - |

Run `retrieval-lab eval data/scifact/queries.jsonl` to populate this table.

## CI

GitHub Actions runs ruff, mypy, and pytest with coverage on Python 3.11 and 3.12. Coverage must be >=85%.

## Limitations

- **No LLM generation**: This is a retrieval library, not a generation framework.
- **Dense embedder**: The default hashing embedder is deterministic but not semantically meaningful. Use `sentence-transformers` as an optional extra for real embeddings.
- **HNSW**: Simplified implementation. Production use should consider faiss or hnswlib.
- **Answerability threshold**: The refusal threshold must be tuned per dataset.

## Next steps

- [ ] IVF index for dense retrieval
- [ ] Real benchmark results on BEIR scifact
- [ ] sentence-transformers integration example
- [ ] Web UI for interactive querying

## Built with an AI coding agent

This project was built with an AI coding agent. The original spec is in `SPEC.md`. The following was verified by running commands:

- 116 unit tests pass (`uv run pytest`)
- Typecheck clean (`uv run mypy src/retrieval_lab`)
- Ruff clean (`uv run ruff check .`)

## License

MIT
