# retrieval-lab

Implement and benchmark retrieval methods (BM25, TF-IDF cosine, dense, hybrid RRF) from scratch, with numpy only in the core.

## Setup

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest
```

See SPEC.md for the full specification and the implementation decisions.
