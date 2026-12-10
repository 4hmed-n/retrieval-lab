# retrieval-lab

Retrieval methods implemented from scratch with numpy only. Includes evaluation metrics and benchmarking tools.

## Methods

- **BM25** — Okapi BM25 (k1=1.5, b=0.75)
- **TF-IDF** — TF-IDF vectors with cosine similarity
- **Dense** — Pluggable embedder interface with brute-force and HNSW indexes
- **Hybrid RRF** — Reciprocal Rank Fusion (Cormack et al. 2009, k=60)
- **Graph** — Entity graph retrieval (GraphRAG-inspired)
- **Tree** — Hierarchical document organization
- **Agentic** — Multi-step retrieval with query reformulation
- **Self-Correcting** — Evaluates and reformulates poor results

## Evaluation Metrics

- Recall@k
- Mean Reciprocal Rank (MRR)
- nDCG@k (graded relevance)
- Answerability (refusal precision/recall)

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from retrieval_lab.corpus import Document, load_corpus
from retrieval_lab.sparse.bm25 import BM25Retriever

docs = load_corpus("./data")
retriever = BM25Retriever(index)
results = retriever.search("query", k=10)
```

## CLI

```bash
# Index a directory
retrieval-lab index ./documents

# Query
retrieval-lab query "machine learning"

# Evaluate
retrieval-lab eval queries.jsonl
```

## Web UI

```bash
python -m retrieval_lab.webui
```

## Dataset

Download BEIR scifact for benchmarking:

```bash
python scripts/fetch_scifact.py
```

## License

MIT
