"""retrieval-lab: retrieval methods implemented from scratch with numpy.

The package provides lexical retrievers (BM25, TF-IDF cosine), a dense retrieval
stack (pluggable embedders plus hand-written brute-force, HNSW-style and IVF
indexes), hybrid fusion via Reciprocal Rank Fusion, an evaluation module
(Recall@k, MRR, nDCG@k), an answerability / refusal evaluator and a CLI.

Core math depends on numpy only.  The optional ``sentence-transformers``
embedder lives in :mod:`retrieval_lab.extras` and is never imported by core
modules.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
