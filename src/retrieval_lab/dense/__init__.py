"""Dense retrieval: pluggable embedders and vector indexes."""

from __future__ import annotations

from retrieval_lab.dense.base import DenseIndex, Embedder
from retrieval_lab.dense.brute_force import BruteForceIndex
from retrieval_lab.dense.hashing import HashingEmbedder
from retrieval_lab.dense.retriever import DenseRetriever

__all__ = [
    "BruteForceIndex",
    "DenseIndex",
    "DenseRetriever",
    "Embedder",
    "HashingEmbedder",
]
