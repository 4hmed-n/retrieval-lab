"""Shared plumbing for the lexical (sparse) retrievers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

from retrieval_lab.retriever import ScoredDoc, top_k_indices
from retrieval_lab.sparse.inverted import InvertedIndex
from retrieval_lab.tokenizer import tokenize

__all__ = ["SparseRetriever"]


class SparseRetriever(ABC):
    """Template for retrievers that score documents term by term.

    Subclasses implement :meth:`_query_term_weight` (how much one query term
    contributes) and :meth:`_posting_weight` (the per-document factor).
    """

    name: str

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index

    @abstractmethod
    def _query_term_weight(self, term_id: int, query_tf: int) -> float:
        """Weight of a query term occurrence, or ``0.0`` to skip the term."""

    @abstractmethod
    def _posting_weight(self, term_id: int, docs: np.ndarray, tf: np.ndarray) -> np.ndarray:
        """Per-document factor multiplied by the query term weight."""

    def score(self, query: str) -> np.ndarray:
        """Score every document in the corpus for ``query``."""
        scores = np.zeros(self.index.n_docs, dtype=np.float32)
        term_counts = Counter(tokenize(query))
        for term, query_tf in sorted(term_counts.items()):
            term_id = self.index.term_id(term)
            if term_id is None:
                continue
            weight = self._query_term_weight(term_id, query_tf)
            if weight == 0.0:
                continue
            docs, tf = self.index.postings(term_id)
            scores[docs] += weight * self._posting_weight(term_id, docs, tf)
        return scores

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        """Return the ``k`` best scoring documents, best first."""
        if k <= 0:
            return []
        scores = self.score(query)
        order = top_k_indices(scores, k)
        return [ScoredDoc(self.index.doc_ids[i], float(scores[i])) for i in order]
