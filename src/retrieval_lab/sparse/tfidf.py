"""TF-IDF cosine retrieval.

Vectors are built with the *ltc* weighting scheme of Manning, Raghavan &
Schütze, *An Introduction to Information Retrieval* (2009), §6.4 (log-frequency
term weight, inverse document frequency, cosine normalisation):

    w(t, d) = (1 + ln tf(t, d)) * ln(N / df(t))    if tf(t, d) > 0, else 0

    score(D, Q) = <w_Q, w_D> / (||w_Q|| * ||w_D||)

where ``tf(t, d)`` is the term frequency of ``t`` in ``d``, ``df(t)`` the number
of documents containing ``t`` and ``N`` the corpus size.  Because every weight is
non-negative the score lies in ``[0, 1]`` and equals 1 for identical directions.

Two deliberate choices, both documented rather than guessed:

* ``ln(N / df)`` is the textbook IDF (IIR eq. 6.7).  A term occurring in every
  document therefore gets weight 0 and contributes nothing, which is why the
  retriever skips such terms entirely.
* Out-of-vocabulary query terms are dropped before the query norm is computed,
  so an unknown word cannot shrink the score of an otherwise perfect match.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from retrieval_lab.sparse.base import SparseRetriever
from retrieval_lab.sparse.inverted import InvertedIndex

__all__ = ["TfidfRetriever"]


class TfidfRetriever(SparseRetriever):
    """Cosine similarity between log-frequency TF-IDF vectors."""

    name = "tfidf"

    def __init__(self, index: InvertedIndex) -> None:
        super().__init__(index)
        df = index.document_frequencies().astype(np.float64)
        # df > 0 for every indexed term; np.maximum guards against 0 / 0.
        idf = np.log(max(index.n_docs, 1) / np.maximum(df, 1.0))
        self._idf = idf.astype(np.float32)

        squared_norms = np.zeros(index.n_docs, dtype=np.float64)
        for term_id in range(index.n_terms):
            docs, tf = index.postings(term_id)
            weights = (1.0 + np.log(tf)) * self._idf[term_id]
            squared_norms[docs] += weights.astype(np.float64) ** 2
        norms = np.sqrt(squared_norms)
        # Documents without any weighted term keep a unit norm so the final
        # division cannot produce NaN; their score is 0 anyway.
        norms[norms == 0.0] = 1.0
        self._doc_norms = norms.astype(np.float32)

    def idf(self, term_id: int) -> float:
        """Inverse document frequency of a term: ``ln(N / df)``."""
        return float(self._idf[term_id])

    def _query_term_weight(self, term_id: int, query_tf: int) -> float:
        return float((1.0 + math.log(query_tf)) * self._idf[term_id])

    def _posting_weight(self, term_id: int, docs: np.ndarray, tf: np.ndarray) -> np.ndarray:
        del docs
        weight: np.ndarray = (1.0 + np.log(tf)) * self._idf[term_id]
        return weight

    def _finalize(self, scores: np.ndarray, query_weights: Sequence[float]) -> np.ndarray:
        query_norm = math.sqrt(sum(weight * weight for weight in query_weights))
        if query_norm > 0.0:
            scores = scores / query_norm
        return np.asarray(scores / self._doc_norms)
