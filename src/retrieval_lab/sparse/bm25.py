"""Okapi BM25.

Score of document ``D`` for query ``Q`` (Robertson & Zaragoza, 2009; formula as
given on https://en.wikipedia.org/wiki/Okapi_BM25)::

    score(D, Q) = sum_{i=1..n} IDF(q_i) * f(q_i, D) * (k1 + 1)
                                        / ( f(q_i, D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(q_i)   = ln( 1 + (N - n(q_i) + 0.5) / (n(q_i) + 0.5) )

where ``f(q_i, D)`` is the term frequency of ``q_i`` in ``D``, ``|D|`` the
document length in tokens, ``avgdl`` the average document length, ``N`` the
number of documents and ``n(q_i)`` the document frequency of ``q_i``.

Defaults ``k1 = 1.5`` and ``b = 0.75`` are the values recommended by Manning,
Raghavan & Schütze, *An Introduction to Information Retrieval* (2009), p. 233;
Wikipedia gives ``k1 in [1.2, 2.0]`` and ``b = 0.75``.

Two deliberate choices, both documented rather than guessed:

* The ``ln(1 + ...)`` form of the IDF is used (the Lucene / BM25+ style
  "non-negative" variant) so that terms occurring in more than half of the
  corpus never get a negative weight.
* Query terms are deduplicated: the sum runs over the *set* of query terms, so a
  term repeated in the query contributes once.  This matches the behaviour of
  Lucene and of the ``rank_bm25`` reference implementation.
"""

from __future__ import annotations

import numpy as np

from retrieval_lab.sparse.base import SparseRetriever
from retrieval_lab.sparse.inverted import InvertedIndex

__all__ = ["BM25Retriever"]


class BM25Retriever(SparseRetriever):
    """Okapi BM25 with the standard ``k1 = 1.5`` / ``b = 0.75`` parameters."""

    name = "bm25"

    def __init__(self, index: InvertedIndex, *, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(index)
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must lie in [0, 1]")
        self.k1 = float(k1)
        self.b = float(b)
        n_docs = index.n_docs
        df = index.document_frequencies().astype(np.float64)
        self._idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = index.avg_doc_length
        if avgdl > 0:
            self._length_norm = (index.doc_lengths / avgdl).astype(np.float32)
        else:  # every document is empty
            self._length_norm = np.zeros(n_docs, dtype=np.float32)

    def idf(self, term_id: int) -> float:
        """Inverse document frequency of a term."""
        return float(self._idf[term_id])

    def _query_term_weight(self, term_id: int, query_tf: int) -> float:
        # Query term frequency is ignored: repeated query terms are deduplicated.
        del query_tf
        return float(self._idf[term_id])

    def _posting_weight(self, term_id: int, docs: np.ndarray, tf: np.ndarray) -> np.ndarray:
        del term_id
        norm = self.k1 * (1.0 - self.b + self.b * self._length_norm[docs])
        weight: np.ndarray = (tf * (self.k1 + 1.0)) / (tf + norm)
        return weight
