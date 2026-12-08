"""Exact brute-force vector index.

The whole matrix is stored contiguously and every query is one
``matrix @ query`` product followed by a partial sort, so the result is exact
by construction.  This is the reference the approximate indexes in
:mod:`retrieval_lab.dense.hnsw` and :mod:`retrieval_lab.dense.ivf` are checked
against.
"""

from __future__ import annotations

import numpy as np

from retrieval_lab.dense.base import l2_normalize

__all__ = ["BruteForceIndex"]


class BruteForceIndex:
    """Exact cosine search over every stored vector."""

    name = "brute"

    def __init__(self, vectors: np.ndarray) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        self._vectors = np.ascontiguousarray(l2_normalize(matrix))

    @property
    def n_vectors(self) -> int:
        """Number of indexed vectors."""
        return int(self._vectors.shape[0])

    @property
    def vectors(self) -> np.ndarray:
        """The stored, row-normalised matrix."""
        return self._vectors

    def search(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, scores)`` of the ``k`` most similar vectors."""
        if k <= 0 or self.n_vectors == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        query = l2_normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]
        scores = self._vectors @ query
        k = min(k, self.n_vectors)
        # Keep every vector that reaches the k-th best score, then order them by
        # (-score, index): exact, and ties resolve to the lower index.
        threshold = np.partition(scores, -k)[-k]
        candidates = np.flatnonzero(scores >= threshold)
        order = np.lexsort((candidates, -scores[candidates]))
        best = candidates[order[:k]]
        return best.astype(np.int64), scores[best].astype(np.float32)
