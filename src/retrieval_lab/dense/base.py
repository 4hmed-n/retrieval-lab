"""Interfaces for the dense side: embedders and vector indexes.

Embedders turn text into fixed-width vectors; indexes search those vectors.
Both are protocols so that any object with the right methods can be plugged in
(including ``sentence-transformers`` models, see
:mod:`retrieval_lab.extras`).

Convention: every vector handed to an index must be L2-normalised, and every
score returned by an index is a cosine similarity, i.e. "higher is better".
For unit vectors ``||a - b||^2 = 2 - 2 * <a, b>``, so a graph or partition
index can rank by similarity alone without ever converting to a distance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["DenseIndex", "Embedder", "l2_normalize"]


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps texts to vectors."""

    name: str

    @property
    def dim(self) -> int:
        """Width of the produced vectors."""
        ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` into a ``(len(texts), dim)`` float array."""
        ...


@runtime_checkable
class DenseIndex(Protocol):
    """Anything that can rank stored vectors against a query vector."""

    name: str

    @property
    def n_vectors(self) -> int:
        """Number of indexed vectors."""
        ...

    def search(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, scores)`` for the ``k`` best matches, best first."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to unit length; all-zero rows are left untouched."""
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized: np.ndarray = array / norms
    return normalized
