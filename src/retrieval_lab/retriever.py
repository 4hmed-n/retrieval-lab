"""Shared retriever interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["Retriever", "ScoredDoc", "top_k_indices"]


@dataclass(frozen=True, slots=True)
class ScoredDoc:
    """A document returned by a retriever, with its score.

    ``score`` is "higher is better" for every retriever in this package.
    """

    doc_id: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Anything that can rank documents for a query string."""

    name: str

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        """Return at most ``k`` documents, best first."""
        ...


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` highest scores, best first.

    Ties are broken by ascending index, which makes the ranking deterministic
    (a plain :func:`numpy.argpartition` would not be).  ``NaN`` scores sort last.
    """
    if k <= 0 or scores.size == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(k, scores.shape[0])
    order = np.argsort(-scores, kind="stable")
    return order[:k]
