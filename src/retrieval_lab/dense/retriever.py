"""Dense retriever: embed the query, then search a vector index."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from retrieval_lab.corpus import Document
from retrieval_lab.dense.base import DenseIndex, Embedder
from retrieval_lab.dense.brute_force import BruteForceIndex
from retrieval_lab.retriever import ScoredDoc

__all__ = ["DenseRetriever"]


class DenseRetriever:
    """A retriever backed by an embedder and a vector index."""

    def __init__(
        self,
        index: DenseIndex,
        embedder: Embedder,
        doc_ids: Sequence[str],
        *,
        name: str | None = None,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.doc_ids = list(doc_ids)
        if len(self.doc_ids) != index.n_vectors:
            raise ValueError("doc_ids and the index disagree on the number of documents")
        self.name = name or f"dense-{index.name}"

    @classmethod
    def build(
        cls,
        documents: Sequence[Document],
        embedder: Embedder,
        index_factory: Callable[[np.ndarray], DenseIndex] | None = None,
    ) -> DenseRetriever:
        """Embed ``documents`` and index them with ``index_factory``.

        ``index_factory`` defaults to
        :class:`~retrieval_lab.dense.brute_force.BruteForceIndex`.  Every index
        in this package takes the vector matrix as its single positional
        argument plus its own keyword options, so
        ``lambda vectors: HnswIndex(vectors, m=16)`` works.
        """
        if not documents:
            raise ValueError("cannot build a dense retriever from an empty corpus")
        doc_ids = [document.doc_id for document in documents]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("duplicate document ids in corpus")
        vectors = embedder.embed([document.index_text for document in documents])
        factory = index_factory or BruteForceIndex
        index = factory(vectors)
        return cls(index, embedder, doc_ids)

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        """Return the ``k`` documents whose vectors are closest to the query."""
        if k <= 0:
            return []
        vector = self.embedder.embed([query])[0]
        indices, scores = self.index.search(np.asarray(vector), k)
        return [
            ScoredDoc(self.doc_ids[int(index)], float(score))
            for index, score in zip(indices, scores, strict=True)
        ]
