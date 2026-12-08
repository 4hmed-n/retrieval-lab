"""Inverted index used by the lexical retrievers.

The index is a term-by-document matrix in CSR form (rows = terms, columns =
documents) holding raw term frequencies.  It is built with numpy only:

1. every document is tokenised and every token is mapped to a term id;
2. the ``(term id, document id)`` pairs are packed into a single ``int64`` key;
3. :func:`numpy.unique` collapses the keys into unique pairs with counts, which
   yields the sorted postings lists and their term frequencies in one pass.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from retrieval_lab.corpus import Document
from retrieval_lab.tokenizer import tokenize

__all__ = ["InvertedIndex"]


class InvertedIndex:
    """A CSR term-document matrix of raw term frequencies.

    Attributes
    ----------
    doc_ids:
        Document identifiers, indexed by document id (column).
    vocab:
        Mapping from term string to term id (row).
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        vocab: dict[str, int],
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        doc_lengths: np.ndarray,
    ) -> None:
        self.doc_ids: list[str] = list(doc_ids)
        self.vocab: dict[str, int] = dict(vocab)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.data = np.asarray(data, dtype=np.float32)
        self.doc_lengths = np.asarray(doc_lengths, dtype=np.float32)
        if len(self.doc_ids) != self.doc_lengths.shape[0]:
            raise ValueError("doc_ids and doc_lengths disagree on the corpus size")
        if self.indptr.shape[0] != len(self.vocab) + 1:
            raise ValueError("indptr does not match the vocabulary size")

    # ------------------------------------------------------------------ build

    @classmethod
    def build(
        cls,
        documents: Sequence[Document],
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> InvertedIndex:
        """Build an index from documents.

        Raises
        ------
        ValueError
            If the corpus is empty or contains duplicate document ids.
        """
        if not documents:
            raise ValueError("cannot build an index from an empty corpus")
        doc_ids = [document.doc_id for document in documents]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("duplicate document ids in corpus")

        n_docs = len(doc_ids)
        vocab: dict[str, int] = {}
        term_chunks: list[np.ndarray] = []
        doc_chunks: list[np.ndarray] = []
        lengths = np.zeros(n_docs, dtype=np.float32)

        for doc_index, document in enumerate(documents):
            tokens = tokenizer(document.index_text)
            lengths[doc_index] = len(tokens)
            if not tokens:
                continue
            term_ids = np.fromiter(
                (vocab.setdefault(token, len(vocab)) for token in tokens),
                dtype=np.int64,
                count=len(tokens),
            )
            term_chunks.append(term_ids)
            doc_chunks.append(np.full(len(tokens), doc_index, dtype=np.int64))

        if term_chunks:
            term_ids = np.concatenate(term_chunks)
            doc_indices = np.concatenate(doc_chunks)
            keys = term_ids * n_docs + doc_indices
            unique_keys, counts = np.unique(keys, return_counts=True)
            row = (unique_keys // n_docs).astype(np.int32)
            col = (unique_keys % n_docs).astype(np.int32)
            data = counts.astype(np.float32)
        else:  # every document is empty
            row = np.zeros(0, dtype=np.int32)
            col = np.zeros(0, dtype=np.int32)
            data = np.zeros(0, dtype=np.float32)

        indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
        if row.size:
            np.cumsum(np.bincount(row, minlength=len(vocab)), out=indptr[1:])
        return cls(doc_ids, vocab, indptr, col, data, lengths)

    # ------------------------------------------------------------------ query

    @property
    def n_docs(self) -> int:
        """Number of documents in the index."""
        return len(self.doc_ids)

    @property
    def n_terms(self) -> int:
        """Number of distinct terms in the index."""
        return len(self.vocab)

    @property
    def avg_doc_length(self) -> float:
        """Average document length in tokens (``0.0`` for an all-empty corpus)."""
        if self.n_docs == 0:
            return 0.0
        return float(self.doc_lengths.mean())

    def term_id(self, term: str) -> int | None:
        """Return the term id of ``term``, or ``None`` if it is out of vocabulary."""
        return self.vocab.get(term)

    def postings(self, term_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(document indices, term frequencies)`` for one term."""
        start = int(self.indptr[term_id])
        end = int(self.indptr[term_id + 1])
        return self.indices[start:end], self.data[start:end]

    def document_frequency(self, term_id: int) -> int:
        """Number of documents containing the term."""
        return int(self.indptr[term_id + 1] - self.indptr[term_id])

    def document_frequencies(self) -> np.ndarray:
        """Document frequency of every term, indexed by term id."""
        return (self.indptr[1:] - self.indptr[:-1]).astype(np.int64)

    # ------------------------------------------------------------ persistence

    def save(self, prefix: str | Path) -> None:
        """Write ``<prefix>.npz`` (arrays) and ``<prefix>.json`` (vocabulary)."""
        base = Path(prefix)
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            base.with_suffix(".npz"),
            indptr=self.indptr,
            indices=self.indices,
            data=self.data,
            doc_lengths=self.doc_lengths,
        )
        payload = {"doc_ids": self.doc_ids, "vocab": self.vocab}
        base.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, prefix: str | Path) -> InvertedIndex:
        """Load an index previously written by :meth:`save`."""
        base = Path(prefix)
        payload = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(base.with_suffix(".npz")) as arrays:
            return cls(
                doc_ids=payload["doc_ids"],
                vocab={str(key): int(value) for key, value in payload["vocab"].items()},
                indptr=arrays["indptr"],
                indices=arrays["indices"],
                data=arrays["data"],
                doc_lengths=arrays["doc_lengths"],
            )
