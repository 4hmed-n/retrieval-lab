"""Tests for the inverted index."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from retrieval_lab.corpus import Document
from retrieval_lab.sparse.inverted import InvertedIndex

DOCS = [
    Document("d1", "the quick brown fox"),
    Document("d2", "quick quick fox"),
    Document("d3", "brown dog"),
]


def test_build_indexes_terms_and_lengths() -> None:
    index = InvertedIndex.build(DOCS)
    assert index.n_docs == 3
    assert index.n_terms == len({"the", "quick", "brown", "fox", "dog"})
    assert index.doc_lengths.tolist() == [4.0, 3.0, 2.0]
    assert index.avg_doc_length == pytest.approx(3.0)


def test_postings_are_sorted_and_carry_term_frequencies() -> None:
    index = InvertedIndex.build(DOCS)
    term_id = index.term_id("quick")
    assert term_id is not None
    docs, tf = index.postings(term_id)
    assert docs.tolist() == [0, 1]
    assert tf.tolist() == [1.0, 2.0]


def test_document_frequencies() -> None:
    index = InvertedIndex.build(DOCS)
    quick = index.term_id("quick")
    dog = index.term_id("dog")
    assert quick is not None
    assert dog is not None
    assert index.document_frequency(quick) == 2
    assert index.document_frequency(dog) == 1
    assert index.document_frequencies().sum() == index.indices.shape[0]


def test_term_id_of_unknown_term_is_none() -> None:
    assert InvertedIndex.build(DOCS).term_id("absent") is None


def test_build_rejects_empty_corpus() -> None:
    with pytest.raises(ValueError, match="empty corpus"):
        InvertedIndex.build([])


def test_build_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate document ids"):
        InvertedIndex.build([Document("a", "x"), Document("a", "y")])


def test_build_handles_documents_without_tokens() -> None:
    index = InvertedIndex.build([Document("empty", "!!!"), Document("full", "text")])
    assert index.n_docs == 2
    assert index.doc_lengths.tolist() == [0.0, 1.0]
    assert index.n_terms == 1


def test_build_handles_corpus_without_any_token() -> None:
    index = InvertedIndex.build([Document("a", ""), Document("b", "!!!")])
    assert index.n_terms == 0
    assert index.avg_doc_length == 0.0
    assert index.indices.shape == (0,)


def test_custom_tokenizer_is_used() -> None:
    index = InvertedIndex.build(DOCS, tokenizer=lambda text: text.split("!"))
    assert index.n_terms > 0
    assert index.doc_lengths.tolist() == [1.0, 1.0, 1.0]


def test_constructor_validates_shapes() -> None:
    with pytest.raises(ValueError, match="doc_ids and doc_lengths"):
        InvertedIndex(["a"], {}, np.zeros(1, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(2))
    with pytest.raises(ValueError, match="indptr does not match"):
        InvertedIndex(["a"], {}, np.zeros(3, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(1))


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    index = InvertedIndex.build(DOCS)
    prefix = tmp_path / "nested" / "index"
    index.save(prefix)
    assert (prefix.with_suffix(".npz")).exists()
    restored = InvertedIndex.load(prefix)
    assert restored.doc_ids == index.doc_ids
    assert restored.vocab == index.vocab
    assert np.array_equal(restored.indices, index.indices)
    assert np.array_equal(restored.data, index.data)
    assert np.array_equal(restored.doc_lengths, index.doc_lengths)
