"""Smoke tests for the base scaffold: package, tokenizer, corpus and BM25."""

from __future__ import annotations

import math

from typer.testing import CliRunner

import retrieval_lab
from retrieval_lab.cli import app
from retrieval_lab.corpus import Document
from retrieval_lab.sparse import BM25Retriever, InvertedIndex
from retrieval_lab.tokenizer import DEFAULT_STOPWORDS, tokenize

DOCUMENTS = [
    Document("d1", "the quick brown fox jumps over the lazy dog"),
    Document("d2", "quick foxes leap over lazy dogs in summer"),
    Document("d3", "machine learning and information retrieval"),
]


def test_version_is_a_string() -> None:
    assert isinstance(retrieval_lab.__version__, str)
    assert retrieval_lab.__version__.count(".") == 2


def test_cli_version_command() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert retrieval_lab.__version__ in result.stdout


def test_tokenize_basic() -> None:
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]
    assert tokenize("Hello", lowercase=False) == ["Hello"]
    assert tokenize("the fox", stopwords=DEFAULT_STOPWORDS) == ["fox"]
    assert tokenize("a an the", stopwords=DEFAULT_STOPWORDS) == []
    assert tokenize("a bc def", min_length=2) == ["bc", "def"]


def test_inverted_index_shape() -> None:
    index = InvertedIndex.build(DOCUMENTS)
    assert index.n_docs == 3
    assert index.n_terms > 0
    assert index.term_id("quick") is not None
    assert index.term_id("nonexistent") is None
    docs, tf = index.postings(index.term_id("quick") or 0)
    assert docs.tolist() == [0, 1]
    assert tf.tolist() == [1.0, 1.0]
    assert math.isclose(index.avg_doc_length, (9 + 8 + 5) / 3, rel_tol=1e-6)


def test_bm25_ranks_matching_document_first() -> None:
    retriever = BM25Retriever(InvertedIndex.build(DOCUMENTS))
    assert retriever.name == "bm25"
    hits = retriever.search("information retrieval", k=3)
    assert next(hit.doc_id for hit in hits) == "d3"
    assert hits[0].score > hits[1].score
    assert retriever.search("information retrieval", k=0) == []


def test_bm25_out_of_vocabulary_query_scores_zero() -> None:
    retriever = BM25Retriever(InvertedIndex.build(DOCUMENTS))
    assert retriever.score("zzzz qqqq").max() == 0.0
