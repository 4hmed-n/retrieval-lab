"""Tests for BM25.

The expected scores below are computed by hand from the formula in
``retrieval_lab.sparse.bm25`` (Robertson & Zaragoza 2009; Wikipedia "Okapi
BM25"):

    score(D, Q) = sum_i IDF(q_i) * f(q_i, D) * (k1 + 1)
                               / ( f(q_i, D) + k1 * (1 - b + b * |D| / avgdl) )
    IDF(q)      = ln( 1 + (N - n(q) + 0.5) / (n(q) + 0.5) )

with k1 = 1.5 and b = 0.75.
"""

from __future__ import annotations

import math

import pytest

from retrieval_lab.corpus import Document
from retrieval_lab.sparse.bm25 import BM25Retriever
from retrieval_lab.sparse.inverted import InvertedIndex

DOCS = [
    Document("d1", "the quick brown fox"),  # |D| = 4
    Document("d2", "quick quick fox"),  # |D| = 3
    Document("d3", "brown dog"),  # |D| = 2
]
# N = 3, avgdl = (4 + 3 + 2) / 3 = 3.0

IDF_QUICK_FOX = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))  # ln(1.6)
NORM_D1 = 1.5 * (1 - 0.75 + 0.75 * (4 / 3))  # 1.875
NORM_D2 = 1.5 * (1 - 0.75 + 0.75 * (3 / 3))  # 1.5
SCORE_D1 = IDF_QUICK_FOX * (2.5 / (1 + NORM_D1) + 2.5 / (1 + NORM_D1))
SCORE_D2 = IDF_QUICK_FOX * (5.0 / (2 + NORM_D2) + 2.5 / (1 + NORM_D2))


@pytest.fixture
def retriever() -> BM25Retriever:
    return BM25Retriever(InvertedIndex.build(DOCS))


def test_idf_matches_the_closed_form(retriever: BM25Retriever) -> None:
    term_id = retriever.index.term_id("quick")
    assert term_id is not None
    assert retriever.idf(term_id) == pytest.approx(IDF_QUICK_FOX, rel=1e-6)
    # A term in every document still gets a positive (non-negative) IDF.
    everywhere = InvertedIndex.build([Document("a", "x y"), Document("b", "x z")])
    bm25 = BM25Retriever(everywhere)
    term = everywhere.term_id("x")
    assert term is not None
    assert bm25.idf(term) > 0.0


def test_scores_match_hand_computed_values(retriever: BM25Retriever) -> None:
    scores = retriever.score("quick fox")
    assert scores[0] == pytest.approx(SCORE_D1, rel=1e-5)
    assert scores[1] == pytest.approx(SCORE_D2, rel=1e-5)
    assert scores[2] == pytest.approx(0.0, abs=1e-9)


def test_ranking_is_d2_then_d1_then_d3(retriever: BM25Retriever) -> None:
    hits = retriever.search("quick fox", k=3)
    assert [hit.doc_id for hit in hits] == ["d2", "d1", "d3"]
    assert hits[0].score == pytest.approx(SCORE_D2, rel=1e-5)


def test_repeated_query_terms_are_deduplicated(retriever: BM25Retriever) -> None:
    assert retriever.score("quick quick quick fox")[1] == pytest.approx(SCORE_D2, rel=1e-5)


def test_k_larger_than_corpus_returns_every_document(retriever: BM25Retriever) -> None:
    assert len(retriever.search("quick", k=99)) == 3


def test_non_positive_k_returns_nothing(retriever: BM25Retriever) -> None:
    assert retriever.search("quick", k=0) == []
    assert retriever.search("quick", k=-1) == []


def test_unknown_query_terms_do_not_raise(retriever: BM25Retriever) -> None:
    scores = retriever.score("quick unicorn")
    assert scores[1] == pytest.approx(IDF_QUICK_FOX * 5.0 / (2 + NORM_D2), rel=1e-5)


def test_empty_corpus_of_documents_without_tokens() -> None:
    retriever = BM25Retriever(InvertedIndex.build([Document("a", ""), Document("b", "!!!")]))
    assert retriever.search("anything", k=2)[0].score == 0.0


def test_parameters_are_validated() -> None:
    index = InvertedIndex.build(DOCS)
    with pytest.raises(ValueError, match="k1 must be non-negative"):
        BM25Retriever(index, k1=-1.0)
    with pytest.raises(ValueError, match=r"b must lie in \[0, 1\]"):
        BM25Retriever(index, b=1.5)


def test_b_zero_ignores_document_length() -> None:
    index = InvertedIndex.build(DOCS)
    bm25 = BM25Retriever(index, b=0.0)
    # With b = 0 the length normalisation term collapses to k1 for every doc,
    # so the score depends on term frequency only: 2.5 / 2.5 for d1 (tf = 1)
    # and 5.0 / 3.5 for d2 (tf = 2).
    scores = bm25.score("quick")
    assert scores[0] == pytest.approx(IDF_QUICK_FOX, rel=1e-5)
    assert scores[1] == pytest.approx(IDF_QUICK_FOX * 5.0 / 3.5, rel=1e-5)
