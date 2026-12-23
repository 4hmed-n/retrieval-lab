"""Tests for the TF-IDF cosine retriever.

Expected values are computed by hand from the *ltc* scheme of Manning,
Raghavan & Schütze, *An Introduction to Information Retrieval*, §6.4:

    w(t, d) = (1 + ln tf(t, d)) * ln(N / df(t))
    score   = <w_Q, w_D> / (||w_Q|| * ||w_D||)
"""

from __future__ import annotations

import math

import pytest

from retrieval_lab.corpus import Document
from retrieval_lab.sparse.inverted import InvertedIndex
from retrieval_lab.sparse.tfidf import TfidfRetriever

DOCS = [
    Document("d1", "fox fox dog"),
    Document("d2", "fox cat"),
    Document("d3", "dog"),
]
# N = 3, df(fox) = 2, df(dog) = 2, df(cat) = 1
IDF_FOX = math.log(3 / 2)  # 0.4054651081081644
IDF_CAT = math.log(3 / 1)  # 1.0986122886681098
# ||d1|| = sqrt(((1 + ln 2) * idf_fox)^2 + idf_dog^2)
NORM_D1 = math.hypot((1 + math.log(2)) * IDF_FOX, IDF_FOX)  # 0.797308487141289
NORM_D2 = math.hypot(IDF_FOX, IDF_CAT)  # 1.1710469310432214


@pytest.fixture
def retriever() -> TfidfRetriever:
    return TfidfRetriever(InvertedIndex.build(DOCS))


def test_idf_matches_the_closed_form(retriever: TfidfRetriever) -> None:
    fox = retriever.index.term_id("fox")
    cat = retriever.index.term_id("cat")
    assert fox is not None
    assert cat is not None
    assert retriever.idf(fox) == pytest.approx(IDF_FOX, rel=1e-6)
    assert retriever.idf(cat) == pytest.approx(IDF_CAT, rel=1e-6)


def test_document_norms(retriever: TfidfRetriever) -> None:
    assert retriever._doc_norms[0] == pytest.approx(NORM_D1, rel=1e-5)
    assert retriever._doc_norms[1] == pytest.approx(NORM_D2, rel=1e-5)
    assert retriever._doc_norms[2] == pytest.approx(IDF_FOX, rel=1e-5)


def test_single_term_query_scores(retriever: TfidfRetriever) -> None:
    scores = retriever.score("fox")
    assert scores[0] == pytest.approx(0.8610369959439764, rel=1e-4)
    assert scores[1] == pytest.approx(0.34624155305796134, rel=1e-4)
    assert scores[2] == pytest.approx(0.0, abs=1e-9)


def test_two_term_query_scores(retriever: TfidfRetriever) -> None:
    scores = retriever.score("fox dog")
    assert scores[0] == pytest.approx(0.9684388219443362, rel=1e-4)
    assert scores[1] == pytest.approx(0.24482975009584626, rel=1e-4)
    # d3 has one of the two equally weighted query terms: cos = 1 / sqrt(2).
    assert scores[2] == pytest.approx(math.sqrt(0.5), rel=1e-4)


def test_scores_are_bounded_by_one(retriever: TfidfRetriever) -> None:
    scores = retriever.score("fox fox dog")
    assert scores.max() <= 1.0 + 1e-6
    assert scores.min() >= 0.0


def test_repeated_query_term_changes_the_direction(retriever: TfidfRetriever) -> None:
    # Cosine is scale invariant: repeating the *only* query term rescales the
    # query vector without changing its direction, so the scores are unchanged.
    assert retriever.score("fox fox") == pytest.approx(retriever.score("fox"), rel=1e-6)
    # With two query terms, repeating one of them does move the direction
    # towards it, so the dog-only document scores higher.
    base = retriever.score("fox dog")
    repeated = retriever.score("fox dog dog")
    assert repeated[2] > base[2]
    assert repeated[2] == pytest.approx(0.8610369959439764, rel=1e-4)


def test_ranking(retriever: TfidfRetriever) -> None:
    assert [hit.doc_id for hit in retriever.search("fox dog", k=3)] == ["d1", "d3", "d2"]


def test_out_of_vocabulary_query_is_ignored(retriever: TfidfRetriever) -> None:
    assert retriever.score("fox unicorn")[0] == pytest.approx(retriever.score("fox")[0], rel=1e-6)


def test_empty_query_scores_zero(retriever: TfidfRetriever) -> None:
    assert retriever.score("").max() == 0.0


def test_term_in_every_document_has_zero_weight() -> None:
    index = InvertedIndex.build([Document("a", "x y"), Document("b", "x z")])
    retriever = TfidfRetriever(index)
    x = index.term_id("x")
    assert x is not None
    assert retriever.idf(x) == pytest.approx(0.0, abs=1e-9)
    assert retriever.score("x").max() == 0.0


def test_documents_without_tokens_do_not_divide_by_zero() -> None:
    index = InvertedIndex.build([Document("empty", ""), Document("full", "fox")])
    retriever = TfidfRetriever(index)
    scores = retriever.score("fox")
    assert scores[0] == 0.0
    assert scores[1] == pytest.approx(1.0, rel=1e-6)
