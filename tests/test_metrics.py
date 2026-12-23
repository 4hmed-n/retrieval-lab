"""Tests for the ranking metrics.

Expected values come from the worked examples on Wikipedia (*Discounted
cumulative gain*, *Mean reciprocal rank*) or from arithmetic done by hand.
"""

from __future__ import annotations

import math

import pytest

from retrieval_lab.metrics import (
    QueryMetrics,
    aggregate,
    dcg_at_k,
    evaluate_query,
    idcg_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

# Wikipedia "Discounted cumulative gain" worked example: the ranking
# D1..D6 has gains 3, 2, 3, 0, 1, 2 and two further judged documents
# (D7 = 3, D8 = 2) are known to be relevant.
WIKI_RELEVANCE = {
    "d1": 3.0,
    "d2": 2.0,
    "d3": 3.0,
    "d4": 0.0,
    "d5": 1.0,
    "d6": 2.0,
    "d7": 3.0,
    "d8": 2.0,
}
WIKI_RANKED = ["d1", "d2", "d3", "d4", "d5", "d6"]


def test_dcg_matches_the_wikipedia_example() -> None:
    gains = [3.0, 2.0, 3.0, 0.0, 1.0, 2.0]
    assert dcg_at_k(gains, 6) == pytest.approx(6.861, abs=1e-3)
    # Position 1 is not discounted: 3 / log2(2) = 3.
    assert dcg_at_k(gains, 1) == pytest.approx(3.0)
    assert dcg_at_k(gains, 0) == 0.0
    assert dcg_at_k([], 10) == 0.0


def test_idcg_matches_the_wikipedia_example() -> None:
    assert idcg_at_k(WIKI_RELEVANCE, 6) == pytest.approx(8.740, abs=1e-3)


def test_ndcg_matches_the_wikipedia_example() -> None:
    assert ndcg_at_k(WIKI_RANKED, WIKI_RELEVANCE, 6) == pytest.approx(0.785, abs=1e-3)


def test_ndcg_of_a_perfect_ranking_is_one() -> None:
    relevance = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert ndcg_at_k(["a", "b", "c"], relevance, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b", "c"], relevance, 10) == pytest.approx(1.0)


def test_ndcg_penalises_lower_ranks() -> None:
    relevance = {"a": 1.0}
    assert ndcg_at_k(["a", "x"], relevance, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], relevance, 2) == pytest.approx(1.0 / math.log2(3))


def test_ndcg_uses_the_graded_relevance_linearly() -> None:
    relevance = {"a": 2.0, "b": 1.0}
    # DCG = 1/1 + 2/log2(3); IDCG = 2/1 + 1/log2(3).
    expected = (1.0 + 2.0 / math.log2(3)) / (2.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["b", "a"], relevance, 2) == pytest.approx(expected)


def test_ndcg_without_relevant_documents_is_zero() -> None:
    assert ndcg_at_k(["a"], {}, 10) == 0.0
    assert ndcg_at_k(["a"], {"a": 0.0}, 10) == 0.0


def test_ndcg_truncates_the_ideal_ranking_at_k() -> None:
    relevance = {"a": 1.0, "b": 1.0, "c": 1.0}
    # Only the first result is judged, so IDCG@1 = 1 and nDCG@1 = 1.
    assert ndcg_at_k(["a", "b", "c"], relevance, 1) == pytest.approx(1.0)


def test_recall_at_k() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"a", "c", "z"}
    assert recall_at_k(ranked, relevant, 1) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 0) == 0.0
    assert recall_at_k([], relevant, 10) == 0.0
    assert recall_at_k(ranked, set(), 10) == 0.0


def test_recall_ignores_duplicate_documents() -> None:
    assert recall_at_k(["a", "a", "a"], {"a", "b"}, 3) == pytest.approx(0.5)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], {"a", "c"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_reciprocal_rank_respects_the_cutoff() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert reciprocal_rank(["a", "b", "c"], {"c"}, k=3) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], {"a"}, k=0) == 0.0


def test_mrr_matches_the_wikipedia_example() -> None:
    # cat -> rank 3, torus -> rank 2, virus -> rank 1.
    per_query = [
        QueryMetrics(0.0, reciprocal_rank(["catten", "cati", "cats"], {"cats"}), 0.0),
        QueryMetrics(0.0, reciprocal_rank(["torii", "tori", "toruses"], {"tori"}), 0.0),
        QueryMetrics(0.0, reciprocal_rank(["viruses", "virii", "viri"], {"viruses"}), 0.0),
    ]
    means = aggregate(per_query)
    assert means["reciprocal_rank"] == pytest.approx(11 / 18)
    assert means["reciprocal_rank"] == pytest.approx(0.611, abs=1e-3)


def test_aggregate_of_nothing_is_zero() -> None:
    assert aggregate([]) == {"recall": 0.0, "reciprocal_rank": 0.0, "ndcg": 0.0}


def test_evaluate_query_combines_the_three_metrics() -> None:
    relevance = {"a": 1.0, "b": 1.0}
    metrics = evaluate_query(["x", "a", "b"], relevance, 3)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.reciprocal_rank == pytest.approx(0.5)
    assert metrics.ndcg == pytest.approx((1 / math.log2(3) + 1 / 2) / (1 + 1 / math.log2(3)))
    assert metrics.as_dict() == {
        "recall": metrics.recall,
        "reciprocal_rank": metrics.reciprocal_rank,
        "ndcg": metrics.ndcg,
    }


def test_evaluate_query_treats_zero_grade_as_irrelevant() -> None:
    metrics = evaluate_query(["a", "b"], {"a": 0.0, "b": 1.0}, 2)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.reciprocal_rank == pytest.approx(0.5)
