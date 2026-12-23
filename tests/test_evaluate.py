"""Tests for the evaluation runner."""

from __future__ import annotations

from retrieval_lab.dataset import Query
from retrieval_lab.evaluate import evaluate_retriever
from retrieval_lab.retriever import ScoredDoc


class StubRetriever:
    """Returns a fixed ranking for every query."""

    name = "stub"

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        self.calls.append((query, k))
        return [ScoredDoc(doc_id, 1.0) for doc_id in self.ranking[:k]]


QUERIES = [
    Query("q1", "first", {"a": 1.0, "b": 1.0}),
    Query("q2", "second", {"x": 1.0}),
    Query("q3", "unanswerable", {}, answerable=False),
    Query("q4", "no judgements", {}),
]


def test_report_fields() -> None:
    retriever = StubRetriever(["a", "x", "y"])
    report = evaluate_retriever(retriever, QUERIES, k=3)
    assert report.name == "stub"
    assert report.k == 3
    # q3 is unanswerable and q4 has no judgements: both are skipped.
    assert report.n_queries == 2
    assert retriever.calls == [("first", 3), ("second", 3)]


def test_metric_values() -> None:
    report = evaluate_retriever(StubRetriever(["a", "x", "y"]), QUERIES, k=3)
    # q1: 1 of 2 relevant at rank 1 -> recall 0.5, rr 1.0, ndcg 1 / (1 + 1/log2(3))
    # q2: relevant doc at rank 2 -> recall 1.0, rr 0.5, ndcg 1 / log2(3)
    assert report.recall == 0.75
    assert report.mrr == 0.75
    assert report.ndcg == (1 / (1 + 1 / 1.584962500721156) + 1 / 1.584962500721156) / 2


def test_empty_dataset() -> None:
    report = evaluate_retriever(StubRetriever(["a"]), [], k=10)
    assert report.n_queries == 0
    assert report.recall == 0.0
    assert report.mrr == 0.0
    assert report.ndcg == 0.0
