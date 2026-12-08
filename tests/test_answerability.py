"""Tests for answerability evaluation."""

import pytest

from retrieval_lab.answerability import (
    AnswerabilityResult,
    compute_answerability_metrics,
    evaluate_answerability,
)
from retrieval_lab.dataset import Query
from retrieval_lab.retriever import ScoredDoc


class MockRetriever:
    """Mock retriever with controllable scores."""

    def __init__(self, score_map):
        self.score_map = score_map
        self.name = "mock"

    def search(self, query, k):
        score = self.score_map.get(query, 0.0)
        if score > 0:
            return [ScoredDoc(doc_id="doc1", score=score)]
        return []


def test_evaluate_answerability_answerable():
    queries = [Query(query_id="q1", text="answerable question", relevance={"doc1": 1}, answerable=True)]
    retriever = MockRetriever({"answerable question": 0.8})

    results = evaluate_answerability(retriever, queries, threshold=0.5)

    assert len(results) == 1
    assert results[0].answerable is True
    assert results[0].refused is False  # Score 0.8 > threshold 0.5


def test_evaluate_answerability_unanswerable():
    queries = [Query(query_id="q2", text="unanswerable question", relevance={}, answerable=False)]
    retriever = MockRetriever({"unanswerable question": 0.2})

    results = evaluate_answerability(retriever, queries, threshold=0.5)

    assert len(results) == 1
    assert results[0].answerable is False
    assert results[0].refused is True  # Score 0.2 < threshold 0.5


def test_compute_answerability_metrics_perfect():
    results = [
        AnswerabilityResult("q1", True, [], 0.5, 0.8, False),  # Answerable, not refused (correct)
        AnswerabilityResult("q2", False, [], 0.5, 0.3, True),  # Unanswerable, refused (correct)
    ]

    metrics = compute_answerability_metrics(results)

    assert metrics["refusal_precision"] == 1.0  # 1 refused, 1 truly unanswerable
    assert metrics["refusal_recall"] == 1.0  # 1 unanswerable, 1 refused


def test_compute_answerability_metrics_no_refusals():
    results = [
        AnswerabilityResult("q1", True, [], 0.5, 0.8, False),
        AnswerabilityResult("q2", False, [], 0.5, 0.6, False),  # Unanswerable but not refused
    ]

    metrics = compute_answerability_metrics(results)

    assert metrics["refusal_precision"] == 0.0  # No refusals
    assert metrics["refusal_recall"] == 0.0  # 1 unanswerable, 0 refused
