"""
Answerability evaluation.

Evaluates whether a retrieval system can identify questions that the corpus
cannot answer (unanswerable queries). Reports refusal precision and recall.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from retrieval_lab.dataset import Query
from retrieval_lab.retriever import Retriever, ScoredDoc


@dataclass
class AnswerabilityResult:
    """Result of answerability evaluation on a single query."""

    query_id: str
    answerable: bool
    retrieved: List[ScoredDoc]
    threshold: float
    max_score: float
    refused: bool


def evaluate_answerability(
    retriever: Retriever,
    queries: List[Query],
    threshold: float,
    top_k: int = 10,
) -> List[AnswerabilityResult]:
    """
    Evaluate answerability: does the retriever decline unanswerable queries?

    A query is "refused" when the best retrieval score is below the threshold.

    Args:
        retriever: The retrieval system to evaluate.
        queries: List of queries (both answerable and unanswerable).
        threshold: Score threshold below which a query is considered unanswerable.
        top_k: Number of results to retrieve per query.

    Returns:
        List of AnswerabilityResult, one per query.
    """
    results: List[AnswerabilityResult] = []

    for query in queries:
        retrieved = retriever.search(query.text, k=top_k)
        max_score = max((r.score for r in retrieved), default=0.0)
        refused = max_score < threshold

        results.append(
            AnswerabilityResult(
                query_id=query.query_id,
                answerable=query.answerable,
                retrieved=retrieved,
                threshold=threshold,
                max_score=max_score,
                refused=refused,
            )
        )

    return results


def compute_answerability_metrics(results: List[AnswerabilityResult]) -> dict[str, float]:
    """
    Compute refusal precision and recall.

    - Refusal precision: Of the queries the system refused, how many were truly unanswerable?
    - Refusal recall: Of the truly unanswerable queries, how many did the system refuse?
    """
    refused = [r for r in results if r.refused]
    unanswerable = [r for r in results if not r.answerable]
    truly_unanswerable_refused = [r for r in refused if not r.answerable]

    refusal_precision = len(truly_unanswerable_refused) / len(refused) if refused else 0.0
    refusal_recall = len(truly_unanswerable_refused) / len(unanswerable) if unanswerable else 0.0

    return {
        "refusal_precision": refusal_precision,
        "refusal_recall": refusal_recall,
        "total_queries": len(results),
        "refused_count": len(refused),
        "unanswerable_count": len(unanswerable),
    }
