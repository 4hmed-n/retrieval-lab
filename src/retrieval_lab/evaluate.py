"""Run a retriever over an evaluation dataset and report ranking metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from retrieval_lab.dataset import Query
from retrieval_lab.metrics import QueryMetrics, aggregate, evaluate_query
from retrieval_lab.retriever import Retriever

__all__ = ["EvaluationReport", "evaluate_retriever"]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Mean ranking metrics of one retriever on one dataset."""

    name: str
    k: int
    n_queries: int
    recall: float
    mrr: float
    ndcg: float


def evaluate_retriever(
    retriever: Retriever,
    queries: Sequence[Query],
    k: int = 10,
) -> EvaluationReport:
    """Evaluate ``retriever`` on every answerable query that has a relevant doc.

    Unanswerable queries are skipped because Recall@k and nDCG@k are undefined
    when a query has no relevant document; they are evaluated separately by
    :mod:`retrieval_lab.answerability`.
    """
    per_query: list[QueryMetrics] = []
    for query in queries:
        if not query.answerable or not query.relevance:
            continue
        ranked = [hit.doc_id for hit in retriever.search(query.text, k)]
        per_query.append(evaluate_query(ranked, query.relevance, k))
    means = aggregate(per_query)
    return EvaluationReport(
        name=retriever.name,
        k=k,
        n_queries=len(per_query),
        recall=means["recall"],
        mrr=means["reciprocal_rank"],
        ndcg=means["ndcg"],
    )
