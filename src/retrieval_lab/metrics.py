"""Ranking metrics: Recall@k, MRR, nDCG@k.

Every formula below was checked against its primary source before being used;
where the literature offers more than one convention the choice is stated.

Recall@k
    ``|{relevant} ∩ {top-k retrieved}| / |{relevant}|`` with binary relevance,
    i.e. the recall of Wikipedia's *Evaluation measures (information
    retrieval)* restricted to the first ``k`` results.  A query with no
    relevant document has an undefined recall; :func:`evaluate_query` returns
    ``0.0`` for it and the caller is expected to skip such queries (see
    :func:`retrieval_lab.evaluate.evaluate_retriever`).

MRR
    ``MRR = 1/|Q| * sum_i 1 / rank_i`` where ``rank_i`` is the 1-based rank of
    the *first* relevant document for query ``i``, and the reciprocal rank is 0
    when no relevant document is returned (Wikipedia, *Mean reciprocal rank*;
    Voorhees, TREC-8 QA track, 1999).  ``k`` optionally truncates the list, in
    which case a first relevant document beyond rank ``k`` counts as 0.

nDCG@k
    ``nDCG@k = DCG@k / IDCG@k`` with the logarithmic discount of Järvelin &
    Kekäläinen (2002) as given on Wikipedia's *Discounted cumulative gain*::

        DCG@k  = sum_{i=1..k} rel_i / log2(i + 1)
        IDCG@k = DCG@k of all known relevant documents sorted by grade,
                 truncated to k

    The graded relevance is used *linearly*.  The alternative
    ``(2**rel - 1) / log2(i + 1)`` form is equally common (it is the default in
    ``sklearn.metrics.ndcg_score``); the two agree exactly for binary
    relevance, which is what BEIR's scifact qrels provide.  ``rel_i`` is 0 for
    every document that is not in the relevance judgements.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "QueryMetrics",
    "aggregate",
    "dcg_at_k",
    "evaluate_query",
    "idcg_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
]

Relevance = Mapping[str, float]


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    """Metric values for a single query."""

    recall: float
    reciprocal_rank: float
    ndcg: float

    def as_dict(self) -> dict[str, float]:
        """Return the metrics as a plain dictionary."""
        return {
            "recall": self.recall,
            "reciprocal_rank": self.reciprocal_rank,
            "ndcg": self.ndcg,
        }


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the top ``k`` results.

    The numerator is a set intersection, so a document repeated in ``ranked``
    is only counted once.
    """
    if k <= 0 or not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits = len({doc_id for doc_id in ranked[:k] if doc_id in relevant_set})
    return hits / len(relevant_set)


def reciprocal_rank(
    ranked: Sequence[str],
    relevant: Collection[str],
    k: int | None = None,
) -> float:
    """``1 / rank`` of the first relevant document, or ``0.0`` if there is none."""
    relevant_set = set(relevant)
    cutoff = len(ranked) if k is None else max(k, 0)
    for position, doc_id in enumerate(ranked[:cutoff], start=1):
        if doc_id in relevant_set:
            return 1.0 / position
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    """``sum_{i=1..k} gains[i-1] / log2(i + 1)``."""
    if k <= 0:
        return 0.0
    total = 0.0
    for position, gain in enumerate(gains[:k], start=1):
        if gain:
            total += gain / math.log2(position + 1)
    return total


def idcg_at_k(relevance: Relevance, k: int) -> float:
    """DCG of the best possible ranking of the known relevant documents."""
    if k <= 0:
        return 0.0
    ideal = sorted((grade for grade in relevance.values() if grade > 0.0), reverse=True)
    return dcg_at_k(ideal, k)


def ndcg_at_k(ranked: Sequence[str], relevance: Relevance, k: int) -> float:
    """Normalised DCG of the top ``k`` results against the ideal ranking."""
    ideal = idcg_at_k(relevance, k)
    if ideal == 0.0:
        return 0.0
    # A repeated result consumes a rank but cannot earn the same gain twice.
    seen: set[str] = set()
    gains = []
    for doc_id in ranked[:k]:
        gains.append(0.0 if doc_id in seen else max(0.0, float(relevance.get(doc_id, 0.0))))
        seen.add(doc_id)
    return dcg_at_k(gains, k) / ideal


def evaluate_query(ranked: Sequence[str], relevance: Relevance, k: int) -> QueryMetrics:
    """Compute Recall@k, reciprocal rank@k and nDCG@k for one query."""
    relevant = {doc_id for doc_id, grade in relevance.items() if grade > 0.0}
    return QueryMetrics(
        recall=recall_at_k(ranked, relevant, k),
        reciprocal_rank=reciprocal_rank(ranked, relevant, k),
        ndcg=ndcg_at_k(ranked, relevance, k),
    )


def aggregate(per_query: Sequence[QueryMetrics]) -> dict[str, float]:
    """Mean of every metric over ``per_query`` (``0.0`` for an empty input)."""
    if not per_query:
        return {"recall": 0.0, "reciprocal_rank": 0.0, "ndcg": 0.0}
    count = len(per_query)
    return {
        "recall": sum(item.recall for item in per_query) / count,
        "reciprocal_rank": sum(item.reciprocal_rank for item in per_query) / count,
        "ndcg": sum(item.ndcg for item in per_query) / count,
    }
