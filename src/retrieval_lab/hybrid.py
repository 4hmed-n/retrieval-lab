"""
Hybrid retrieval using Reciprocal Rank Fusion (RRF).

Combines results from multiple retrievers (e.g. BM25 + dense) using RRF,
which is robust to different score scales and distributions.

Reference: Cormack, G. V., Clarke, C. L., & Büttcher, S. (2009).
"Reciprocal rank fusion outperforms condorcet and individual rank learning methods."
SIGIR 2009.
"""

from __future__ import annotations

from collections.abc import Sequence

from retrieval_lab.retriever import Retriever, ScoredDoc


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    top_k: int = 10,
) -> list[str]:
    """
    Fuse multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: Each element is a list of doc IDs in ranked order.
        k: RRF constant (default 60, from Cormack et al.).
        top_k: Number of results to return.

    Returns:
        List of doc IDs sorted by RRF score (highest first).
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.keys(), key=lambda doc: scores[doc], reverse=True)[:top_k]


class HybridRetriever:
    """
    Hybrid retriever that combines multiple retrievers using RRF.

    Example:
        hybrid = HybridRetriever([bm25_retriever, dense_retriever], top_k=10)
        results = hybrid.search(query, k=10)
    """

    def __init__(self, retrievers: list[Retriever], top_k: int = 10, rrf_k: int = 60) -> None:
        self.retrievers = retrievers
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.name = "hybrid"

    def search(self, query: str, k: int) -> list[ScoredDoc]:
        # Get results from each retriever
        ranked_lists: list[list[str]] = []
        result_maps: list[dict[str, ScoredDoc]] = []

        for retriever in self.retrievers:
            results = retriever.search(query, k=k * 3)  # Get more candidates
            ranked_lists.append([r.doc_id for r in results])
            result_maps.append({r.doc_id: r for r in results})

        # Fuse using RRF
        fused_ids = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, top_k=k)

        # Build final results (use the first retriever's scores)
        final_results: list[ScoredDoc] = []
        for doc_id in fused_ids:
            if doc_id in result_maps[0]:
                final_results.append(result_maps[0][doc_id])

        return final_results
