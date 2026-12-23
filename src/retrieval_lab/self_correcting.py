"""
Self-Correction RAG - retrieves, evaluates, and re-retrieves if needed.

Inspired by recent research on self-correcting retrieval systems.
The idea: if initial results are poor, reformulate query and try again.

This is a simplified version - real implementations use LLMs for evaluation.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class RetrievalResult:
    doc_id: str
    score: float
    text: str


class SearchBackend(Protocol):
    def search(self, query: str, k: int) -> list[RetrievalResult]: ...


class SelfCorrectingRetriever:
    """
    Retriever that can self-correct poor results.

    Process:
    1. Initial retrieval
    2. Evaluate result quality
    3. If poor, reformulate query
    4. Re-retrieve with new query
    5. Combine results
    """

    def __init__(
        self, base_retriever: SearchBackend, max_retries: int = 2, quality_threshold: float = 0.3
    ) -> None:
        self.base_retriever = base_retriever
        self.max_retries = max_retries
        self.quality_threshold = quality_threshold

    def retrieve(self, query: str, k: int = 10) -> list[RetrievalResult]:
        """
        Retrieve with self-correction.
        """
        current_query = query
        all_results = []

        for attempt in range(self.max_retries + 1):
            # retrieve
            results = self.base_retriever.search(current_query, k)

            # evaluate quality
            quality = self._evaluate_quality(results)

            if quality >= self.quality_threshold or attempt == self.max_retries:
                # good enough or last attempt
                all_results.extend(results)
                break
            else:
                # poor quality, reformulate
                current_query = self._reformulate_query(current_query, results)
                all_results.extend(results)

        # deduplicate and sort
        seen = set()
        unique_results = []
        for r in all_results:
            if r.doc_id not in seen:
                seen.add(r.doc_id)
                unique_results.append(r)

        unique_results.sort(key=lambda x: x.score, reverse=True)
        return unique_results[:k]

    def _evaluate_quality(self, results: list[RetrievalResult]) -> float:
        """
        Simple quality evaluation.
        Real implementation would use LLM or more sophisticated metrics.
        """
        if not results:
            return 0.0

        # check if top result has high score
        top_score = results[0].score if results else 0.0

        # check score distribution
        avg_score = sum(r.score for r in results) / len(results) if results else 0.0

        # simple heuristic: if top score is good, quality is good
        return (top_score + avg_score) / 2

    def _reformulate_query(self, query: str, results: list[RetrievalResult]) -> str:
        """
        Reformulate query based on poor results.
        Simple approach: add terms from low-scoring results.
        """
        # extract some terms from results
        additional_terms = []
        for r in results[:3]:  # look at top 3 results
            words = r.text.split()[:5]  # take first 5 words
            additional_terms.extend(words)

        # combine with original query
        if additional_terms:
            return query + " " + " ".join(additional_terms[:3])
        return query + " " + query  # duplicate for emphasis (hacky)
