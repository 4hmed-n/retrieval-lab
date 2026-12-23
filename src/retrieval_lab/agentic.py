"""
Agentic RAG - multi-step retrieval with AI agent.

Instead of simple retrieve-then-generate, uses an agent that can:
- Decide if retrieval is needed
- Choose which retriever to use
- Reformulate queries based on initial results
- Combine results from multiple sources

This is a simplified version. Real agentic RAG uses LLM for decision making.

TODO: Integrate with actual LLM for query reformulation
TODO: Add tool selection logic
"""

from dataclasses import asdict, dataclass
from enum import Enum
from typing import TypedDict


class Hit(TypedDict):
    doc_id: str
    score: float


class RetrievalDecision(Enum):
    RETRIEVE = "retrieve"
    ANSWER_DIRECTLY = "answer_directly"
    REFORMULATE = "reformulate"
    COMBINE = "combine"


@dataclass
class AgentStep:
    decision: RetrievalDecision
    query: str
    results: list[Hit]
    reasoning: str


class AgenticRetriever:
    """
    Multi-step retrieval agent.

    Can perform multiple retrieval steps with different strategies
    and combine results intelligently.
    """

    def __init__(self, retrievers: dict[str, object], max_steps: int = 3) -> None:
        self.retrievers = retrievers
        self.max_steps = max_steps
        self.steps: list[AgentStep] = []

    def retrieve(self, query: str, k: int = 10) -> list[Hit]:
        """
        Perform agentic retrieval.

        Steps:
        1. Try simple retrieval
        2. If poor results, reformulate query
        3. Try different retriever
        4. Combine results
        """
        steps: list[AgentStep] = []
        self.steps = steps
        if k <= 0 or self.max_steps <= 0:
            return []

        # Step 1: Initial retrieval
        step1_results = self._simple_retrieve(query, k)
        steps.append(
            AgentStep(
                decision=RetrievalDecision.RETRIEVE,
                query=query,
                results=step1_results,
                reasoning="Initial retrieval attempt",
            )
        )

        # Check if results are good enough (simple heuristic)
        if len(step1_results) >= k or self.max_steps == 1:
            return step1_results

        # Step 2: Try reformulation
        reformulated = self._reformulate_query(query)
        step2_results = self._simple_retrieve(reformulated, k)
        steps.append(
            AgentStep(
                decision=RetrievalDecision.REFORMULATE,
                query=reformulated,
                results=step2_results,
                reasoning=f"Reformulated query: {reformulated}",
            )
        )

        # Combine results
        combined = self._combine_results(step1_results, step2_results)

        return combined[:k]

    def _simple_retrieve(self, query: str, k: int) -> list[Hit]:
        """Simple retrieval using first available retriever."""
        # Use first retriever for now
        retriever = next(iter(self.retrievers.values())) if self.retrievers else None

        if retriever and hasattr(retriever, "search"):
            results = retriever.search(query, k)
            return [{"doc_id": r.doc_id, "score": r.score} for r in results]

        return []

    def _reformulate_query(self, query: str) -> str:
        """
        Simple query reformulation.
        Real implementation would use LLM.
        """
        # Add synonyms or expand terms
        words = query.split()
        if len(words) < 3:
            # Short query, try to expand
            return query + " " + query  # duplicate for emphasis (hacky but works sometimes)
        return query

    def _combine_results(self, *result_lists: list[Hit]) -> list[Hit]:
        """Combine results from multiple steps, removing duplicates."""
        seen = set()
        combined = []

        for results in result_lists:
            for r in results:
                if r["doc_id"] not in seen:
                    seen.add(r["doc_id"])
                    combined.append(r)

        # Sort by score
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined

    def get_steps(self) -> list[dict[str, object]]:
        """Get the reasoning steps (for debugging/transparency)."""
        return [asdict(step) for step in self.steps]
