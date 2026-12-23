"""
Conversational search for retrieval-lab.

Allows multi-turn queries where context from previous questions
is used to improve results.

This is a simple implementation - production would use actual
dialogue state tracking and query rewriting.

TODO: Add proper context window management
TODO: Implement query rewriting based on conversation history
"""

from dataclasses import dataclass

from retrieval_lab.self_correcting import RetrievalResult, SearchBackend


@dataclass
class ConversationTurn:
    query: str
    results: list[str]
    timestamp: float


class ConversationalSearch:
    """
    Multi-turn search that maintains context.

    Example:
        search = ConversationalSearch(retriever)
        results1 = search.search("machine learning")
        results2 = search.search("what about deep learning?")  # understands context
    """

    def __init__(self, retriever: SearchBackend, max_history: int = 5) -> None:
        self.retriever = retriever
        self.max_history = max_history
        self.history: list[ConversationTurn] = []

    def search(self, query: str, k: int = 10) -> list[RetrievalResult]:
        """
        Search with conversation context.

        For now, just appends previous query keywords to current query.
        Real implementation would do proper query rewriting.
        """
        # Build enhanced query with context
        enhanced_query = query

        if self.history:
            # Get keywords from last query
            last_query = self.history[-1].query
            last_words = set(last_query.lower().split())

            # Add relevant keywords from previous query
            current_words = set(query.lower().split())
            context_words = last_words - current_words

            # Only add if current query is short (likely a follow-up)
            if len(current_words) < 5 and context_words:
                enhanced_query = query + " " + " ".join(list(context_words)[:3])

        # Perform search
        results = self.retriever.search(enhanced_query, k)

        # Add to history
        import time

        self.history.append(
            ConversationTurn(
                query=query, results=[r.doc_id for r in results], timestamp=time.time()
            )
        )

        # Trim history
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :] if self.max_history > 0 else []

        return results

    def get_history(self) -> list[dict[str, object]]:
        """Get conversation history."""
        return [
            {
                "query": turn.query,
                "num_results": len(turn.results),
                "timestamp": turn.timestamp,
            }
            for turn in self.history
        ]

    def clear_history(self) -> None:
        """Reset conversation."""
        self.history = []
