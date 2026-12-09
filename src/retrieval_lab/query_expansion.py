"""
Query expansion module for retrieval-lab.

Expands user queries with synonyms and related terms to improve recall.
Uses a simple wordnet-like approach for demo - production would use
proper NLP libraries or LLM-based expansion.

TODO: Integrate with actual synonym database
TODO: Add LLM-based query rewriting option
"""

from typing import List, Dict
import re


# Simple synonym map for demo purposes
# In production, use WordNet, ConceptNet, or LLM-based expansion
SYNONYM_MAP: Dict[str, List[str]] = {
    "car": ["automobile", "vehicle", "auto"],
    "fast": ["quick", "rapid", "speedy"],
    "big": ["large", "huge", "enormous"],
    "small": ["tiny", "little", "miniature"],
    "good": ["excellent", "great", "fine"],
    "bad": ["poor", "terrible", "awful"],
    "happy": ["joyful", "cheerful", "glad"],
    "sad": ["unhappy", "sorrowful", "depressed"],
    "important": ["significant", "crucial", "vital"],
    "problem": ["issue", "challenge", "difficulty"],
}


def expand_query(query: str, max_expansions: int = 3) -> List[str]:
    """
    Expand a query with synonyms.

    Args:
        query: Original query string
        max_expansions: Maximum number of expanded queries to return

    Returns:
        List of expanded queries (including original)
    """
    words = query.lower().split()
    expanded_queries = [query]  # Always include original

    # Find words with synonyms
    expandable_words = []
    for word in words:
        # Clean word
        clean_word = re.sub(r'[^a-z0-9]', '', word)
        if clean_word in SYNONYM_MAP:
            expandable_words.append((word, SYNONYM_MAP[clean_word]))

    # Generate expanded queries
    for word, synonyms in expandable_words[:max_expansions]:
        for synonym in synonyms[:2]:  # Limit synonyms per word
            new_query = query.replace(word, synonym)
            if new_query not in expanded_queries:
                expanded_queries.append(new_query)

    return expanded_queries[:max_expansions + 1]  # +1 for original


def expand_with_weights(query: str) -> Dict[str, float]:
    """
    Expand query with weights for each term.

    Returns dict of term -> weight where original terms have weight 1.0
    and expanded terms have lower weights.
    """
    weights: Dict[str, float] = {}

    # Original terms get full weight
    for word in query.lower().split():
        clean_word = re.sub(r'[^a-z0-9]', '', word)
        weights[clean_word] = 1.0

    # Expanded terms get reduced weight
    words = query.lower().split()
    for word in words:
        clean_word = re.sub(r'[^a-z0-9]', '', word)
        if clean_word in SYNONYM_MAP:
            for synonym in SYNONYM_MAP[clean_word]:
                if synonym not in weights:
                    weights[synonym] = 0.5  # Lower weight for synonyms

    return weights


if __name__ == "__main__":
    # Test the expansion
    test_query = "fast car"
    expanded = expand_query(test_query)
    print(f"Original: {test_query}")
    print(f"Expanded: {expanded}")
    print(f"Weights: {expand_with_weights(test_query)}")
