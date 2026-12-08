"""Deterministic text tokenisation shared by the lexical retrievers.

The tokenizer is deliberately boring: it lowercases, extracts maximal runs of
Unicode word characters (letters and digits, no underscore) and optionally drops
stop words.  No stemming is applied because the retrieval quality of the lexical
baselines should not depend on a hand-rolled stemmer.
"""

from __future__ import annotations

import re

__all__ = ["DEFAULT_STOPWORDS", "tokenize"]

# Maximal runs of word characters, excluding the underscore.
_TOKEN_RE = re.compile(r"[^\W_]+")

#: A small English stop-word list.  Not used by default: BM25 already discounts
#: frequent terms through IDF, and dropping them can hurt short queries.
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    [
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
        "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "can", "cannot", "could", "did", "do", "does", "doing", "down",
        "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my",
        "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
        "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
        "yourselves",
    ]
)  # fmt: skip


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: frozenset[str] | None = None,
    min_length: int = 1,
) -> list[str]:
    """Split ``text`` into tokens.

    Parameters
    ----------
    text:
        Input text.
    lowercase:
        Lowercase the text before tokenising (default ``True``).
    stopwords:
        Optional set of tokens to drop.  ``None`` (the default) keeps every
        token.
    min_length:
        Minimum token length in characters; shorter tokens are dropped.

    Returns
    -------
    list[str]
        Tokens in document order.  Duplicates are preserved: term frequency is
        needed by both BM25 and TF-IDF.
    """
    if lowercase:
        text = text.lower()
    tokens = _TOKEN_RE.findall(text)
    if stopwords is not None:
        tokens = [token for token in tokens if token not in stopwords]
    if min_length > 1:
        tokens = [token for token in tokens if len(token) >= min_length]
    return tokens
