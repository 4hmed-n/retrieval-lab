"""Balanced document tree with deterministic lexical ranking."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nlargest

from retrieval_lab.corpus import Document


@dataclass(frozen=True)
class TreeNode:
    documents: tuple[Document, ...]
    children: tuple[TreeNode, ...]
    terms: frozenset[str]


def build_tree(documents: list[Document], max_leaf_size: int = 50) -> TreeNode:
    """Build a tree whose term sets allow skipping irrelevant subtrees."""
    if max_leaf_size < 1:
        raise ValueError("max_leaf_size must be positive")
    if len(documents) <= max_leaf_size:
        terms = frozenset(term for doc in documents for term in doc.text.casefold().split())
        return TreeNode(tuple(documents), (), terms)
    mid = len(documents) // 2
    left = build_tree(documents[:mid], max_leaf_size)
    right = build_tree(documents[mid:], max_leaf_size)
    return TreeNode((), (left, right), left.terms | right.terms)


def search_tree(node: TreeNode, query: str, k: int = 10) -> list[Document]:
    """Rank matching documents by distinct query terms."""
    terms = set(query.casefold().split())
    if k <= 0 or terms.isdisjoint(node.terms):
        return []
    candidates = list(node.documents)
    for child in node.children:
        candidates.extend(search_tree(child, query, k))

    def score(doc: Document) -> int:
        return len(terms.intersection(doc.text.casefold().split()))

    return nlargest(k, (doc for doc in candidates if score(doc)), key=score)
