"""Tests for hybrid RRF retriever."""

import pytest

from retrieval_lab.hybrid import HybridRetriever, reciprocal_rank_fusion
from retrieval_lab.retriever import ScoredDoc


class MockRetriever:
    """Mock retriever that returns fixed results."""

    def __init__(self, results):
        self.results = results
        self.name = "mock"

    def search(self, query, k):
        return self.results[:k]


def test_reciprocal_rank_fusion_basic():
    list1 = ["doc1", "doc2", "doc3"]
    list2 = ["doc2", "doc3", "doc4"]

    fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=3)

    assert len(fused) == 3
    # doc2 and doc3 appear in both lists, so they should rank higher
    assert fused[0] in ["doc2", "doc3"]


def test_reciprocal_rank_fusion_empty():
    fused = reciprocal_rank_fusion([], k=60, top_k=10)
    assert fused == []


def test_hybrid_retriever():
    results1 = [
        ScoredDoc(doc_id="doc1", score=0.9),
        ScoredDoc(doc_id="doc2", score=0.7),
    ]
    results2 = [
        ScoredDoc(doc_id="doc2", score=0.8),
        ScoredDoc(doc_id="doc3", score=0.6),
    ]

    retriever1 = MockRetriever(results1)
    retriever2 = MockRetriever(results2)

    hybrid = HybridRetriever([retriever1, retriever2], top_k=2)
    results = hybrid.search("test query", k=2)

    assert len(results) == 2
    # doc2 should be in the results (appears in both lists)
    doc_ids = [r.doc_id for r in results]
    assert "doc2" in doc_ids
