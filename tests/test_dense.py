"""Tests for the hashing embedder and the brute-force dense index."""

from __future__ import annotations

import numpy as np
import pytest

from retrieval_lab.corpus import Document
from retrieval_lab.dense import BruteForceIndex, DenseRetriever, HashingEmbedder
from retrieval_lab.dense.base import Embedder, l2_normalize

DOCS = [
    Document("d1", "the quick brown fox jumps over the lazy dog"),
    Document("d2", "quick foxes leap over lazy dogs in summer"),
    Document("d3", "machine learning and information retrieval"),
]


def test_embedder_protocol_is_satisfied() -> None:
    assert isinstance(HashingEmbedder(dim=8), Embedder)


def test_vectors_are_unit_length() -> None:
    vectors = HashingEmbedder(dim=64).embed(["hello world", "another text"])
    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_empty_text_gives_a_zero_vector() -> None:
    vectors = HashingEmbedder(dim=8).embed(["", "!!!", "text"])
    assert np.allclose(vectors[0], 0.0)
    assert np.allclose(vectors[1], 0.0)
    assert np.linalg.norm(vectors[2]) == pytest.approx(1.0)


def test_embedding_is_deterministic() -> None:
    embedder = HashingEmbedder(dim=32)
    first = embedder.embed(["deterministic text"])
    second = embedder.embed(["deterministic text"])
    assert np.array_equal(first, second)


def test_seeds_give_different_vectors() -> None:
    text = ["the same text"]
    assert not np.array_equal(
        HashingEmbedder(dim=32, seed=0).embed(text),
        HashingEmbedder(dim=32, seed=1).embed(text),
    )


def test_identical_text_has_similarity_one() -> None:
    embedder = HashingEmbedder(dim=128)
    a, b = embedder.embed(["quick brown fox", "quick brown fox"])
    assert float(a @ b) == pytest.approx(1.0, abs=1e-6)


def test_unrelated_texts_are_roughly_orthogonal() -> None:
    embedder = HashingEmbedder(dim=1024)
    a, b = embedder.embed(["quick brown fox", "quantum chromodynamics lattice"])
    assert abs(float(a @ b)) < 0.2


def test_bigrams_distinguish_word_order() -> None:
    embedder = HashingEmbedder(dim=2048, use_bigrams=True)
    a, b = embedder.embed(["alpha beta gamma", "gamma beta alpha"])
    assert float(a @ b) < 1.0
    plain = HashingEmbedder(dim=2048, use_bigrams=False)
    c, d = plain.embed(["alpha beta gamma", "gamma beta alpha"])
    assert float(c @ d) == pytest.approx(1.0, abs=1e-6)


def test_dimension_must_be_positive() -> None:
    with pytest.raises(ValueError, match="dim must be positive"):
        HashingEmbedder(dim=0)


def test_l2_normalize_handles_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])


def test_brute_force_matches_manual_cosine() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 16)).astype(np.float32)
    index = BruteForceIndex(vectors)
    query = rng.normal(size=16).astype(np.float32)
    indices, scores = index.search(query, 5)
    expected = l2_normalize(vectors) @ l2_normalize(query.reshape(1, -1))[0]
    assert indices.tolist() == np.argsort(-expected, kind="stable")[:5].tolist()
    assert np.allclose(scores, expected[indices], atol=1e-6)


def test_brute_force_ties_resolve_to_lower_index() -> None:
    vectors = np.ones((4, 3), dtype=np.float32)
    indices, scores = index_search_all(vectors, 2)
    assert indices.tolist() == [0, 1]
    assert np.allclose(scores, 1.0)


def index_search_all(vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return BruteForceIndex(vectors).search(np.ones(vectors.shape[1], dtype=np.float32), k)


def test_brute_force_edge_cases() -> None:
    index = BruteForceIndex(np.zeros((3, 4), dtype=np.float32))
    assert index.n_vectors == 3
    assert index.search(np.ones(4, dtype=np.float32), 0)[0].size == 0
    assert index.search(np.ones(4, dtype=np.float32), -1)[0].size == 0
    # k above the corpus size returns everything.
    indices, _ = index.search(np.ones(4, dtype=np.float32), 99)
    assert indices.tolist() == [0, 1, 2]
    empty = BruteForceIndex(np.zeros((0, 4), dtype=np.float32))
    assert empty.search(np.ones(4, dtype=np.float32), 3)[0].size == 0


def test_brute_force_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError, match="2-D array"):
        BruteForceIndex(np.zeros(4, dtype=np.float32))


def test_dense_retriever_ranks_the_matching_document_first() -> None:
    retriever = DenseRetriever.build(DOCS, HashingEmbedder(dim=2048))
    assert retriever.name == "dense-brute"
    hits = retriever.search("machine learning information retrieval", k=3)
    assert hits[0].doc_id == "d3"
    assert hits[0].score >= hits[1].score
    assert retriever.search("anything", k=0) == []


def test_dense_retriever_validates_inputs() -> None:
    embedder = HashingEmbedder(dim=16)
    with pytest.raises(ValueError, match="empty corpus"):
        DenseRetriever.build([], embedder)
    with pytest.raises(ValueError, match="duplicate document ids"):
        DenseRetriever.build([Document("a", "x"), Document("a", "y")], embedder)
    index = BruteForceIndex(np.zeros((2, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="disagree on the number of documents"):
        DenseRetriever(index, embedder, ["only-one"])


def test_dense_retriever_accepts_a_custom_index_factory() -> None:
    calls: list[int] = []

    def factory(vectors: np.ndarray) -> BruteForceIndex:
        calls.append(int(vectors.shape[0]))
        return BruteForceIndex(vectors)

    retriever = DenseRetriever.build(DOCS, HashingEmbedder(dim=32), factory)
    assert calls == [3]
    assert retriever.search("quick fox", k=1)[0].doc_id in {"d1", "d2"}
