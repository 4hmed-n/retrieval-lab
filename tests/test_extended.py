"""Exercise ranking, search and index boundaries."""

import numpy as np
import pytest
from retrieval_lab.agentic import AgenticRetriever
from retrieval_lab.conversational import ConversationalSearch
from retrieval_lab.corpus import Document
from retrieval_lab.dense.hnsw import HnswIndex
from retrieval_lab.metrics import ndcg_at_k
from retrieval_lab.neural_ranker import get_neural_ranker
from retrieval_lab.self_correcting import RetrievalResult, SelfCorrectingRetriever
from retrieval_lab.tree_retrieval import build_tree, search_tree


def test_vector_index() -> None:
    vectors = np.random.default_rng(23).normal(size=(80, 10))
    index = HnswIndex(vectors, m=4, ef_construction=20, ef_search=40)
    assert index.max_level == max(index.level)
    assert index.neighbours(0)
    assert not index.neighbours(0, 100)
    for i in (3, 8, 12, 33):
        ids, scores = index.search(vectors[i], 3)
        assert ids[0] == i
        assert scores[0] == pytest.approx(1)
        assert np.all(np.diff(scores) <= 0)
    assert not index.search(vectors[0], 0)[0].size
    with pytest.raises(ValueError, match="m must"):
        HnswIndex(vectors, m=1)
    with pytest.raises(ValueError, match="positive"):
        HnswIndex(vectors, ef_construction=0)
    with pytest.raises(ValueError, match="2-D"):
        HnswIndex(vectors[0])


class Backend:
    def search(self, query: str, k: int) -> list[RetrievalResult]:
        return [RetrievalResult("a", 0.1, query)][:k]


def test_search_context() -> None:
    backend = Backend()
    chat = ConversationalSearch(backend, max_history=1)
    assert chat.search("models")[0].doc_id == "a"
    chat.search("what about them?")
    assert len(chat.get_history()) == 1
    chat.clear_history()
    assert not chat.get_history()
    retry = SelfCorrectingRetriever(backend)
    assert len(retry.retrieve("models")) == 1
    assert not retry.retrieve("models", 0)
    agent = AgenticRetriever({"local": backend})
    assert len(agent.retrieve("models")) == 1
    assert len(agent.get_steps()) == 2
    assert len(agent.retrieve("models", 1)) == 1
    assert not AgenticRetriever({}).retrieve("many more words")


def test_ranking() -> None:
    assert ndcg_at_k(["a", "a"], {"a": 1}, 2) == 1
    docs = [Document("a", "red sky"), Document("b", "blue sky")]
    tree = build_tree(docs, 1)
    assert search_tree(tree, "BLUE") == [docs[1]]
    assert not search_tree(tree, "no")
    with pytest.raises(ValueError, match="positive"):
        build_tree(docs, 0)
    ranker = get_neural_ranker()
    assert ranker.rank("sky", ["sea", "sky"])[0][0] == 1
    assert ranker.rerank("sky", [("sea", 0.0), ("sky", 1.0)])[0][0] == "sky"
