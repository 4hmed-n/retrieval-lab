"""Tests for the evaluation dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval_lab.dataset import Query, load_beir_qrels, load_queries


def write(path: Path, *records: object) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_load_graded_relevance(tmp_path: Path) -> None:
    path = write(
        tmp_path / "q.jsonl",
        {"query_id": "q1", "text": "a", "relevant": {"d1": 2, "d2": 1, "d3": 0}},
    )
    (query,) = load_queries(path)
    assert query == Query("q1", "a", {"d1": 2.0, "d2": 1.0}, True)
    assert query.relevant_ids == frozenset({"d1", "d2"})


def test_load_list_relevance(tmp_path: Path) -> None:
    path = write(tmp_path / "q.jsonl", {"id": "q1", "query": "a", "relevant_ids": ["d1", "d2"]})
    (query,) = load_queries(path)
    assert query.relevance == {"d1": 1.0, "d2": 1.0}


def test_load_beir_aliases(tmp_path: Path) -> None:
    path = write(tmp_path / "q.jsonl", {"_id": "q1", "text": "a", "qrels": {"d1": 1}})
    (query,) = load_queries(path)
    assert query.query_id == "q1"


def test_missing_relevance_means_no_relevant_documents(tmp_path: Path) -> None:
    path = write(tmp_path / "q.jsonl", {"query_id": "q1", "text": "a"})
    (query,) = load_queries(path)
    assert query.relevance == {}
    assert query.relevant_ids == frozenset()
    assert query.answerable is True


def test_unanswerable_query(tmp_path: Path) -> None:
    path = write(
        tmp_path / "q.jsonl",
        {"query_id": "q1", "text": "a", "answerable": False},
        {"query_id": "q2", "text": "b", "answerable": True, "relevant": ["d1"]},
    )
    first, second = load_queries(path)
    assert first.answerable is False
    assert second.answerable is True


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text('\n{"query_id": "q1", "text": "a"}\n\n', encoding="utf-8")
    assert len(load_queries(path)) == 1


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("{nope}", "invalid JSON"),
        ("[1]", "expected a JSON object"),
        ('{"text": "a"}', "no id field"),
        ('{"query_id": "q1"}', "no text field"),
        ('{"query_id": "q1", "text": "a", "answerable": 1}', "answerable must be a boolean"),
        ('{"query_id": "q1", "text": "a", "relevant": 5}', "must be an object or a list"),
        ('{"query_id": "q1", "text": "a", "relevant": {"d": "x"}}', "not a number"),
    ],
)
def test_malformed_records_raise(tmp_path: Path, payload: str, message: str) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text(payload + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_queries(path)


def test_load_beir_qrels(tmp_path: Path) -> None:
    path = tmp_path / "test.tsv"
    path.write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\nq2\td3\t2\n", encoding="utf-8"
    )
    qrels = load_beir_qrels(path)
    assert qrels == {"q1": {"d1": 1.0}, "q2": {"d3": 2.0}}


def test_load_beir_qrels_rejects_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "test.tsv"
    path.write_text("q1\td1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="3 tab-separated fields"):
        load_beir_qrels(path)

    path.write_text("q1\td1\tabc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="score is not a number"):
        load_beir_qrels(path)
