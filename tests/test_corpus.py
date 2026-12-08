"""Tests for corpus loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval_lab.corpus import Document, load_corpus, load_corpus_dir, load_corpus_jsonl


def test_load_jsonl_with_title(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"_id": "a", "title": "T", "text": "body"})
        + "\n"
        + json.dumps({"doc_id": "b", "text": "other"})
        + "\n"
        + json.dumps({"id": "c", "text": "third", "title": None})
        + "\n",
        encoding="utf-8",
    )
    documents = load_corpus_jsonl(path)
    assert [doc.doc_id for doc in documents] == ["a", "b", "c"]
    assert documents[0].text == "T body"
    assert documents[1].text == "other"
    assert documents[2].text == "third"


def test_load_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text('\n{"id": "a", "text": "x"}\n\n', encoding="utf-8")
    assert [doc.doc_id for doc in load_corpus_jsonl(path)] == ["a"]


def test_load_jsonl_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_corpus_jsonl(path)


def test_load_jsonl_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        load_corpus_jsonl(path)


def test_load_jsonl_rejects_missing_id(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text": "no id"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no id field"):
        load_corpus_jsonl(path)


def test_load_dir_of_txt_files(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("first", encoding="utf-8")
    (tmp_path / "sub" / "b.txt").write_text("second", encoding="utf-8")
    documents = load_corpus_dir(tmp_path)
    assert [(doc.doc_id, doc.text) for doc in documents] == [
        ("a", "first"),
        ("sub/b", "second"),
    ]


def test_load_dir_prefers_corpus_jsonl(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text('{"id": "j", "text": "jsonl"}\n', encoding="utf-8")
    (tmp_path / "a.txt").write_text("txt", encoding="utf-8")
    assert [doc.doc_id for doc in load_corpus_dir(tmp_path)] == ["j"]


def test_load_dir_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load_corpus_dir(tmp_path / "nope")


def test_load_corpus_dispatches(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"id": "a", "text": "x"}\n', encoding="utf-8")
    assert load_corpus(path)[0].doc_id == "a"
    (tmp_path / "b.txt").write_text("y", encoding="utf-8")
    assert load_corpus(tmp_path)[0].doc_id == "a"
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "missing")


def test_document_index_text_is_the_text() -> None:
    document = Document("d", "hello")
    assert document.index_text == "hello"
    assert document == Document("d", "hello")
