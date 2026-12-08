"""Corpus loading.

Two on-disk layouts are supported:

``corpus.jsonl``
    One JSON object per line.  The identifier is read from ``doc_id``, ``_id`` or
    ``id`` (in that order); the body from ``text``; an optional ``title`` is
    prepended to the body when present.  This is the BEIR layout plus a couple
    of friendly aliases.

``*.txt`` files
    Every ``.txt`` file below the directory becomes one document whose id is its
    POSIX-style path relative to the directory, without the ``.txt`` suffix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["Document", "load_corpus", "load_corpus_dir", "load_corpus_jsonl"]

_ID_FIELDS = ("doc_id", "_id", "id")


@dataclass(frozen=True, slots=True)
class Document:
    """A single document in a corpus."""

    doc_id: str
    text: str

    @property
    def index_text(self) -> str:
        """Text handed to the retrievers (identical to :attr:`text`)."""
        return self.text


def load_corpus_jsonl(path: str | Path) -> list[Document]:
    """Load documents from a JSONL file.

    Raises
    ------
    ValueError
        If a line is not valid JSON, is not an object, or has no usable id.
    """
    file_path = Path(path)
    documents: list[Document] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - message only
                raise ValueError(f"{file_path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{file_path}:{line_number}: expected a JSON object")
            doc_id = next((str(record[key]) for key in _ID_FIELDS if key in record), None)
            if doc_id is None:
                raise ValueError(f"{file_path}:{line_number}: record has no id field")
            body = str(record.get("text", ""))
            title = str(record.get("title", "") or "")
            text = f"{title} {body}".strip() if title else body
            documents.append(Document(doc_id=doc_id, text=text))
    return documents


def load_corpus_dir(path: str | Path) -> list[Document]:
    """Load documents from a directory.

    A ``corpus.jsonl`` file inside the directory takes precedence; otherwise
    every ``*.txt`` file below it is loaded.
    """
    directory = Path(path)
    if not directory.is_dir():
        raise NotADirectoryError(f"not a directory: {directory}")
    jsonl = directory / "corpus.jsonl"
    if jsonl.is_file():
        return load_corpus_jsonl(jsonl)
    files = sorted(p for p in directory.rglob("*.txt") if p.is_file())
    documents: list[Document] = []
    for file_path in files:
        relative = file_path.relative_to(directory).as_posix()
        doc_id = relative[: -len(".txt")]
        documents.append(Document(doc_id=doc_id, text=file_path.read_text(encoding="utf-8")))
    return documents


def load_corpus(path: str | Path) -> list[Document]:
    """Load a corpus from a JSONL file or from a directory of documents."""
    target = Path(path)
    if target.is_dir():
        return load_corpus_dir(target)
    if target.is_file():
        return load_corpus_jsonl(target)
    raise FileNotFoundError(f"no such corpus: {target}")
