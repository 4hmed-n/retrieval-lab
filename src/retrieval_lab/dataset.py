"""Evaluation dataset loading.

The canonical format is one JSON object per line::

    {"query_id": "q1", "text": "how does ...", "relevant": {"d1": 1, "d2": 2}}

Aliases are accepted so that BEIR-style files can be read with a minimum of
conversion:

``query_id`` / ``id`` / ``_id``
    Query identifier.
``text`` / ``query``
    Query string.
``relevant`` / ``relevant_ids`` / ``qrels``
    Relevance judgements, either a ``{doc_id: grade}`` mapping or a list of
    document ids (which is read as grade ``1.0``).
``answerable``
    ``true`` by default.  ``false`` marks a question the corpus cannot answer;
    those queries carry no relevant document and are only used by the
    answerability evaluation (:mod:`retrieval_lab.answerability`).

Grades of ``0`` are dropped: a judged-but-irrelevant document must not count as
a target for Recall@k or nDCG@k.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Query", "load_beir_qrels", "load_queries"]

_ID_FIELDS = ("query_id", "id", "_id")
_TEXT_FIELDS = ("text", "query")
_RELEVANCE_FIELDS = ("relevant", "relevant_ids", "qrels")


@dataclass(frozen=True, slots=True)
class Query:
    """A query, its relevance judgements and whether the corpus can answer it."""

    query_id: str
    text: str
    relevance: dict[str, float] = field(default_factory=dict)
    answerable: bool = True

    @property
    def relevant_ids(self) -> frozenset[str]:
        """Ids of the documents with a positive relevance grade."""
        return frozenset(doc_id for doc_id, grade in self.relevance.items() if grade > 0.0)


def _parse_relevance(record: Mapping[str, Any], path: Path, line_number: int) -> dict[str, float]:
    raw: Any = None
    for key in _RELEVANCE_FIELDS:
        if key in record:
            raw = record[key]
            break
    if raw is None:
        return {}
    relevance: dict[str, float] = {}
    if isinstance(raw, Mapping):
        items: Iterable[tuple[Any, Any]] = raw.items()
    elif isinstance(raw, list):
        items = ((item, 1.0) for item in raw)
    else:
        raise ValueError(f"{path}:{line_number}: relevance must be an object or a list")
    for doc_id, grade in items:
        try:
            value = float(grade)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: relevance grade is not a number") from exc
        if value > 0.0:
            relevance[str(doc_id)] = value
    return relevance


def load_queries(path: str | Path) -> list[Query]:
    """Load queries from a JSONL file.

    Raises
    ------
    ValueError
        If a line is not a JSON object, has no id or no text, or carries a
        malformed relevance field.
    """
    file_path = Path(path)
    queries: list[Query] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{file_path}:{line_number}: expected a JSON object")
            query_id = next((str(record[key]) for key in _ID_FIELDS if key in record), None)
            if query_id is None:
                raise ValueError(f"{file_path}:{line_number}: record has no id field")
            text = next((str(record[key]) for key in _TEXT_FIELDS if key in record), None)
            if text is None:
                raise ValueError(f"{file_path}:{line_number}: record has no text field")
            answerable = record.get("answerable", True)
            if not isinstance(answerable, bool):
                raise ValueError(f"{file_path}:{line_number}: answerable must be a boolean")
            queries.append(
                Query(
                    query_id=query_id,
                    text=text,
                    relevance=_parse_relevance(record, file_path, line_number),
                    answerable=answerable,
                )
            )
    return queries


def load_beir_qrels(path: str | Path) -> dict[str, dict[str, float]]:
    """Load a BEIR ``qrels/<split>.tsv`` file into ``{query_id: {doc_id: grade}}``."""
    file_path = Path(path)
    qrels: dict[str, dict[str, float]] = {}
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3:
                raise ValueError(f"{file_path}:{line_number}: expected 3 tab-separated fields")
            query_id, doc_id, score = fields
            if line_number == 1 and query_id == "query-id":
                continue  # BEIR header row
            try:
                grade = float(score)
            except ValueError as exc:
                raise ValueError(f"{file_path}:{line_number}: score is not a number") from exc
            if grade > 0.0:
                qrels.setdefault(query_id, {})[doc_id] = grade
    return qrels
