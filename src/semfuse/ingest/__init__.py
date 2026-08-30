"""Structured data ingestion helpers (JSONL, CSV) — stdlib only.

These helpers read common research data formats into the list-of-dicts shape
that :meth:`SemFuse.add_records` expects, so a researcher can index a corpus
from a file in one line::

    from semfuse import SemFuse
    from semfuse.ingest import add_jsonl, add_csv

    db = SemFuse()
    add_jsonl(db, "corpus.jsonl", text_field="body", id_field="doc_id")
    add_csv(db, "corpus.csv", text_field="abstract")
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from semfuse.core.client import SemFuse
from semfuse.core.exceptions import DocumentLoadError


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise DocumentLoadError(f"File not found: {p}")
    return p


def add_jsonl(
    db: SemFuse,
    path: str | Path,
    *,
    text_field: str = "text",
    id_field: str | None = "id",
    metadata_fields: list[str] | None = None,
    source: str | None = None,
    persist: bool = True,
    limit: int | None = None,
) -> int:
    """Index records from a JSONL file (one JSON object per line).

    Args:
        db: The SemFuse client.
        path: Path to the .jsonl file.
        text_field: Key in each JSON object containing the text to index.
        id_field: Key for the document id (None to auto-generate).
        metadata_fields: Keys to extract as metadata (None = all except text/id).
        source: Source label (defaults to the file path).
        persist: Whether to persist after indexing.
        limit: Max number of records to read (None = all).

    Returns:
        Number of chunks added.
    """
    p = _resolve(path)
    src = source or str(p)
    records: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if limit is not None and len(records) >= limit:
                break
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DocumentLoadError(f"Invalid JSON on line {i + 1} of {p}: {exc}") from exc
    return db.add_records(
        records,
        text_field=text_field,
        id_field=id_field,
        metadata_fields=metadata_fields,
        source=src,
        persist=persist,
    )


def add_csv(
    db: SemFuse,
    path: str | Path,
    *,
    text_field: str = "text",
    id_field: str | None = "id",
    metadata_fields: list[str] | None = None,
    source: str | None = None,
    persist: bool = True,
    limit: int | None = None,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> int:
    """Index records from a CSV file.

    Args:
        db: The SemFuse client.
        path: Path to the .csv file.
        text_field: Column name containing the text to index.
        id_field: Column name for the document id (None to auto-generate).
        metadata_fields: Columns to extract as metadata (None = all except text/id).
        source: Source label (defaults to the file path).
        persist: Whether to persist after indexing.
        limit: Max number of rows to read (None = all).
        delimiter: CSV delimiter (default comma).
        encoding: File encoding.

    Returns:
        Number of chunks added.
    """
    p = _resolve(path)
    src = source or str(p)
    records: list[dict[str, Any]] = []
    with open(p, encoding=encoding, newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            raise DocumentLoadError(f"CSV file {p} has no header row")
        if text_field not in reader.fieldnames:
            raise DocumentLoadError(
                f"CSV file {p} has no column {text_field!r}. "
                f"Available: {reader.fieldnames}"
            )
        for row in reader:
            if limit is not None and len(records) >= limit:
                break
            records.append(dict(row))
    return db.add_records(
        records,
        text_field=text_field,
        id_field=id_field,
        metadata_fields=metadata_fields,
        source=src,
        persist=persist,
    )


__all__ = ["add_csv", "add_jsonl"]
