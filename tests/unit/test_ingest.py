"""Tests for the semfuse.ingest subpackage (JSONL, CSV ingestion)."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from semfuse import SemFuse, SemFuseConfig
from semfuse.core.exceptions import DocumentLoadError
from semfuse.ingest import add_csv, add_jsonl


def _make_db(td: str) -> SemFuse:
    cfg = SemFuseConfig(
        embedding_provider="hashing",
        embedding_model="hashing-ngram",
        embedding_dimension=256,
        storage_path=td,
    )
    return SemFuse(config=cfg)


def test_add_jsonl_basic() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "j1", "text": "hello world", "topic": "g"}) + "\n")
            f.write(json.dumps({"id": "j2", "text": "foo bar", "topic": "x"}) + "\n")
        db = _make_db(td)
        n = add_jsonl(db, path)
        assert n == 2
        assert db.count() == 2


def test_add_jsonl_custom_fields() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"doc_id": "j1", "body": "hello world", "cat": "g"}) + "\n")
        db = _make_db(td)
        add_jsonl(db, path, text_field="body", id_field="doc_id")
        r = db.search("hello")[0]
        assert r.metadata.get("cat") == "g"


def test_add_jsonl_limit() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for i in range(10):
                f.write(json.dumps({"id": f"j{i}", "text": f"doc {i}"}) + "\n")
        db = _make_db(td)
        n = add_jsonl(db, path, limit=3)
        assert n == 3


def test_add_jsonl_skips_blank_lines() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "j1", "text": "hello"}) + "\n")
            f.write("\n")
            f.write(json.dumps({"id": "j2", "text": "world"}) + "\n")
        db = _make_db(td)
        n = add_jsonl(db, path)
        assert n == 2


def test_add_jsonl_invalid_json_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not valid json}\n")
        db = _make_db(td)
        with pytest.raises(DocumentLoadError, match="Invalid JSON"):
            add_jsonl(db, path)


def test_add_jsonl_file_not_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        with pytest.raises(DocumentLoadError, match="File not found"):
            add_jsonl(db, os.path.join(td, "nonexistent.jsonl"))


def test_add_csv_basic() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("id,text,topic\n")
            f.write("c1,hello world,g\n")
            f.write("c2,foo bar,x\n")
        db = _make_db(td)
        n = add_csv(db, path)
        assert n == 2
        assert db.count() == 2


def test_add_csv_custom_text_field() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("id,abstract,topic\n")
            f.write("c1,hello world,g\n")
        db = _make_db(td)
        add_csv(db, path, text_field="abstract")
        assert db.count() == 1


def test_add_csv_missing_text_column_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("id,body,topic\n")
            f.write("c1,hello,g\n")
        db = _make_db(td)
        with pytest.raises(DocumentLoadError, match="no column"):
            add_csv(db, path, text_field="text")


def test_add_csv_limit() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("id,text\n")
            for i in range(10):
                f.write(f"c{i},doc {i}\n")
        db = _make_db(td)
        n = add_csv(db, path, limit=3)
        assert n == 3


def test_add_csv_file_not_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        with pytest.raises(DocumentLoadError, match="File not found"):
            add_csv(db, os.path.join(td, "nonexistent.csv"))


def test_add_csv_metadata_extraction() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "data.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("id,text,topic,lang\n")
            f.write("c1,hello world,g,en\n")
        db = _make_db(td)
        add_csv(db, path)
        r = db.search("hello")[0]
        assert r.metadata.get("topic") == "g"
        assert r.metadata.get("lang") == "en"
