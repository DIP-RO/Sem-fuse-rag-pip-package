"""Tests for the new developer-experience and ergonomics features.

Covers: context manager, serialization (to_dict/to_json), rich HTML repr,
document/chunk access, stats, search_many, find_similar, find_duplicates,
expand_query, add_records, remove_document, update_metadata.
"""

from __future__ import annotations

import json
import tempfile

import pytest

from semfuse import SemFuse, SemFuseConfig
from semfuse.core.enums import SearchMode
from semfuse.core.exceptions import ConfigurationError


def _make_db(td: str) -> SemFuse:
    cfg = SemFuseConfig(
        embedding_provider="hashing",
        embedding_model="hashing-ngram",
        embedding_dimension=256,
        storage_path=td,
        search_mode=SearchMode.HYBRID,
    )
    return SemFuse(config=cfg)


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


def test_context_manager_persists_on_exit() -> None:
    with tempfile.TemporaryDirectory() as td:
        with _make_db(td) as db:
            db.add("hello world", document_id="d1")
        # Reopen — data should persist.
        db2 = _make_db(td)
        assert db2.count() == 1


def test_context_manager_persists_on_exception() -> None:
    with tempfile.TemporaryDirectory() as td:
        try:
            with _make_db(td) as db:
                db.add("hello world", document_id="d1")
                raise ValueError("boom")
        except ValueError:
            pass
        db2 = _make_db(td)
        assert db2.count() == 1


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_search_result_to_dict() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("ঢাকা বাংলাদেশের রাজধানী।", document_id="d1")
        r = db.search("ঢাকা")[0]
        d = r.to_dict()
        assert isinstance(d, dict)
        assert "text" in d
        assert "score" in d
        assert d["document_id"] == "d1"


def test_search_result_to_json() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("test text", document_id="d1")
        r = db.search("test")[0]
        s = r.to_json()
        parsed = json.loads(s)
        assert parsed["document_id"] == "d1"


def test_search_result_repr_html() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("test text", document_id="d1")
        r = db.search("test")[0]
        html = r._repr_html_()
        assert "<table" in html
        assert "test text" in html


def test_rag_response_to_dict_and_json() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        resp = db.ask("What is the capital?")
        d = resp.to_dict()
        assert "answer" in d
        assert "citations" in d
        s = resp.to_json()
        parsed = json.loads(s)
        assert "answer" in parsed


def test_rag_response_repr_html() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        resp = db.ask("What is the capital?")
        html = resp._repr_html_()
        assert "<table" in html


def test_collection_info_repr_html() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("test", document_id="d1")
        ci = db.collection_info()
        html = ci._repr_html_()
        assert "<table" in html
        assert "d1" not in html  # name, not doc ids


def test_document_chunk_to_dict() -> None:
    from semfuse.core.enums import Language
    from semfuse.core.types import DocumentChunk

    chunk = DocumentChunk(
        chunk_id="c1",
        document_id="d1",
        text="hello",
        normalized_text="hello",
        language=Language.EN,
    )
    d = chunk.to_dict()
    assert d["chunk_id"] == "c1"
    assert d["language"] == "en"


# ---------------------------------------------------------------------------
# Document / chunk access
# ---------------------------------------------------------------------------


def test_get_chunk_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("hello world", document_id="d1")
        chunks = db.get_document("d1")
        cid = chunks[0].chunk_id
        c = db.get_chunk(cid)
        assert c is not None
        assert c.chunk_id == cid


def test_get_chunk_not_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        assert db.get_chunk("nonexistent") is None


def test_get_document_chunks_ordered() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        long_text = "Sentence one. " * 100
        db.add(long_text, document_id="d1")
        chunks = db.get_document("d1")
        assert len(chunks) > 1
        indices = [c.chunk_index for c in chunks]
        assert indices == sorted(indices)


def test_get_document_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        assert db.get_document("nonexistent") == []


def test_document_ids() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("text one", document_id="d1")
        db.add("text two", document_id="d2")
        assert db.document_ids() == ["d1", "d2"]


def test_iter_chunks() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("text one", document_id="d1")
        db.add("text two", document_id="d2")
        chunks = list(db.iter_chunks())
        assert len(chunks) == 2


def test_remove_document() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("text one", document_id="d1")
        db.add("text two", document_id="d2")
        removed = db.remove_document("d1")
        assert removed == 1
        assert db.document_ids() == ["d2"]
        assert db.count() == 1


def test_remove_document_not_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        removed = db.remove_document("nonexistent")
        assert removed == 0


def test_update_metadata() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("hello world", document_id="d1")
        cid = db.get_document("d1")[0].chunk_id
        ok = db.update_metadata(cid, {"topic": "test", "lang": "en"})
        assert ok is True
        c = db.get_chunk(cid)
        assert c is not None
        assert c.metadata["topic"] == "test"


def test_update_metadata_not_found() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        ok = db.update_metadata("nonexistent", {"x": 1})
        assert ok is False


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def test_stats_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        s = db.stats()
        assert s["chunk_count"] == 0
        assert s["document_count"] == 0


def test_stats_populated() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("ঢাকা বাংলাদেশের রাজধানী।", document_id="d1")
        db.add("Dhaka is the capital.", document_id="d2")
        s = db.stats()
        assert s["chunk_count"] == 2
        assert s["document_count"] == 2
        assert "bn" in s["language_distribution"]
        assert "en" in s["language_distribution"]
        assert s["avg_chunk_chars"] > 0
        assert s["unique_content_hashes"] == 2


# ---------------------------------------------------------------------------
# Batch search
# ---------------------------------------------------------------------------


def test_search_many() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("ঢাকা বাংলাদেশের রাজধানী।", document_id="d1")
        db.add("Dhaka is the capital.", document_id="d2")
        results = db.search_many(["capital", "ঢাকা"], top_k=2)
        assert len(results) == 2
        assert all(len(r) <= 2 for r in results)


def test_search_many_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        results = db.search_many([])
        assert results == []


# ---------------------------------------------------------------------------
# find_similar
# ---------------------------------------------------------------------------


def test_find_similar_returns_results() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        db.add("The Padma is a major river.", document_id="d2")
        results = db.find_similar("capital city", top_k=2)
        assert len(results) > 0
        assert all(isinstance(r.score, float) for r in results)


def test_find_similar_exclude_document() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        db.add("Dhaka is the capital of Bangladesh.", document_id="d2")
        results = db.find_similar("capital", top_k=5, exclude_document_id="d1")
        assert all(r.document_id != "d1" for r in results)


def test_find_similar_empty_query_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        with pytest.raises(ConfigurationError, match="non-empty"):
            db.find_similar("")


# ---------------------------------------------------------------------------
# find_duplicates
# ---------------------------------------------------------------------------


def test_find_duplicates_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        assert db.find_duplicates() == []


def test_find_duplicates_finds_near_dups() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        # Use slightly different text so they aren't content-hash deduped,
        # but still near-duplicate in embedding space.
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        db.add("Dhaka is the capital of Bangladesh. It is the largest city.", document_id="d2")
        pairs = db.find_duplicates(threshold=0.3)
        assert len(pairs) >= 1


def test_find_duplicates_no_dups() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital.", document_id="d1")
        db.add("The Padma river flows.", document_id="d2")
        pairs = db.find_duplicates(threshold=0.9)
        assert pairs == []


# ---------------------------------------------------------------------------
# expand_query
# ---------------------------------------------------------------------------


def test_expand_query_returns_tokens() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add("Dhaka is the capital of Bangladesh.", document_id="d1")
        tokens = db.expand_query("capital")
        assert isinstance(tokens, list)
        # Should surface some tokens from the retrieved passage.
        assert len(tokens) > 0


def test_expand_query_empty_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        with pytest.raises(ConfigurationError, match="non-empty"):
            db.expand_query("")


# ---------------------------------------------------------------------------
# add_records
# ---------------------------------------------------------------------------


def test_add_records_basic() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        n = db.add_records([
            {"id": "r1", "text": "hello world", "topic": "greeting"},
            {"id": "r2", "text": "foo bar", "topic": "misc"},
        ])
        assert n == 2
        assert db.count() == 2


def test_add_records_metadata_extraction() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add_records([
            {"id": "r1", "text": "hello", "topic": "greeting", "lang": "en"},
        ])
        r = db.search("hello")[0]
        assert r.metadata.get("topic") == "greeting"
        assert r.metadata.get("lang") == "en"


def test_add_records_custom_text_field() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add_records(
            [{"id": "r1", "body": "hello world"}],
            text_field="body",
        )
        assert db.count() == 1


def test_add_records_missing_text_field_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        with pytest.raises(ConfigurationError, match="text_field"):
            db.add_records([{"id": "r1", "body": "no text field here"}], text_field="text")


def test_add_records_empty() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        assert db.add_records([]) == 0


def test_add_records_explicit_metadata_fields() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = _make_db(td)
        db.add_records(
            [{"id": "r1", "text": "hello", "topic": "g", "secret": "s"}],
            metadata_fields=["topic"],
        )
        r = db.search("hello")[0]
        assert r.metadata.get("topic") == "g"
        assert "secret" not in r.metadata
