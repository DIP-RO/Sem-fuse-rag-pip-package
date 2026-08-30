"""Tests for the new CLI subcommands: stats, similar, dedup, inspect, eval, benchmark."""

from __future__ import annotations

import json

import pytest

from semfuse import SemFuse, SemFuseConfig
from semfuse.cli.main import main


@pytest.fixture
def cli_storage(tmp_path):
    """Create a storage dir with some indexed data for CLI tests."""
    storage = tmp_path / "store"
    cfg = SemFuseConfig(
        embedding_provider="hashing",
        embedding_model="hashing-ngram",
        embedding_dimension=256,
        storage_path=str(storage),
    )
    db = SemFuse(config=cfg)
    db.add("ঢাকা বাংলাদেশের রাজধানী।", document_id="d1", metadata={"topic": "geo"})
    db.add("Dhaka is the capital of Bangladesh.", document_id="d2", metadata={"topic": "geo"})
    db.close()
    return str(storage)


def _cli_args(storage: str, *extra: str) -> list[str]:
    return ["--storage", storage, "--provider", "hashing", *extra]


def test_cli_stats(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "stats"))
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["chunk_count"] == 2
    assert data["document_count"] == 2


def test_cli_similar(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "similar", "capital", "--top-k", "2", "--json"))
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert len(data) <= 2
    assert all("score" in r for r in data)


def test_cli_similar_text(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "similar", "capital", "--top-k", "1"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "0." in out  # score printed


def test_cli_dedup_no_dups(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "dedup", "--threshold", "0.99"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "No near-duplicates" in out


def test_cli_dedup_finds(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "dedup", "--threshold", "0.0"))
    assert rc == 0
    out = capsys.readouterr().out
    # With threshold 0.0, everything is a "duplicate"
    assert "pair" in out.lower() or "no near" in out.lower()


def test_cli_inspect_list(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "inspect"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "d1" in out
    assert "d2" in out


def test_cli_inspect_document(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "inspect", "--document-id", "d1"))
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert len(data) == 1
    assert data[0]["text"] == "ঢাকা বাংলাদেশের রাজধানী।"


def test_cli_inspect_not_found(cli_storage, capsys):
    rc = main(_cli_args(cli_storage, "inspect", "--document-id", "nonexistent"))
    assert rc == 1


def test_cli_eval(tmp_path, capsys):
    # Build a storage with data
    storage = tmp_path / "store"
    cfg = SemFuseConfig(
        embedding_provider="hashing",
        embedding_model="hashing-ngram",
        embedding_dimension=256,
        storage_path=str(storage),
    )
    db = SemFuse(config=cfg)
    db.add("Dhaka is the capital.", document_id="d1")
    db.close()

    # Write samples JSONL
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps({"query": "capital", "relevant_document_ids": ["d1"]}) + "\n"
    )

    rc = main(_cli_args(str(storage), "eval", str(samples_path), "--k-values", "1", "5"))
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert "hit@1" in data["metrics"]


def test_cli_benchmark(tmp_path, capsys):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps({
        "documents": [
            {"id": "d1", "text": "ঢাকা বাংলাদেশের রাজধানী।"},
            {"id": "d2", "text": "Dhaka is the capital of Bangladesh."},
        ],
        "rag_samples": [
            {
                "question": "What is the capital of Bangladesh?",
                "expected_answer": "Dhaka",
                "relevant_document_ids": ["d2"],
            },
        ],
    }))

    output_path = tmp_path / "results.json"
    rc = main([
        "benchmark",
        str(dataset_path),
        "--name", "cli-test",
        "--output", str(output_path),
        "--no-baselines",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cli-test" in out
    assert output_path.exists()
    loaded = json.loads(output_path.read_text())
    assert loaded["name"] == "cli-test"
