"""Tests for the semfuse.research subpackage (benchmark, experiment save/load)."""

from __future__ import annotations

import json
import os
import tempfile

from semfuse.evaluation.rag_runner import RAGEvalSample
from semfuse.evaluation.runner import EvalSample
from semfuse.research import Experiment, benchmark

_DOCUMENTS = [
    ("capital_bn", "ঢাকা বাংলাদেশের রাজধানী।"),
    ("capital_en", "Dhaka is the capital of Bangladesh."),
]

_RAG_SAMPLES = [
    RAGEvalSample(
        question="বাংলাদেশের রাজধানী কী?",
        expected_answer="ঢাকা",
        relevant_document_ids=frozenset({"capital_bn"}),
    ),
    RAGEvalSample(
        question="What is the capital of Bangladesh?",
        expected_answer="Dhaka",
        relevant_document_ids=frozenset({"capital_en"}),
    ),
]

_RETRIEVAL_SAMPLES = [
    EvalSample(query="capital", relevant_document_ids=frozenset({"capital_en"})),
]


def test_benchmark_full() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        retrieval_samples=_RETRIEVAL_SAMPLES,
        name="test-bench",
        run_baselines=False,  # SLM not installed in test env
    )
    assert exp.name == "test-bench"
    assert exp.corpus_stats["chunk_count"] == 2
    assert exp.retrieval_report is not None
    assert "hit@1" in exp.retrieval_report["metrics"]
    assert exp.rag_report is not None
    assert "answer_accuracy" in exp.rag_report["metrics"]
    assert exp.ablation_report is not None
    assert len(exp.ablation_report["experiments"]) > 0


def test_benchmark_no_ablation() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        run_ablation=False,
        run_baselines=False,
    )
    assert exp.ablation_report is None
    assert exp.rag_report is not None


def test_benchmark_no_samples() -> None:
    exp = benchmark(_DOCUMENTS, name="empty")
    assert exp.retrieval_report is None
    assert exp.rag_report is None
    assert exp.ablation_report is None
    assert exp.corpus_stats["chunk_count"] == 2


def test_experiment_summary() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        run_ablation=False,
        run_baselines=False,
    )
    s = exp.summary()
    assert "test-bench" in s or "benchmark" in s
    assert "Documents:" in s


def test_experiment_repr_html() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        run_ablation=False,
        run_baselines=False,
    )
    html = exp._repr_html_()
    assert "<table" in html


def test_experiment_save_and_load() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        retrieval_samples=_RETRIEVAL_SAMPLES,
        run_ablation=False,
        run_baselines=False,
        name="save-test",
    )
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "exp.json")
        exp.save(path)
        assert os.path.exists(path)
        loaded = Experiment.load(path)
        assert loaded.name == "save-test"
        assert loaded.corpus_stats["chunk_count"] == 2
        assert loaded.retrieval_report is not None


def test_experiment_to_json() -> None:
    exp = benchmark(_DOCUMENTS, rag_samples=_RAG_SAMPLES, run_ablation=False, run_baselines=False)
    s = exp.to_json()
    parsed = json.loads(s)
    assert parsed["name"] == "benchmark"
    assert "corpus_stats" in parsed


def test_experiment_to_csv() -> None:
    exp = benchmark(
        _DOCUMENTS,
        rag_samples=_RAG_SAMPLES,
        retrieval_samples=_RETRIEVAL_SAMPLES,
        run_ablation=False,
        run_baselines=False,
    )
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "out.csv")
        exp.to_csv(path)
        assert os.path.exists(path)
        content = open(path, encoding="utf-8").read()
        assert "section" in content  # header row


def test_experiment_to_csv_empty() -> None:
    exp = benchmark(_DOCUMENTS, name="no-samples")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "empty.csv")
        exp.to_csv(path)
        assert os.path.exists(path)
