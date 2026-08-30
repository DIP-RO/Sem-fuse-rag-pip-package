"""One-call benchmark experiment and experiment save/load.

Wraps the existing evaluation, ablation, and baseline runners into a single
``Experiment`` object so a researcher can run a complete benchmark with one
call, inspect results in a notebook, and persist everything for a paper.

The experiment captures:
  * Retrieval metrics (Recall@K, Hit@K, NDCG@K, MRR)
  * RAG metrics (answer accuracy, faithfulness, citation accuracy, refusal)
  * Ablation results (feature contribution analysis)
  * Baseline comparison (SemFuse vs raw LLM)
  * Corpus statistics
  * The full configuration used (for reproducibility)
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from semfuse import SemFuse, SemFuseConfig
from semfuse.core.enums import SearchMode
from semfuse.evaluation.ablation import AblationRunner, default_ablation_configs
from semfuse.evaluation.baselines import BaselineRunner
from semfuse.evaluation.rag_runner import RAGEvalSample, RAGEvaluator
from semfuse.evaluation.runner import EvalSample, RetrievalEvaluator
from semfuse.utils.serializers import html_kv, html_table, save_json


@dataclass
class Experiment:
    """A complete benchmark experiment with all results.

    Attributes:
        name: Human-readable experiment name.
        config: The SemFuseConfig used (for reproducibility).
        corpus_stats: Statistics about the indexed corpus.
        retrieval_report: Retrieval metrics (or None if not run).
        rag_report: RAG metrics (or None if not run).
        ablation_report: Ablation results (or None if not run).
        baseline_report: Baseline comparison (or None if not run).
        documents: The (document_id, text) pairs indexed.
    """

    name: str
    config: dict[str, Any]
    corpus_stats: dict[str, Any]
    retrieval_report: dict[str, Any] | None = None
    rag_report: dict[str, Any] | None = None
    ablation_report: dict[str, Any] | None = None
    baseline_report: dict[str, Any] | None = None
    documents: list[tuple[str, str]] = field(default_factory=list)

    # ------------------------------------------------------------------ summary
    def summary(self) -> str:
        """Human-readable one-line-per-section summary."""
        lines = [f"Experiment: {self.name}", "=" * 60]
        lines.append(f"Documents: {len(self.documents)}")
        if self.corpus_stats:
            lines.append(
                f"Corpus: {self.corpus_stats.get('chunk_count', 0)} chunks, "
                f"{self.corpus_stats.get('document_count', 0)} docs, "
                f"langs={self.corpus_stats.get('language_distribution', {})}"
            )
        if self.retrieval_report:
            m = self.retrieval_report.get("metrics", {})
            lines.append("Retrieval: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(m.items())))
        if self.rag_report:
            m = self.rag_report.get("metrics", {})
            lines.append("RAG: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(m.items())))
        if self.ablation_report:
            n = len(self.ablation_report.get("experiments", []))
            lines.append(f"Ablation: {n} experiments run")
        if self.baseline_report:
            n = len(self.baseline_report.get("baselines", []))
            lines.append(f"Baselines: {n} approaches compared")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        sections = [html_kv([("name", self.name), ("documents", len(self.documents))])]
        if self.retrieval_report:
            rows = [{"metric": k, "value": f"{v:.4f}"} for k, v in sorted(self.retrieval_report["metrics"].items())]
            sections.append("<h4>Retrieval Metrics</h4>" + html_table(rows))
        if self.rag_report:
            rows = [{"metric": k, "value": f"{v:.4f}"} for k, v in sorted(self.rag_report["metrics"].items())]
            sections.append("<h4>RAG Metrics</h4>" + html_table(rows))
        return "".join(sections)

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": self.config,
            "corpus_stats": self.corpus_stats,
            "retrieval_report": self.retrieval_report,
            "rag_report": self.rag_report,
            "ablation_report": self.ablation_report,
            "baseline_report": self.baseline_report,
            "documents": self.documents,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> Experiment:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            config=data["config"],
            corpus_stats=data["corpus_stats"],
            retrieval_report=data.get("retrieval_report"),
            rag_report=data.get("rag_report"),
            ablation_report=data.get("ablation_report"),
            baseline_report=data.get("baseline_report"),
            documents=[tuple(d) for d in data.get("documents", [])],
        )

    def to_csv(self, path: str | Path) -> None:
        """Export per-query results to CSV (retrieval + RAG rows combined)."""
        import csv

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        if self.rag_report:
            for row in self.rag_report.get("per_query", []):
                rows.append({"section": "rag", **row})
        if self.retrieval_report:
            for row in self.retrieval_report.get("per_query", []):
                rows.append({"section": "retrieval", **row})
        if not rows:
            p.write_text("")
            return
        all_keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------------
# One-call benchmark
# ---------------------------------------------------------------------------


def benchmark(
    documents: list[tuple[str, str]],
    *,
    rag_samples: list[RAGEvalSample] | None = None,
    retrieval_samples: list[EvalSample] | None = None,
    name: str = "benchmark",
    embedding_provider: str = "hashing",
    embedding_dimension: int = 256,
    run_ablation: bool = True,
    run_baselines: bool = True,
    k_values: tuple[int, ...] = (1, 3, 5),
) -> Experiment:
    """Run a complete benchmark in one call.

    Args:
        documents: List of (document_id, text) pairs to index.
        rag_samples: Labeled RAG questions (for answer-quality metrics).
        retrieval_samples: Labeled retrieval queries (for ranking metrics).
        name: Experiment name.
        embedding_provider: "hashing" (offline) or "local" (sentence-transformers).
        embedding_dimension: Embedding dimension.
        run_ablation: If True, run the ablation suite.
        run_baselines: If True, run the baseline comparison.
        k_values: K values for retrieval metrics.

    Returns:
        An :class:`Experiment` with all results populated.
    """
    with tempfile.TemporaryDirectory() as td:
        cfg = SemFuseConfig(
            embedding_provider=embedding_provider,
            embedding_dimension=embedding_dimension,
            storage_path=td,
            search_mode=SearchMode.HYBRID,
        )
        config_dict = {
            "embedding_provider": embedding_provider,
            "embedding_dimension": embedding_dimension,
            "search_mode": "hybrid",
            "k_values": list(k_values),
        }

        with SemFuse(config=cfg) as db:
            for doc_id, text in documents:
                db.add(text, document_id=doc_id, source=doc_id)
            corpus_stats = db.stats()

        # Re-open for evaluation (the context manager closed it).
        with SemFuse(config=cfg) as db:
            for doc_id, text in documents:
                db.add(text, document_id=doc_id, source=doc_id)

            retrieval_dict: dict[str, Any] | None = None
            rag_dict: dict[str, Any] | None = None

            if retrieval_samples:
                ret_report = RetrievalEvaluator(db).evaluate(retrieval_samples, k_values=k_values)
                retrieval_dict = ret_report.to_dict()

            if rag_samples:
                rag_report = RAGEvaluator(db).evaluate(rag_samples, k_values=k_values)
                rag_dict = rag_report.to_dict()

        ablation_dict: dict[str, Any] | None = None
        if run_ablation and rag_samples:
            abl_runner = AblationRunner(documents, rag_samples, k_values=k_values)
            ablation_report = abl_runner.run_all(default_ablation_configs())
            ablation_dict = ablation_report.to_dict()

        baseline_dict: dict[str, Any] | None = None
        if run_baselines and rag_samples:
            base_runner = BaselineRunner(documents, rag_samples)
            baseline_report = base_runner.run_all()
            baseline_dict = baseline_report.to_dict()

    return Experiment(
        name=name,
        config=config_dict,
        corpus_stats=corpus_stats,
        retrieval_report=retrieval_dict,
        rag_report=rag_dict,
        ablation_report=ablation_dict,
        baseline_report=baseline_dict,
        documents=documents,
    )
