"""Research utilities for one-call benchmarking and experiment management.

This subpackage gives researchers a single entry point to run a full
benchmark (retrieval + RAG + ablation + baseline comparison) over a labeled
dataset, export results to JSON/CSV, and save/load experiments for
reproducibility.

Example::

    from semfuse.research import benchmark, Experiment

    exp = benchmark(
        documents=[("capital_bn", "ঢাকা বাংলাদেশের রাজধানী।"), ...],
        rag_samples=[RAGEvalSample(...), ...],
        retrieval_samples=[EvalSample(...), ...],
    )
    print(exp.summary())
    exp.save("results.json")
    exp2 = Experiment.load("results.json")
"""

from __future__ import annotations

from semfuse.research.experiment import Experiment, benchmark

__all__ = ["Experiment", "benchmark"]
