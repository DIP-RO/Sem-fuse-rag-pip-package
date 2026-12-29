"""SemFuse CLI (thin wrapper over the library API).

Subcommands::

    semfuse info
    semfuse index path/to/file.pdf docs/ --text "inline document"
    semfuse search "Bangladesh er capital ki?" --top-k 3 --json
    semfuse ask "bhorti porikkha kokhon?"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from semfuse import SemFuse
from semfuse.utils.logging import get_logger

logger = get_logger(__name__)


def _ensure_utf8_stdout() -> None:
    """Force UTF-8 on stdout/stderr so Bangla/Unicode renders correctly.

    On Windows the default encoding is often cp1252 or similar, which drops
    Bangla vowel signs (া, ে, ী) silently. We reconfigure stdout to UTF-8
    so all Unicode text prints correctly on every platform.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _make_db(args: argparse.Namespace) -> SemFuse:
    from semfuse.core.config import SemFuseConfig

    cfg = SemFuseConfig(storage_path=args.storage, collection=args.collection)
    if args.provider:
        cfg.embedding_provider = args.provider
        # The hashing provider uses 256-dim and model "hashing-ngram"; the
        # local provider uses 384-dim and a sentence-transformers model.
        # Set both explicitly so behavior is identical whether or not
        # sentence-transformers is installed (CI vs local).
        if args.provider == "hashing" and not args.model:
            cfg.embedding_dimension = 256
            cfg.embedding_model = "hashing-ngram"
    if args.model:
        cfg.embedding_model = args.model
    cfg.__post_init__()
    return SemFuse(config=cfg)


def _cmd_info(args: argparse.Namespace) -> int:
    db = _make_db(args)
    print(json.dumps(db.info(), indent=2, ensure_ascii=False))
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    if not args.paths and not args.text:
        print("error: provide at least one path or --text", file=sys.stderr)
        return 2
    db = _make_db(args)
    added = 0
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            added += db.add_directory(p, persist=False)
        else:
            added += db.add_file(p, persist=False)
    for text in args.text or []:
        added += db.add(text, persist=False)
    db.persist()
    print(f"Indexed {added} chunks (collection={args.collection!r}, total={db.count()}).")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    db = _make_db(args)
    results = db.search(args.query, top_k=args.top_k, mode=args.mode)
    if args.json:
        payload = [
            {
                "score": r.score,
                "text": r.text,
                "document_id": r.document_id,
                "chunk_id": r.chunk_id,
                "language": r.language.value,
                "source": r.source,
                "page": r.page,
                "metadata": r.metadata,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if not results:
        print("No results.")
        return 0
    for r in results:
        print(f"{r.score:.4f}  {r.text}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    db = _make_db(args)
    response = db.ask(args.question, top_k=args.top_k)
    print(response.answer)
    if response.citations:
        print("\nSources:")
        for i, citation in enumerate(response.citations, start=1):
            origin = citation.source or "unknown"
            if citation.page is not None:
                origin += f", page {citation.page}"
            preview = citation.text if len(citation.text) <= 80 else citation.text[:77] + "..."
            print(f"  [{i}] ({origin}) {preview}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    db = _make_db(args)
    print(json.dumps(db.stats(), indent=2, ensure_ascii=False))
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    db = _make_db(args)
    results = db.find_similar(args.text, top_k=args.top_k)
    if args.json:
        payload = [
            {"score": r.score, "text": r.text, "document_id": r.document_id, "chunk_id": r.chunk_id}
            for r in results
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if not results:
        print("No similar chunks found.")
        return 0
    for r in results:
        print(f"{r.score:.4f}  {r.text}")
    return 0


def _cmd_dedup(args: argparse.Namespace) -> int:
    db = _make_db(args)
    pairs = db.find_duplicates(threshold=args.threshold)
    if not pairs:
        print("No near-duplicates found.")
        return 0
    print(f"Found {len(pairs)} near-duplicate pair(s) (threshold={args.threshold}):")
    for i, (a, b) in enumerate(pairs, start=1):
        pa = a.text if len(a.text) <= 60 else a.text[:57] + "..."
        pb = b.text if len(b.text) <= 60 else b.text[:57] + "..."
        print(f"  {i}. score={a.score:.4f}")
        print(f"     A: {pa}")
        print(f"     B: {pb}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    db = _make_db(args)
    if args.document_id:
        chunks = db.get_document(args.document_id)
        if not chunks:
            print(f"No chunks found for document_id={args.document_id!r}")
            return 1
        payload = [
            {
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "language": c.language.value,
                "text": c.text,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    # List all document ids.
    doc_ids = db.document_ids()
    print(f"Documents ({len(doc_ids)}):")
    for did in doc_ids:
        n = len(db.get_document(did))
        print(f"  {did}  ({n} chunks)")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """Run a quick retrieval evaluation from a JSONL file of labeled samples."""
    db = _make_db(args)
    from semfuse.evaluation.runner import EvalSample, RetrievalEvaluator

    samples: list[EvalSample] = []
    with open(args.samples, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            import json as _json

            obj = _json.loads(line)
            samples.append(
                EvalSample(
                    query=obj["query"],
                    relevant_document_ids=frozenset(obj["relevant_document_ids"]),
                )
            )
    if not samples:
        print("No samples loaded.")
        return 1
    report = RetrievalEvaluator(db).evaluate(samples, k_values=tuple(args.k_values))
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run a full benchmark from a JSON file of documents + samples."""
    import json as _json

    from semfuse.evaluation.rag_runner import RAGEvalSample
    from semfuse.research import benchmark

    data = _json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    documents = [(d["id"], d["text"]) for d in data["documents"]]
    rag_samples = [
        RAGEvalSample(
            question=s["question"],
            expected_answer=s.get("expected_answer"),
            relevant_document_ids=frozenset(s.get("relevant_document_ids", [])),
            should_refuse=s.get("should_refuse", False),
        )
        for s in data.get("rag_samples", [])
    ]
    exp = benchmark(
        documents,
        rag_samples=rag_samples or None,
        name=args.name,
        run_ablation=args.no_ablation is False,
        run_baselines=args.no_baselines is False,
    )
    print(exp.summary())
    if args.output:
        exp.save(args.output)
        print(f"\nSaved to {args.output}")
    return 0


def _cmd_package_stats(args: argparse.Namespace) -> int:
    from semfuse import __version__
    from semfuse.cli.package_stats import fetch_package_stats

    output = fetch_package_stats(timeout=args.timeout)
    output["installed_version"] = __version__
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semfuse", description="SemFuse CLI")
    parser.add_argument("--storage", default=".semfuse", help="Storage path")
    parser.add_argument("--collection", default="default", help="Collection name")
    parser.add_argument(
        "--provider",
        default=None,
        choices=["local", "hashing"],
        help="Embedding provider (default: local)",
    )
    parser.add_argument("--model", default=None, help="Embedding model name")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show index information")
    p_info.set_defaults(func=_cmd_info)

    p_index = sub.add_parser("index", help="Index files, directories, or inline text")
    p_index.add_argument("paths", nargs="*", help="Files or directories to index")
    p_index.add_argument("--text", action="append", help="Inline text to index (repeatable)")
    p_index.set_defaults(func=_cmd_index)

    p_search = sub.add_parser("search", help="Search the index")
    p_search.add_argument("query", help="Query text (any supported language)")
    p_search.add_argument("--top-k", type=int, default=None, help="Number of results")
    p_search.add_argument(
        "--mode",
        default=None,
        choices=["auto", "semantic", "keyword", "hybrid"],
        help="Search mode (default: auto)",
    )
    p_search.add_argument("--json", action="store_true", help="Emit JSON results")
    p_search.set_defaults(func=_cmd_search)

    p_ask = sub.add_parser("ask", help="Answer a question from the index (RAG)")
    p_ask.add_argument("question", help="Question text")
    p_ask.add_argument("--top-k", type=int, default=None, help="Context passages to retrieve")
    p_ask.set_defaults(func=_cmd_ask)

    p_stats = sub.add_parser("stats", help="Show corpus statistics")
    p_stats.set_defaults(func=_cmd_stats)

    p_similar = sub.add_parser("similar", help="Find chunks similar to a text")
    p_similar.add_argument("text", help="Text to find similar chunks for")
    p_similar.add_argument("--top-k", type=int, default=5, help="Number of results")
    p_similar.add_argument("--json", action="store_true", help="Emit JSON results")
    p_similar.set_defaults(func=_cmd_similar)

    p_dedup = sub.add_parser("dedup", help="Find near-duplicate chunk pairs")
    p_dedup.add_argument(
        "--threshold", type=float, default=0.85, help="Similarity threshold (default: 0.85)"
    )
    p_dedup.set_defaults(func=_cmd_dedup)

    p_inspect = sub.add_parser("inspect", help="Inspect documents and chunks")
    p_inspect.add_argument(
        "--document-id", default=None, help="Show chunks for a specific document id"
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    p_eval = sub.add_parser("eval", help="Run retrieval evaluation from a JSONL samples file")
    p_eval.add_argument("samples", help="JSONL file with {query, relevant_document_ids} per line")
    p_eval.add_argument(
        "--k-values", type=int, nargs="+", default=[1, 5], help="K values for metrics"
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_bench = sub.add_parser("benchmark", help="Run a full benchmark from a JSON dataset file")
    p_bench.add_argument("dataset", help="JSON file with 'documents' and 'rag_samples' arrays")
    p_bench.add_argument("--name", default="cli-benchmark", help="Experiment name")
    p_bench.add_argument("--output", default=None, help="Save results to this JSON path")
    p_bench.add_argument("--no-ablation", action="store_true", help="Skip ablation experiments")
    p_bench.add_argument("--no-baselines", action="store_true", help="Skip baseline comparison")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_package_stats = sub.add_parser(
        "package-stats",
        help="Show PyPI release and download statistics",
    )
    p_package_stats.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Network timeout in seconds per request (default: 5)",
    )
    p_package_stats.set_defaults(func=_cmd_package_stats)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001 - CLI top-level boundary
        logger.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
