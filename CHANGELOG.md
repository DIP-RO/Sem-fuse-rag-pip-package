# Changelog

All notable changes to SemFuse are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [0.10.3] — 2026-12-29

### Fixed — Python 3.10 compatibility

- Replaced the Python 3.11-only `datetime.UTC` constant in
  `semfuse package-stats` with the supported `timezone.utc` API.

## [0.10.2] — 2026-12-29

### Added — Package statistics CLI

- Added `semfuse package-stats` for current PyPI release and download data.
- Reports daily, weekly, monthly, and available 180-day download totals.
- Links to Pepy for the estimated lifetime download count because PyPI does
  not publish an official all-time total.

## [0.10.1] — 2026-12-29

### Documentation and release metadata

- Added live monthly and lifetime PyPI download badges and package statistics
  documentation to the README.

## [0.10.0] — 2026-08-30

### Added — Researcher & developer experience enrichment

Major usability upgrade focused on less code, better inspection, and
stronger research workflows. Zero new dependencies (numpy-only core).

#### New subpackages

- **`semfuse.research`** — one-call benchmark and experiment management:
  - `benchmark()` runs retrieval + RAG + ablation + baselines in one call
  - `Experiment` object with `save()`, `load()`, `to_csv()`, `summary()`,
    `_repr_html_()` for reproducible research

- **`semfuse.ingest`** — structured data ingestion (stdlib only):
  - `add_jsonl()` — index from JSONL files
  - `add_csv()` — index from CSV files

#### New SemFuse client methods

- Context manager: `with SemFuse() as db:` (auto-persists on exit)
- `search_many()` — batch search for evaluation loops
- `stats()` — corpus statistics (chunk/doc counts, language distribution,
  avg/min/max chunk lengths, unique content hashes)
- `find_similar()` — find chunks similar to any text
- `find_duplicates()` — near-duplicate chunk pairs via cosine similarity
- `expand_query()` — query expansion from top retrieved passages
- `get_chunk()`, `get_document()`, `document_ids()`, `iter_chunks()`
- `remove_document()`, `update_metadata()`
- `add_records()` — index dict records with auto metadata extraction

#### Serialization & rich display

- `to_dict()` / `to_json()` on `SearchResult`, `RAGResponse`,
  `CollectionInfo`, `DocumentChunk`, and all evaluation reports
- `_repr_html_()` for Jupyter notebooks (HTML tables)
- `save()` / `to_csv()` on ablation/baseline reports

#### CLI expansion (6 new subcommands)

- `semfuse stats` — corpus statistics
- `semfuse similar` — find similar chunks
- `semfuse dedup` — near-duplicate detection
- `semfuse inspect` — document/chunk inspection
- `semfuse eval` — retrieval evaluation from JSONL
- `semfuse benchmark` — full benchmark from JSON dataset

#### Cross-platform robustness

- All file I/O uses explicit `encoding="utf-8"` (Windows-safe)
- Python 3.10–3.14 tested in CI
- 378 tests (68 new), ruff clean, mypy clean

## [0.9.0] — 2026-08-22

### Added — RAG evaluation framework for academic benchmarking

New evaluation modules for research collaboration:

- **`rag_metrics.py`** — 4 RAG-specific metrics:
  - Answer accuracy (substring / token / exact modes, Bangla-aware)
  - Faithfulness (token overlap with stopword removal, same algorithm as SLM grounding)
  - Citation accuracy (do `[n]` markers point to supporting passages?)
  - Refusal accuracy (does the system correctly refuse when no context?)

- **`rag_runner.py`** — `RAGEvaluator` runs `db.ask()` and scores responses
  with both retrieval metrics (Hit@K, NDCG@K, MRR) and RAG metrics

- **`ablation.py`** — `AblationRunner` toggles features on/off:
  - Reranker (None / lexical / cross-encoder)
  - Search mode (auto / semantic / keyword / hybrid)
  - Fusion method (weighted / RRF)
  - Semantic/keyword weights (0.1–0.9)
  - RAG confidence threshold (0.0–1.0)
  - 11 default ablation configs included

- **`baselines.py`** — `BaselineRunner` compares approaches:
  - SemFuse template (extractive, offline)
  - SemFuse SLM (generative, with grounding)
  - Raw SLM (no retrieval — tests model's Bangla knowledge)

- **`examples/benchmarking.py`** — ready-to-run script for paper tables

### Added — RAG confidence threshold

New `rag_confidence_threshold` config option (0.0–1.0, default 0.0):
when the best retrieved score is below the threshold, the RAG pipeline
refuses instead of answering from a weak match.

Benchmark impact (hashing provider, 7 queries):
- Without threshold: answer_accuracy=0.714, refusal_accuracy=0.857
- With threshold=0.75: answer_accuracy=0.857, refusal_accuracy=0.857

This fixes the key failure case where semantic search always finds a fuzzy
match and answers from irrelevant documents instead of refusing.

### Added — Benchmark results in README

Real benchmark results from runnable evaluations:
- Retrieval: Hit@1=0.833, MRR=0.875, NDCG@5=0.905
- RAG: answer_accuracy=0.714, faithfulness=1.000, citation_accuracy=1.000
- Ablation: 11 configs compared with key findings
- Baselines: SemFuse vs raw SLM (0.714 vs 0.000 answer accuracy)

### Changed

- Development status: Alpha → Beta
- 310 tests (up from 272)
- 19 PyPI keywords (up from 8)

---

## [0.8.0] — 2026-08-22

### Improved — CPU performance (no GPU needed)

Major optimization of the hashing embedding provider and vector store:

| Operation | Before | After | Speedup |
|-----------|--------|-------|---------|
| Add 500 docs | 8,603 ms | 22 ms | **390x** |
| Semantic search | 9.6 ms | 0.04 ms | **240x** |
| Hybrid search | 10.9 ms | 0.2 ms | **55x** |

Optimizations:
- **zlib.crc32 instead of hashlib.md5** for n-gram hashing (~10x faster per hash)
- **Preallocated matrix** in `embed_documents` (no `np.vstack` loop overhead)
- **Cached norms** in vector store — `np.linalg.norm(matrix)` computed once,
  invalidated on add/load/clear, not recomputed every search
- **In-place embedding** — `_embed_one_into` fills preallocated arrays

### Fixed — Bangla text display in CLI

The CLI output `ঢক বলদশর রজধন।` (missing vowel signs) was caused by terminal
encoding, not data corruption. The stored text is always correct UTF-8.

Fix: `_ensure_utf8_stdout()` in the CLI reconfigures stdout/stderr to UTF-8
on startup. This fixes Bangla rendering on:
- Windows (cp1252 default)
- Older Linux terminals (LATIN-1 default)
- Any environment where the terminal encoding is not UTF-8

### Improved — Docker cross-platform compatibility

- `PYTHONUTF8=1` + `PYTHONIOENCODING=utf-8` + `LANG=C.UTF-8` env vars
  ensure Bangla renders correctly on all platforms (Linux, Windows containers)
- `git` added to apt deps (needed by some pip source installs)
- Comments clarify the multi-arch build (amd64 + arm64)

### Tests: 272 total (all passing)

- ruff clean, mypy clean (60 source files)
- CI green on Python 3.10–3.13

## [0.7.0] — 2026-08-22

### Changed — SLM backend: llama-cpp-python instead of torch (~450 MB, not ~2.5 GB)

The `semfuse[slm]` extra now installs `llama-cpp-python` (~50 MB library)
instead of `transformers` + `torch` (~2.5 GB). The SLM provider auto-detects
the available backend:

1. **llama-cpp-python** (preferred) → GGUF quantized model (~400 MB on disk)
2. **transformers + torch** (fallback) → HuggingFace model (~2.5 GB)
   - Available via `pip install semfuse[slm-torch]`

The default model is Qwen2.5-0.5B-Instruct in Q4_K_M GGUF quantization.
Total SLM footprint: **~450 MB** (vs ~2.5 GB with torch). No CUDA, no GPU.

### Fixed — Banglish answer extraction

- "Bangladesh er capital ki?" now correctly extracts "Dhaka" instead of
  "Bangladesh" from Banglish passages like "Bangladesh er rajdhani Dhaka."
- Added Banglish-specific regex patterns: "X er rajdhani Y" and
  "X-er rajdhani Y" where Y is the answer.
- Bangla-script check ensures the first-token heuristic only applies to
  Bangla passages, not Banglish ones.

### Fixed — top_k=0 validation

- `search(query, top_k=0)` now raises `ConfigurationError` instead of
  silently returning empty results.

### Improved — RAG pipeline error handling

- `RAGPipeline.ask()` now has extractive fallback: if the SLM or OpenAI
  provider crashes or returns empty, the pipeline falls back to the
  extractive template provider.
- "No context" responses are language-aware (Bangla for Bangla questions).

### Improved — Docker cross-device compatibility

- Dockerfile no longer installs torch — uses `llama-cpp-python` instead.
- Multi-arch build: `linux/amd64` + `linux/arm64` (Apple Silicon, Graviton).
- Build stage uses `--platform=$BUILDPLATFORM` for cross-compilation.
- Image size dramatically reduced (no torch/CUDA packages).

### Tests: 272 total (up from 258)

- 14 new edge-case and integration tests:
  - Banglish answer extraction correctness (2 tests)
  - top_k=0 validation, empty query/question/text handling (5 tests)
  - No-context refusal (English + Bangla) (2 tests)
  - Dedup, persist/reload, clear, mixed-language, Unicode edge cases (5 tests)
- All passing, ruff clean, mypy clean (60 source files).
- Fresh-install tested in isolated venv — all features work with only numpy.

## [0.6.0] — 2026-08-22

### Changed — Lightweight by default (sentence-transformers now optional)

- `sentence-transformers` moved from required to optional (`semfuse[embeddings]`).
- Core `pip install semfuse` now pulls only `numpy` (~50 MB, not ~2 GB torch).
- `SemFuseConfig` auto-detects: if `sentence-transformers` is not installed,
  falls back to the zero-dependency hashing provider automatically.
- **Package wheel: 83 KB** (down from requiring ~2 GB torch).
- **Import time: ~40 ms** (down from ~95 ms), numpy deferred to first
  `SemFuse()` call. No heavy modules loaded at import time.
- Lazy imports in `embeddings/factory.py` and `core/client.py` — numpy,
  sentence-transformers, torch, and transformers are NOT loaded until
  a `SemFuse` instance is created.
- `embeddings/base.py` and `vectorstores/base.py` use `TYPE_CHECKING`
  for numpy type hints (no runtime numpy import).

### Added — Mermaid architecture diagrams

- README now has three mermaid diagrams:
  1. **Full architecture** — all layers from language to RAG
  2. **Banglish processing pipeline** — detect → dictionary → phonetic
  3. **RAG answer generation pipeline** — retrieve → generate → ground → cite
- `docs/architecture.md` updated with mermaid flow graph + sequence diagram
  showing query-to-answer data flow.

### Improved — Robust Bangla error handling

- `RAGPipeline.ask()` now has **extractive fallback**: if the SLM or OpenAI
  provider crashes or returns empty, the pipeline falls back to the
  extractive template provider — the user always gets a grounded, cited answer.
- "No context" responses are now **language-aware**: Bangla questions get
  Bangla "তথ্য পাওয়া যায়নি" instead of English.
- Template provider expanded with more Bangla question patterns:
  - "who" questions (জন্মগ্রহণ করেন pattern)
  - "how many" (Bangla digits ০-৯ extraction)
  - "how" (by-method extraction)
  - More "where" patterns (located, situated, অবস্থান)
  - English year/month extraction for "when" questions

### Tests: 258 total (unchanged count, all passing)

- All 258 tests pass with the new lightweight dependency structure.
- Ruff clean, mypy clean (60 source files).
- CI green on all Python versions (3.10–3.13).

## [0.5.0] — 2026-08-22

### Improved — SLM provider evidence grounding and citation enforcement

The SLM provider (`llm_provider="slm"`) now post-processes model output
to ensure answers are grounded in retrieved evidence with proper citations:

- **Citation enforcement**: If the model forgets to cite, `[1]` is appended.
- **Grounding validation**: The answer is checked for token overlap with
  evidence passages. If the model hallucinates (no overlap), the provider
  falls back to the extractive template provider — no fabricated answers.
- **Refusal detection**: Honest refusals ("I could not find...", "জানি না")
  are detected and passed through as-is.
- **Verbose trimming**: Small models often repeat or ramble. Output is
  trimmed to the first 3 sentences or up to the first citation.
- **Optimized generation params**: `max_new_tokens=128`, `temperature=0.1`,
  `repetition_penalty=1.1` — tuned for factual answers from a 0.5B model.

### Improved — RAG prompt construction

- Restructured prompt with explicit "Evidence:" section, numbered passages,
  and step-by-step instructions (find → extract → cite → language-match).
- Short, imperative system instruction (< 300 chars) for small-model
  comprehension.
- `build_system_instruction()` exported for chat-template-based generation.

### Added — Config auto-selection

- `SemFuseConfig` now auto-selects `Qwen/Qwen2.5-0.5B-Instruct` as the
  `llm_model` when `llm_provider="slm"` and the user hasn't overridden it.

### Tests: 258 total (up from 234)

- 24 new tests for SLM grounding logic (citation enforcement, refusal
  detection, grounding validation, verbose trimming, evidence extraction).
- All passing, ruff clean, mypy clean (60 source files).

## [0.4.0] — 2026-08-22

### Added — Local SLM provider (no API key needed)

- `LocalSLMProvider` (`llm_provider="slm"`): uses
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
  (500M params, ~1 GB) for generative RAG answers on CPU — no OpenAI key,
  no network after initial download. Lazy-loaded, model cached locally.
- New `semfuse[slm]` extra: `transformers>=4.40` + `torch>=2.0`.
- Factory now supports three providers: `template` (extractive, default),
  `slm` (local generative), `openai` (optional, external API).
- OpenAI is no longer the primary recommended path — the SLM provider
  makes SemFuse fully self-contained for generative RAG.

### Added — Phonetic transliteration engine

- `semfuse.language.phonetic`: rule-based phonetic Banglish→Bangla
  transliteration that covers **any** romanized token, not just dictionary
  entries. Uses greedy longest-match over consonant/vowel mapping tables
  (Avro Phonetic-style).
- Two-layer transliteration in `BanglishNormalizer`:
  1. **Dictionary layer** — high-confidence curated mappings for common
     words (~250 entries).
  2. **Phonetic fallback** — any unknown token is transliterated by rule,
     giving effectively unlimited coverage without a 1M-entry dictionary.
- English words embedded in Banglish pass through unchanged at both layers.

### Improved — Expanded dictionary

- Curated transliteration dictionary expanded from ~150 to ~250 entries:
  government/politics, education, geography/nature, food/agriculture,
  body/health, time/calendar, social/family, commerce, emotions, common
  verbs, question/function words, and place names.

### Changed

- README updated to feature the SLM provider as the recommended generative
  path; OpenAI reframed as optional.
- `semfuse[all]` extra now includes `transformers` and `torch`.
- Factory error message lists all three supported providers.

## [0.3.0] — 2026-08-22

## [0.3.0] — 2026-08-22

### Fixed — Bangla RAG answer quality

- The extractive `TemplateLLMProvider` now produces **concise extracted
  answers** instead of echoing the full passage. For example,
  `ask("বাংলাদেশের রাজধানী কী?")` returns `"ঢাকা [1]"` instead of the full
  `"ঢাকা বাংলাদেশের রাজধানী। [1]"`.
- Question-aware extraction handles Bangla (`কী`, `কি`, `কোথায়`, `কখন`),
  English (`what`, `where`, `when`, `who`, `how`, `why`), and Banglish
  (`ki`, `kothay`, `kokhon`, `keno`, `kivabe`) question markers.
- Pattern-based answer span extraction: "X is Y" → extract subject or
  predicate based on question type; Bangla genitive `ের` suffix handling;
  date/time extraction for "when" questions.

### Optimized — Vector store

- Replaced O(n²) `np.vstack`-per-add with a **pre-allocated growable buffer**
  (capacity doubles when exhausted). `add` / `add_many` are now amortized
  O(1) per chunk.
- Search uses `np.argpartition` (O(n) average) for top-k selection instead
  of full `np.argsort` (O(n log n)). Only the k candidates are sorted.
- `add_many` now does within-batch deduplication (not just against existing
  chunks), so adding duplicate texts in a single batch is correctly deduped.
- `delete` uses index shifting instead of rebuilding the entire matrix.

### Optimized — BM25 keyword retrieval

- Replaced full-corpus scan with an **inverted index** (`term → list of
  (doc_idx, tf)` postings). Scoring now only touches documents that contain
  at least one query term — O(sum of postings list lengths) instead of
  O(n × |query_terms|).

### Fixed — Hybrid fusion score normalization

- Weighted fusion now **min-max normalizes each retriever's scores** before
  applying weights. This fixes the issue where semantic scores (cosine,
  typically 0.5–1.0) and keyword scores (BM25 normalized, 0.0–1.0) had
  different distributions, causing one retriever to dominate the fusion.

### Improved — Banglish lexicon

- Expanded the marker lexicon from ~100 to ~180 words: added common verbs
  (`dekbo`, `pabo`, `bujhi`, `parbo`, `thakbe`), nouns (`shikkha`,
  `bidyaloy`, `sorkar`, `shastho`, `krishi`), places (`dhaka`,
  `chittagong`, `sylhet`, `coxsbazar`), numbers (`ek` through `dosh`),
  and more function words.
- Expanded transliteration dictionary from ~60 to ~150 entries, including
  all new markers plus place names, common nouns, and question words.
- Added Banglish question markers to the RAG template provider for
  Banglish-aware answer extraction.

### Added — Real-world test suite

- 15-document real-world corpus spanning Bangla, English, and mixed text
  across geography, education, history, culture, economy, and health topics.
- 10 cross-language retrieval tests (Bangla→Bangla, English→English,
  Banglish→Bangla, mixed).
- 6 RAG answer quality tests verifying concise extracted answers.
- Search mode correctness tests (semantic, keyword, hybrid).
- Reranking, metadata filtering, and explain diagnostics tests.
- Edge case tests: empty index, Unicode (ZWJ/ZWNJ/BOM), long documents,
  vector store buffer growth, delete compaction, persist/reload, score
  properties, top_k limits.
- Total: **215 tests** (up from 153), all passing.

## [0.2.0] — 2026-08-21

### Added — Phase 2 (Language & Banglish normalization)

- Banglish detection: Latin-only text with romanized-Bangla marker words is
  classified as `Language.BANGLISH` (curated marker lexicon; proper nouns and
  English-common words excluded to avoid misclassifying English).
- `BanglishNormalizer`: spelling-variant folding (`achhe → ache`,
  `valo → bhalo`), elongation collapse (`kiii → ki`), and token
  transliteration to Bangla script (`rajdhani → রাজধানী`).
- Language-aware `normalize_for_search`: Banglish queries and chunks are
  transliterated before embedding/keyword matching, bridging Banglish→Bangla
  retrieval in both semantic and lexical space.
- Zero-width character stripping (ZWJ/ZWNJ/BOM) in `normalize_text`.
- `LanguageDetector` / `TextNormalizer` protocols; `docs/banglish.md`.

### Added — Phase 3 (Document ingestion)

- `RecursiveCharacterChunker`: paragraph → line → sentence (incl. Bangla dari
  `।`) → word splitting with configurable size/overlap; `TextChunker` protocol.
- Loaders: `TextLoader` (.txt/.md), `PdfLoader` (pypdf, one document per
  page), `DocxLoader` (python-docx); `DocumentLoader` protocol and
  extension-dispatch factory with actionable install hints.
- Client APIs: `add_file(...)` and `add_directory(...)`; long texts now chunk
  recursively with per-chunk language detection and content-hash dedup.

### Added — Phase 4 (Keyword & hybrid retrieval)

- `KeywordRetriever`: BM25 (Okapi) over normalized chunk text with a
  Bangla-aware tokenizer; scores max-normalized to [0, 1].
- `fuse_results`: weighted score fusion and reciprocal rank fusion (RRF).
- `HybridRetriever`: semantic + keyword, fused (default weights 0.7/0.3).
- Search modes are now real: `semantic`, `keyword`, `hybrid`; `auto` resolves
  to hybrid. Config: `fusion_method`, `semantic_weight`, `keyword_weight`.
- Collections: `list_collections()`; `VectorStore.chunks()` accessor.

### Added — Phase 5 (Reranking)

- `Reranker` protocol; `LexicalReranker` (deterministic, offline, Dice
  overlap blended with retrieval score) and `CrossEncoderReranker`
  (multilingual mMARCO cross-encoder, lazy-loaded).
- Config: `reranker`, `reranker_model`, `rerank_candidates`; per-call
  `search(..., rerank=True/False)` override.

### Added — Phase 6 (RAG)

- `LLMProvider` protocol; `TemplateLLMProvider` (extractive, offline,
  zero-config default) and `OpenAILLMProvider` (`semfuse[rag]`).
- `RAGPipeline` and `db.ask(question)`: retrieve → numbered-citation prompt →
  generate; returns typed `RAGResponse` (answer, model, citations, prompt).
- Config: `llm_provider`, `llm_model`, `llm_options`.

### Added — Phase 7 (Evaluation)

- Metrics: `recall_at_k`, `hit_at_k`, `mrr`, `ndcg_at_k`.
- `RetrievalEvaluator` + `EvalSample` → `EvaluationReport` with aggregate and
  per-query numbers.
- Built-in Banglish benchmark (`banglish_benchmark()`): Bangla corpus with
  labeled Banglish queries; scores hit@3 ≥ 0.8 even under the offline hashing
  provider, demonstrating the normalization gain.

### Added — Phase 8 (Production quality)

- CLI subcommands: `index` (files/dirs/inline text), `search`
  (`--mode/--top-k/--json`), `ask`; provider/model/storage/collection flags.
- GitHub Actions CI: ruff + mypy + offline pytest matrix (3.10–3.13).
- Docker support: multi-stage `Dockerfile` (CPU-only torch, ≈1.8 GB) with a
  single `/data` volume for both the index and the model cache; `.dockerignore`.
- Release pipeline (`release.yml`): pushing a `v*` tag builds distributions,
  creates a GitHub Release with artifacts and notes, pushes the image to GHCR,
  and publishes to PyPI (via Trusted Publishing, once configured).
- Examples: `ingestion.py`, `hybrid_and_rerank.py`, `rag.py`.
- Docs: `docs/banglish.md`, refreshed architecture docs, ADR-0007..0009.

### Changed

- `db.info()` / `db.explain()` now report search mode, fusion method,
  reranker, and LLM provider; `explain` shows the transliterated query.
- BM25/keyword tokenizer keeps Bangla words whole (Python's `\w` drops
  combining vowel signs).

## [0.1.0]

### Added — Phase 1 (Core foundation)

- `SemFuse` public client with zero-config initialization.
- `SemFuseConfig` with validated, overridable configuration.
- `EmbeddingProvider` protocol and two implementations:
  - `LocalEmbeddingProvider` (sentence-transformers, lazy-loaded, reused).
  - `HashingEmbeddingProvider` (deterministic, offline, for tests).
- `VectorStore` protocol and `LocalVectorStore` (numpy + JSON persistence).
- `SemanticRetriever` and `Retriever` protocol.
- Typed document model: `Document`, `DocumentChunk`, `SearchResult`,
  `IndexInfo`, `CollectionInfo`.
- Enums: `Language`, `SearchMode`, `SimilarityMetric`, `FusionMethod`.
- Custom exceptions with actionable messages, including `IndexVersionError`
  for embedding model/dimension mismatches.
- Language detection (`detect_language`) and non-destructive text
  normalization (`normalize_text`).
- Content-hash deduplication of chunks.
- Metadata filtering on search.
- `db.info()` and `db.explain()` diagnostic APIs.
- Minimal CLI (`semfuse info`).
- Architecture documentation and decision log.
- Unit, persistence, language, and integration test suites.
