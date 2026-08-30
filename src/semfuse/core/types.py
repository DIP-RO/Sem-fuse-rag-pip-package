"""Typed document and result objects for SemFuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from semfuse.core.enums import Language
from semfuse.utils.serializers import html_kv, html_table, to_dict, to_json


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Document:
    """A unit of content to be indexed.

    Attributes:
        text: Original, unmodified text.
        source: Origin of the document (file path, URL, "user", etc.).
        title: Optional human-readable title.
        page: Optional page number (for paginated sources).
        language: Detected language category.
        metadata: Arbitrary user-supplied metadata.
        created_at: Creation timestamp.
        document_id: Stable identifier (set by the client).
    """

    text: str
    source: str = "user"
    title: str | None = None
    page: int | None = None
    language: Language = Language.UNKNOWN
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utcnow)
    document_id: str | None = None


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk of a document that gets embedded and stored.

    Attributes:
        chunk_id: Stable unique identifier for the chunk.
        document_id: Parent document identifier.
        text: Original chunk text.
        normalized_text: Normalized representation used for embedding/search.
        language: Detected language of the chunk.
        source: Inherited from the parent document.
        title: Inherited from the parent document.
        page: Inherited from the parent document.
        metadata: Merged document + chunk metadata.
        chunk_index: Position of this chunk within the parent document.
        content_hash: Hash of the chunk content (for dedup).
    """

    chunk_id: str
    document_id: str
    text: str
    normalized_text: str
    language: Language
    source: str = "user"
    title: str | None = None
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self, indent=indent)


@dataclass(frozen=True)
class SearchResult:
    """A single retrieval result.

    Attributes:
        text: The retrieved chunk text (original).
        score: Similarity/fusion score (higher is better).
        document_id: Parent document id.
        chunk_id: Chunk id.
        metadata: Chunk metadata.
        language: Detected language of the chunk.
        source: Source of the chunk.
        page: Page number if available.
    """

    text: str
    score: float
    document_id: str | None = None
    chunk_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    language: Language = Language.UNKNOWN
    source: str = "user"
    page: int | None = None

    def __repr__(self) -> str:
        preview = self.text if len(self.text) <= 60 else self.text[:57] + "..."
        return f"SearchResult(score={self.score:.4f}, text={preview!r})"

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self, indent=indent)

    def _repr_html_(self) -> str:
        return html_kv([
            ("score", f"{self.score:.4f}"),
            ("text", self.text),
            ("document_id", self.document_id or ""),
            ("chunk_id", self.chunk_id or ""),
            ("language", self.language.value),
            ("source", self.source),
            ("page", self.page if self.page is not None else ""),
        ])


@dataclass(frozen=True)
class IndexInfo:
    """Persisted index metadata used for compatibility checks."""

    embedding_model: str
    embedding_dimension: int
    embedding_version: str
    index_version: str
    metric: str
    created_at: datetime = field(default_factory=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self, indent=indent)


@dataclass(frozen=True)
class CollectionInfo:
    """Information about a collection."""

    name: str
    document_count: int
    chunk_count: int
    language_distribution: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self, indent=indent)

    def _repr_html_(self) -> str:
        lang = ", ".join(f"{k}: {v}" for k, v in sorted(self.language_distribution.items())) or "(none)"
        return html_kv([
            ("name", self.name),
            ("document_count", self.document_count),
            ("chunk_count", self.chunk_count),
            ("language_distribution", lang),
        ])


@dataclass(frozen=True)
class RAGResponse:
    """Answer produced by the RAG pipeline.

    Attributes:
        answer: Generated (or extracted) answer text with ``[n]`` citations.
        model: Identifier of the LLM that produced the answer.
        citations: Retrieved chunks backing the answer; ``[n]`` markers in the
            answer refer to ``citations[n - 1]``.
        prompt: The exact prompt sent to the LLM (empty when nothing was
            retrieved), kept for auditability.
    """

    answer: str
    model: str
    citations: list[SearchResult] = field(default_factory=list)
    prompt: str = ""

    def __repr__(self) -> str:
        preview = self.answer if len(self.answer) <= 60 else self.answer[:57] + "..."
        return f"RAGResponse(answer={preview!r}, citations={len(self.citations)})"

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return to_json(self, indent=indent)

    def _repr_html_(self) -> str:
        rows = [
            {"n": i, "score": f"{c.score:.4f}", "text": c.text, "source": c.source}
            for i, c in enumerate(self.citations, start=1)
        ]
        return html_kv([
            ("answer", self.answer),
            ("model", self.model),
            ("citations", len(self.citations)),
        ]) + ("<h4>Citations</h4>" + html_table(rows) if rows else "")
