"""Pydantic data models shared across ingestion, retrieval, generation, and API."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


@dataclass(slots=True)
class LoadedDocument:
    """Raw extracted document unit (e.g., one PDF page or one text file)."""

    text: str
    source: str
    file_path: str
    doc_hash: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DocumentChunk:
    """A single chunk ready for embedding and indexing."""

    id: str
    text: str
    metadata: dict[str, Any]


@dataclass(slots=True)
class RetrievedChunk:
    """A chunk returned by vector, BM25, or hybrid retrieval."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any]
    vector_rank: int | None = None
    bm25_rank: int | None = None


class Citation(BaseModel):
    """Source citation shown alongside generated answers."""

    index: int
    chunk_id: str
    source: str
    page: int | None = None
    section: str | None = None
    score: float
    snippet: str
    vector_rank: int | None = None
    bm25_rank: int | None = None


class LatencyBreakdown(BaseModel):
    """Milliseconds spent in each RAG pipeline stage."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryRequest(BaseModel):
    """Request body for /api/query and /api/query/stream."""

    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_filter: str | None = Field(
        default=None,
        description="Optional exact source filename to restrict retrieval.",
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class QueryResponse(BaseModel):
    """Grounded answer with structured citations and timing telemetry."""

    answer: str
    citations: list[Citation]
    model: str
    grounded: bool
    latency: LatencyBreakdown


class IngestRequest(BaseModel):
    """Request body to ingest a local folder or file."""

    path: str = Field(
        default="data/sample_docs",
        description="Path to a file or directory (relative to project root or absolute).",
    )
    force: bool = Field(
        default=False,
        description="Re-index files even if their content hash is unchanged.",
    )


class IngestFileResult(BaseModel):
    """Result summary for a single ingested file."""

    source: str
    status: str  # "indexed" | "updated" | "skipped" | "failed"
    chunks: int = 0
    detail: str | None = None


class IngestResponse(BaseModel):
    """Summary returned after an ingestion run."""

    files_processed: int
    files_indexed: int
    files_skipped: int
    files_failed: int
    total_chunks_added: int
    results: list[IngestFileResult]


class DocumentSummary(BaseModel):
    """Metadata summary of an indexed source document."""

    source: str
    chunk_count: int
    doc_hash: str
    file_type: str
    ingested_at: str | None = None


class DeleteResponse(BaseModel):
    """Response after deleting an indexed document."""

    source: str
    chunks_deleted: int


class HealthResponse(BaseModel):
    """Liveness response."""

    status: str
    app_name: str
    version: str


class ReadinessResponse(BaseModel):
    """Readiness probe reporting vector store and LLM config status."""

    ready: bool
    vector_store_ok: bool
    indexed_chunks: int
    indexed_documents: int
    groq_key_configured: bool
    groq_model: str
    embedding_provider: str
    embedding_model: str
