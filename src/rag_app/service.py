"""End-to-end RAG orchestration service tying ingestion, hybrid retrieval, and Groq LLM."""

import logging
import time
from collections.abc import Iterator
from pathlib import Path

from rag_app.config import Settings, get_settings
from rag_app.generation.llm import GroqLLMClient
from rag_app.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_app.ingestion.pipeline import IngestionPipeline
from rag_app.retrieval.embeddings import build_embedding_provider
from rag_app.retrieval.hybrid import HybridRetriever
from rag_app.retrieval.vector_store import VectorStore
from rag_app.schemas import (
    Citation,
    DeleteResponse,
    DocumentSummary,
    IngestResponse,
    LatencyBreakdown,
    QueryResponse,
    ReadinessResponse,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = (
    "I couldn't find any relevant information in the indexed documents to answer that. "
    "Try uploading or ingesting documents related to your question."
)


def _to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk.text.strip()
        if len(snippet) > 320:
            snippet = snippet[:317].rstrip() + "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.id,
                source=str(chunk.metadata.get("source", "unknown")),
                page=chunk.metadata.get("page"),
                section=chunk.metadata.get("section"),
                score=chunk.score,
                snippet=snippet,
                vector_rank=chunk.vector_rank,
                bm25_rank=chunk.bm25_rank,
            )
        )
    return citations


class RAGService:
    """High-level facade used by both the FastAPI server and the CLI."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: VectorStore | None = None,
        llm_client: GroqLLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if vector_store is None:
            embeddings = build_embedding_provider(self.settings)
            self.vector_store = VectorStore(self.settings, embeddings)
        else:
            self.vector_store = vector_store

        self.retriever = HybridRetriever(self.settings, self.vector_store)
        self.ingestion = IngestionPipeline(
            settings=self.settings,
            vector_store=self.vector_store,
            on_change=self.retriever.refresh_bm25,
        )
        self.llm = llm_client or GroqLLMClient(self.settings)

    def readiness(self) -> ReadinessResponse:
        store_ok = self.vector_store.ping()
        docs = self.vector_store.list_documents() if store_ok else []
        chunks = self.vector_store.count() if store_ok else 0
        key_ok = self.settings.has_valid_groq_key
        return ReadinessResponse(
            ready=store_ok and key_ok,
            vector_store_ok=store_ok,
            indexed_chunks=chunks,
            indexed_documents=len(docs),
            groq_key_configured=key_ok,
            groq_model=self.settings.groq_model,
            embedding_provider=self.settings.embedding_provider,
            embedding_model=self.vector_store.embeddings.model_name,
        )

    def ingest_path(self, path: str | Path, force: bool = False) -> IngestResponse:
        raw = Path(path)
        target = self.settings.resolve_path(raw)
        return self.ingestion.ingest_path(target, force=force)

    def ensure_sample_docs_loaded(self) -> IngestResponse | None:
        """Auto-ingest sample documents when enabled and the vector store is empty."""
        if not self.settings.auto_ingest_sample_docs:
            return None
        if self.vector_store.count() > 0:
            return None
        sample_dir = self.settings.sample_docs_path
        if not sample_dir.exists():
            logger.warning("Sample docs directory not found: %s", sample_dir)
            return None
        logger.info("Vector store is empty — auto-ingesting sample docs from %s", sample_dir)
        return self.ingestion.ingest_path(sample_dir, force=False)

    def list_documents(self) -> list[DocumentSummary]:
        return self.vector_store.list_documents()

    def delete_document(self, source: str) -> DeleteResponse:
        deleted = self.vector_store.delete_by_source(source)
        if deleted > 0:
            self.retriever.refresh_bm25()
        return DeleteResponse(source=source, chunks_deleted=deleted)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(
            query=question,
            top_k=top_k,
            source_filter=source_filter,
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        temperature: float | None = None,
    ) -> QueryResponse:
        t0 = time.perf_counter()
        chunks = self.retrieve(question, top_k=top_k, source_filter=source_filter)
        t_retrieval = time.perf_counter()
        citations = _to_citations(chunks)

        if not chunks:
            total_ms = round((t_retrieval - t0) * 1000, 2)
            return QueryResponse(
                answer=NO_CONTEXT_ANSWER,
                citations=[],
                model=self.llm.model,
                grounded=False,
                latency=LatencyBreakdown(
                    retrieval_ms=total_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
            )

        user_prompt = build_user_prompt(question, chunks)
        answer = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        t_end = time.perf_counter()

        retrieval_ms = round((t_retrieval - t0) * 1000, 2)
        generation_ms = round((t_end - t_retrieval) * 1000, 2)
        total_ms = round((t_end - t0) * 1000, 2)
        logger.info(
            "Answered query (chunks=%d, retrieval=%.1fms, gen=%.1fms)",
            len(chunks),
            retrieval_ms,
            generation_ms,
            extra={
                "event": "rag_query",
                "chunk_count": len(chunks),
                "latency_ms": total_ms,
                "model": self.llm.model,
            },
        )
        return QueryResponse(
            answer=answer,
            citations=citations,
            model=self.llm.model,
            grounded=True,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
            ),
        )

    def stream_query(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        temperature: float | None = None,
    ) -> tuple[list[Citation], float, Iterator[str]]:
        """Retrieve context immediately and return a token iterator for SSE streaming."""
        t0 = time.perf_counter()
        chunks = self.retrieve(question, top_k=top_k, source_filter=source_filter)
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
        citations = _to_citations(chunks)

        if not chunks:
            def _empty() -> Iterator[str]:
                yield NO_CONTEXT_ANSWER
            return [], retrieval_ms, _empty()

        user_prompt = build_user_prompt(question, chunks)
        token_stream = self.llm.stream(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        return citations, retrieval_ms, token_stream
