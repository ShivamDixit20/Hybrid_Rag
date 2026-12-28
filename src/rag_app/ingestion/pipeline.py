"""Idempotent document ingestion pipeline with hash-based deduplication."""

import logging
from collections.abc import Callable
from pathlib import Path

from rag_app.config import Settings
from rag_app.ingestion.chunker import chunk_documents
from rag_app.ingestion.loaders import compute_file_hash, discover_files, load_file
from rag_app.retrieval.vector_store import VectorStore
from rag_app.schemas import IngestFileResult, IngestResponse

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Loads, chunks, deduplicates, and upserts documents into the vector store."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.on_change = on_change

    def ingest_path(self, target: Path, force: bool = False) -> IngestResponse:
        """Ingest a file or recursively ingest all supported files in a directory."""
        files = discover_files(target)
        existing_hashes = self.vector_store.get_document_hashes()

        results: list[IngestFileResult] = []
        files_indexed = 0
        files_skipped = 0
        files_failed = 0
        total_chunks_added = 0
        store_mutated = False

        for file_path in files:
            source = file_path.name
            try:
                new_hash = compute_file_hash(file_path)
                old_hash = existing_hashes.get(source)

                if not force and old_hash == new_hash:
                    files_skipped += 1
                    results.append(
                        IngestFileResult(
                            source=source,
                            status="skipped",
                            detail="Unchanged (SHA-256 match)",
                        )
                    )
                    continue

                docs = load_file(file_path)
                if not docs:
                    files_skipped += 1
                    results.append(
                        IngestFileResult(
                            source=source,
                            status="skipped",
                            detail="No extractable text",
                        )
                    )
                    continue

                chunks = chunk_documents(
                    docs,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )

                # Remove previous version's chunks to prevent stale data
                is_update = old_hash is not None
                if is_update:
                    self.vector_store.delete_by_source(source)

                self.vector_store.upsert_chunks(chunks)
                store_mutated = True
                files_indexed += 1
                total_chunks_added += len(chunks)

                status = "updated" if is_update else "indexed"
                logger.info(
                    "Ingested %s (%s): %d chunks",
                    source,
                    status,
                    len(chunks),
                    extra={"event": "ingest_file", "chunk_count": len(chunks)},
                )
                results.append(
                    IngestFileResult(
                        source=source,
                        status=status,
                        chunks=len(chunks),
                    )
                )
            except Exception as exc:
                files_failed += 1
                logger.exception("Failed to ingest %s", file_path)
                results.append(
                    IngestFileResult(
                        source=source,
                        status="failed",
                        detail=str(exc),
                    )
                )

        if store_mutated and self.on_change:
            self.on_change()

        return IngestResponse(
            files_processed=len(files),
            files_indexed=files_indexed,
            files_skipped=files_skipped,
            files_failed=files_failed,
            total_chunks_added=total_chunks_added,
            results=results,
        )
