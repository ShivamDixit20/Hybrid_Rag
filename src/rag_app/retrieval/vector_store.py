"""Persistent ChromaDB vector store wrapper."""

import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_app.config import Settings
from rag_app.retrieval.embeddings import EmbeddingProvider
from rag_app.schemas import DocumentChunk, DocumentSummary, RetrievedChunk

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 128


class VectorStore:
    """Local persistent SQLite-backed ChromaDB store using cosine similarity."""

    def __init__(self, settings: Settings, embeddings: EmbeddingProvider) -> None:
        self.settings = settings
        self.embeddings = embeddings
        persist_dir = settings.persist_path
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": embeddings.model_name,
            },
        )
        logger.info(
            "Connected to ChromaDB collection '%s' at %s (%d chunks)",
            settings.chroma_collection_name,
            persist_dir,
            self._collection.count(),
        )

    def count(self) -> int:
        """Total number of indexed chunks."""
        return self._collection.count()

    def ping(self) -> bool:
        """Verify ChromaDB responds to heartbeat."""
        try:
            self._client.heartbeat()
            return True
        except Exception:
            logger.exception("ChromaDB heartbeat failed")
            return False

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed and upsert chunks in safe batches."""
        if not chunks:
            return
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch = chunks[start : start + UPSERT_BATCH_SIZE]
            texts = [c.text for c in batch]
            vectors = self.embeddings.embed_documents(texts)
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=texts,
                metadatas=[c.metadata for c in batch],
                embeddings=vectors,
            )

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks belonging to a source filename. Returns count deleted."""
        existing = self._collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        return len(ids)

    def get_document_hashes(self) -> dict[str, str]:
        """Return mapping of {source: doc_hash} for idempotent ingestion."""
        data = self._collection.get(include=["metadatas"])
        hashes: dict[str, str] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = meta.get("source")
            doc_hash = meta.get("doc_hash")
            if source and doc_hash and source not in hashes:
                hashes[source] = str(doc_hash)
        return hashes

    def list_documents(self) -> list[DocumentSummary]:
        """Aggregate chunk metadata into per-document summaries."""
        data = self._collection.get(include=["metadatas"])
        grouped: dict[str, dict[str, Any]] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            entry = grouped.setdefault(
                source,
                {
                    "source": source,
                    "chunk_count": 0,
                    "doc_hash": str(meta.get("doc_hash", "")),
                    "file_type": str(meta.get("file_type", "text")),
                    "ingested_at": meta.get("ingested_at"),
                },
            )
            entry["chunk_count"] += 1
        return [DocumentSummary(**grouped[k]) for k in sorted(grouped)]

    def get_all_chunks(self) -> list[DocumentChunk]:
        """Load all indexed chunks (used to construct the in-memory BM25 index)."""
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        return [
            DocumentChunk(id=cid, text=text or "", metadata=meta or {})
            for cid, text, meta in zip(ids, docs, metas)
        ]

    def similarity_search(
        self,
        query: str,
        top_k: int = 12,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense cosine similarity search against ChromaDB."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        query_vec = self.embeddings.embed_query(query)
        where = {"source": source_filter} if source_filter else None

        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank, (cid, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            # Chroma cosine distance is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    id=cid,
                    text=text or "",
                    score=similarity,
                    metadata=meta or {},
                    vector_rank=rank,
                )
            )
        return results
