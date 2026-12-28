"""Lightweight BM25 lexical retriever complementing dense vector search."""

import re
import threading

from rank_bm25 import BM25Okapi

from rag_app.schemas import DocumentChunk, RetrievedChunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-.]*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that preserves codes like ERR-401 or v2.1."""
    return [tok.lower().strip("._-") for tok in TOKEN_RE.findall(text) if tok.strip("._-")]


class BM25Index:
    """Thread-safe in-memory BM25Okapi index synced with ChromaDB chunks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None

    def rebuild(self, chunks: list[DocumentChunk]) -> None:
        """Rebuild the BM25 index from the complete list of DocumentChunks."""
        with self._lock:
            self._chunks = list(chunks)
            if not self._chunks:
                self._bm25 = None
                return
            tokenized = [tokenize(c.text) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        top_k: int = 12,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k keyword-matched chunks sorted by BM25 score."""
        with self._lock:
            if not self._bm25 or not self._chunks:
                return []
            tokens = tokenize(query)
            if not tokens:
                return []

            scores = self._bm25.get_scores(tokens)
            scored_indices = [
                (idx, float(score))
                for idx, score in enumerate(scores)
                if score > 0
                and (
                    not source_filter
                    or self._chunks[idx].metadata.get("source") == source_filter
                )
            ]
            scored_indices.sort(key=lambda pair: pair[1], reverse=True)

            results: list[RetrievedChunk] = []
            for rank, (idx, score) in enumerate(scored_indices[:top_k], start=1):
                chunk = self._chunks[idx]
                results.append(
                    RetrievedChunk(
                        id=chunk.id,
                        text=chunk.text,
                        score=score,
                        metadata=chunk.metadata,
                        bm25_rank=rank,
                    )
                )
            return results
