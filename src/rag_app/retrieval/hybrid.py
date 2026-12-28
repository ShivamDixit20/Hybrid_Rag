"""Hybrid retrieval fusing dense vector search and BM25 via Reciprocal Rank Fusion."""

from rag_app.config import Settings
from rag_app.retrieval.bm25 import BM25Index
from rag_app.retrieval.vector_store import VectorStore
from rag_app.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse ranked lists using RRF: score(d) = sum(1 / (rrf_k + rank_i(d)))."""
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for chunk in vector_results:
        fused[chunk.id] = RetrievedChunk(
            id=chunk.id,
            text=chunk.text,
            score=0.0,
            metadata=chunk.metadata,
            vector_rank=chunk.vector_rank,
            bm25_rank=None,
        )
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + (chunk.vector_rank or 1))

    for chunk in bm25_results:
        if chunk.id in fused:
            fused[chunk.id].bm25_rank = chunk.bm25_rank
        else:
            fused[chunk.id] = RetrievedChunk(
                id=chunk.id,
                text=chunk.text,
                score=0.0,
                metadata=chunk.metadata,
                vector_rank=None,
                bm25_rank=chunk.bm25_rank,
            )
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + (chunk.bm25_rank or 1))

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    results: list[RetrievedChunk] = []
    for cid in ranked_ids:
        item = fused[cid]
        item.score = round(scores[cid], 6)
        results.append(item)
    return results


class HybridRetriever:
    """Combines ChromaDB dense search with BM25 lexical search."""

    def __init__(self, settings: Settings, vector_store: VectorStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.bm25 = BM25Index()
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """Synchronize the in-memory BM25 index with ChromaDB."""
        self.bm25.rebuild(self.vector_store.get_all_chunks())

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run parallel-concept vector + BM25 search and fuse results via RRF."""
        final_k = top_k or self.settings.top_k_final
        vec_results = self.vector_store.similarity_search(
            query=query,
            top_k=self.settings.top_k_vector,
            source_filter=source_filter,
        )
        bm25_results = self.bm25.search(
            query=query,
            top_k=self.settings.top_k_bm25,
            source_filter=source_filter,
        )
        fused = reciprocal_rank_fusion(
            vector_results=vec_results,
            bm25_results=bm25_results,
            rrf_k=self.settings.rrf_k,
            top_k=final_k,
        )
        return [c for c in fused if c.score >= self.settings.min_relevance_score]
