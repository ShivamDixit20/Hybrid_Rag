"""Unit tests for BM25 tokenization/search and Reciprocal Rank Fusion."""

from rag_app.retrieval.bm25 import BM25Index, tokenize
from rag_app.retrieval.hybrid import reciprocal_rank_fusion
from rag_app.schemas import DocumentChunk, RetrievedChunk


def test_tokenize_preserves_error_codes_and_versions():
    tokens = tokenize("Check ERR-401 on API v2.1 using ak_live_key!")
    assert "err-401" in tokens
    assert "v2.1" in tokens
    assert "ak_live_key" in tokens


def test_bm25_exact_match_and_source_filter():
    chunks = [
        DocumentChunk(id="c1", text="Error ERR-401 means invalid bearer token.", metadata={"source": "api.md"}),
        DocumentChunk(id="c2", text="Error ERR-429 means rate limit exceeded.", metadata={"source": "api.md"}),
        DocumentChunk(id="c3", text="ERR-401 mentioned briefly in FAQ.", metadata={"source": "faq.md"}),
    ]
    index = BM25Index()
    index.rebuild(chunks)

    res = index.search("ERR-401 token", top_k=5)
    assert res[0].id == "c1"

    filtered = index.search("ERR-401", top_k=5, source_filter="faq.md")
    assert [r.id for r in filtered] == ["c3"]


def test_rrf_boosts_documents_in_both_lists():
    vec = [
        RetrievedChunk(id="a", text="A", score=0.9, metadata={}, vector_rank=1),
        RetrievedChunk(id="b", text="B", score=0.8, metadata={}, vector_rank=2),
    ]
    bm25 = [
        RetrievedChunk(id="b", text="B", score=12.0, metadata={}, bm25_rank=1),
        RetrievedChunk(id="c", text="C", score=9.0, metadata={}, bm25_rank=2),
    ]
    fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60, top_k=3)
    assert fused[0].id == "b"
    assert fused[0].vector_rank == 2
    assert fused[0].bm25_rank == 1
