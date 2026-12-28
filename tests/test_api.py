"""API tests using lightweight in-memory fakes (no Groq key or network needed)."""

from fastapi.testclient import TestClient

from rag_app.api.main import create_app
from rag_app.config import Settings
from rag_app.schemas import (
    Citation,
    DeleteResponse,
    DocumentSummary,
    LatencyBreakdown,
    QueryResponse,
    ReadinessResponse,
)


class FakeRAGService:
    def __init__(self) -> None:
        self.llm = type("FakeLLM", (), {"model": "openai/gpt-oss-120b"})()

    def readiness(self) -> ReadinessResponse:
        return ReadinessResponse(
            ready=True,
            vector_store_ok=True,
            indexed_chunks=6,
            indexed_documents=2,
            groq_key_configured=True,
            groq_model="openai/gpt-oss-120b",
            embedding_provider="fastembed",
            embedding_model="BAAI/bge-small-en-v1.5",
        )

    def list_documents(self) -> list[DocumentSummary]:
        return [
            DocumentSummary(
                source="acme_handbook.md",
                chunk_count=3,
                doc_hash="abcdef123456",
                file_type="markdown",
            )
        ]

    def delete_document(self, source: str) -> DeleteResponse:
        return DeleteResponse(source=source, chunks_deleted=3 if source == "acme_handbook.md" else 0)

    def query(self, question: str, top_k=None, source_filter=None, temperature=None) -> QueryResponse:
        return QueryResponse(
            answer="Annual subscriptions are refundable within 14 calendar days [1].",
            citations=[
                Citation(
                    index=1,
                    chunk_id="acme_handbook.md::abc::0",
                    source="acme_handbook.md",
                    section="Billing and Customer Refund Policy",
                    score=0.032,
                    snippet="full refund within 14 calendar days",
                    vector_rank=1,
                    bm25_rank=1,
                )
            ],
            model="openai/gpt-oss-120b",
            grounded=True,
            latency=LatencyBreakdown(retrieval_ms=12.4, generation_ms=180.2, total_ms=192.6),
        )

    def stream_query(self, question: str, top_k=None, source_filter=None, temperature=None):
        citations = self.query(question).citations

        def gen():
            yield "Annual "
            yield "refund: 14 days [1]."

        return citations, 11.2, gen()


def make_client(access_key: str = "") -> TestClient:
    app = create_app(
        settings=Settings(groq_api_key="test-key", app_access_key=access_key),
        rag_service=FakeRAGService(),
    )
    return TestClient(app)


def test_health_and_ready():
    with make_client() as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready").json()
        assert ready["ready"] is True
        assert ready["indexed_chunks"] == 6


def test_documents_list_and_delete():
    with make_client() as client:
        docs = client.get("/api/documents").json()
        assert len(docs) == 1
        assert docs[0]["source"] == "acme_handbook.md"

        assert client.delete("/api/documents/missing.md").status_code == 404
        assert client.delete("/api/documents/acme_handbook.md").status_code == 200


def test_query_and_stream():
    with make_client() as client:
        res = client.post("/api/query", json={"question": "What is the refund window?"})
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is True
        assert body["citations"][0]["source"] == "acme_handbook.md"

        stream_res = client.post("/api/query/stream", json={"question": "Refund window?"})
        assert stream_res.status_code == 200
        assert "event: citations" in stream_res.text
        assert "event: token" in stream_res.text
        assert "event: done" in stream_res.text


def test_optional_access_key_guard():
    with make_client(access_key="my-secret") as client:
        # Ops probes stay public
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # API routes require X-API-Key when configured
        assert client.get("/api/documents").status_code == 401
        assert client.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/api/documents", headers={"X-API-Key": "my-secret"}).status_code == 200
        assert (
            client.post(
                "/api/query",
                json={"question": "Refund?"},
                headers={"X-API-Key": "my-secret"},
            ).status_code
            == 200
        )
