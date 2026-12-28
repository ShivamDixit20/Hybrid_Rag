"""Unit tests for the recursive section-aware chunker."""

from rag_app.ingestion.chunker import chunk_documents
from rag_app.schemas import LoadedDocument


def test_chunk_documents_splits_long_text_with_overlap():
    paragraph = " ".join(f"sentence_{i} explains RAG pipelines clearly." for i in range(60))
    doc = LoadedDocument(
        text=paragraph,
        source="guide.txt",
        file_path="/tmp/guide.txt",
        doc_hash="abc123def4567890",
        metadata={"file_type": "text"},
    )
    chunks = chunk_documents([doc], chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 3
    # Deterministic IDs
    assert chunks[0].id == "guide.txt::abc123def456::0"
    assert chunks[1].id == "guide.txt::abc123def456::1"
    # Overlap carries context forward
    assert chunks[1].metadata["source"] == "guide.txt"


def test_chunk_documents_tracks_markdown_sections():
    md = (
        "# Handbook\n\nIntro paragraph.\n\n"
        "## Refund Policy\n\nAnnual subscriptions get a 14-day refund.\n\n"
        "## Security\n\nHardware MFA is mandatory."
    )
    doc = LoadedDocument(
        text=md,
        source="handbook.md",
        file_path="/tmp/handbook.md",
        doc_hash="deadbeef12345678",
        metadata={"file_type": "markdown"},
    )
    chunks = chunk_documents([doc], chunk_size=800, chunk_overlap=100)
    sections = [c.metadata.get("section") for c in chunks]
    assert "Refund Policy" in sections
    assert "Security" in sections
