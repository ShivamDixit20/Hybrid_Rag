"""Recursive structure-aware text chunker with section tracking and deterministic IDs."""

import re
from datetime import UTC, datetime
from itertools import pairwise

from rag_app.schemas import DocumentChunk, LoadedDocument

SEPARATORS = ("\n\n", "\n", ". ", " ", "")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Split text along the highest-priority separator that fits chunks within chunk_size."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    rest = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, rest)

    chunks: list[str] = []
    current = ""
    for i, part in enumerate(parts):
        piece = part if i == 0 else sep + part
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(piece) > chunk_size:
                chunks.extend(_split_recursive(piece.lstrip(), chunk_size, rest))
                current = ""
            else:
                current = piece.lstrip()

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _apply_overlap(segments: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Prepend a trailing character window from the previous segment for context continuity."""
    if overlap <= 0 or len(segments) <= 1:
        return segments

    overlapped = [segments[0]]
    for prev, curr in pairwise(segments):
        tail = prev[-overlap:].strip()
        if tail and not curr.startswith(tail):
            # Snap forward to a word boundary when possible
            space_idx = tail.find(" ")
            if space_idx != -1 and len(tail) - space_idx > 20:
                tail = tail[space_idx + 1 :]
            combined = f"{tail}\n{curr}"
            # Keep reasonable bound even with overlap
            overlapped.append(combined[: chunk_size + overlap])
        else:
            overlapped.append(curr)
    return overlapped


def _split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown text into (heading, body) tuples to preserve section metadata."""
    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    buffer: list[str] = []

    for line in text.split("\n"):
        match = HEADING_RE.match(line.strip())
        if match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_heading, body))
                buffer = []
            current_heading = match.group(2).strip()
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))

    return sections or [(None, text)]


def chunk_documents(
    docs: list[LoadedDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Convert LoadedDocument units into deterministic, metadata-rich DocumentChunks."""
    ingested_at = datetime.now(UTC).isoformat()
    all_chunks: list[DocumentChunk] = []
    chunk_index = 0

    for doc in docs:
        is_md = doc.metadata.get("file_type") == "markdown"
        section_blocks = (
            _split_markdown_sections(doc.text) if is_md else [(None, doc.text)]
        )

        for section, block_text in section_blocks:
            raw_segments = _split_recursive(block_text, chunk_size, SEPARATORS)
            segments = _apply_overlap(raw_segments, chunk_size, chunk_overlap)
            for seg in segments:
                clean = seg.strip()
                if not clean:
                    continue
                chunk_id = f"{doc.source}::{doc.doc_hash[:12]}::{chunk_index}"
                meta: dict = {
                    "source": doc.source,
                    "doc_hash": doc.doc_hash,
                    "file_type": doc.metadata.get("file_type", "text"),
                    "chunk_index": chunk_index,
                    "ingested_at": ingested_at,
                }
                if doc.page is not None:
                    meta["page"] = doc.page
                if section:
                    meta["section"] = section
                all_chunks.append(DocumentChunk(id=chunk_id, text=clean, metadata=meta))
                chunk_index += 1

    return all_chunks
