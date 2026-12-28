"""Document loaders for PDF, Markdown, and plain text files."""

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from rag_app.schemas import LoadedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for change detection."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def normalize_text(text: str) -> str:
    """Clean control characters and excessive blank lines while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    # Collapse trailing spaces on lines and 3+ blank lines to 2 newlines
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path) -> list[LoadedDocument]:
    """Load a supported file into one or more LoadedDocument units."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    doc_hash = compute_file_hash(path)
    source = path.name

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs: list[LoadedDocument] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = normalize_text(raw)
            if not cleaned:
                continue
            docs.append(
                LoadedDocument(
                    text=cleaned,
                    source=source,
                    file_path=str(path),
                    doc_hash=doc_hash,
                    page=idx,
                    metadata={"file_type": "pdf", "total_pages": len(reader.pages)},
                )
            )
        return docs

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    cleaned = normalize_text(raw_text)
    if not cleaned:
        return []

    file_type = "markdown" if suffix in {".md", ".markdown"} else "text"
    return [
        LoadedDocument(
            text=cleaned,
            source=source,
            file_path=str(path),
            doc_hash=doc_hash,
            page=None,
            metadata={"file_type": file_type},
        )
    ]


def discover_files(target: Path) -> list[Path]:
    """Return sorted list of supported files from a file or directory path."""
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
