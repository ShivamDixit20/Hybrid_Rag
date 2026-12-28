"""Document ingestion subpackage."""

from rag_app.ingestion.chunker import chunk_documents
from rag_app.ingestion.loaders import discover_files, load_file
from rag_app.ingestion.pipeline import IngestionPipeline

__all__ = ["IngestionPipeline", "chunk_documents", "discover_files", "load_file"]
