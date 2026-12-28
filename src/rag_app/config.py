"""Typed application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized settings with validation and safe defaults."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM (Groq)
    groq_api_key: str = Field(default="", description="Groq API key for chat completions.")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=1024, ge=64, le=8192)
    groq_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)

    # Embeddings (local ONNX — Groq does not offer an embeddings endpoint)
    embedding_provider: Literal["fastembed", "chroma_default"] = "fastembed"
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")

    # Vector Store (ChromaDB)
    chroma_persist_dir: Path = Field(default=Path("data/chroma_db"))
    chroma_collection_name: str = Field(default="knowledge_base")

    # Ingestion & Chunking
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    upload_dir: Path = Field(default=Path("data/uploads"))
    max_upload_mb: int = Field(default=15, ge=1, le=100)

    # Hybrid Retrieval
    top_k_vector: int = Field(default=12, ge=1, le=100)
    top_k_bm25: int = Field(default=12, ge=1, le=100)
    top_k_final: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    min_relevance_score: float = Field(default=0.01, ge=0.0, le=1.0)

    # Server & Logging
    app_name: str = "Production RAG Assistant"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000
    app_access_key: str = Field(
        default="",
        description="Optional shared secret to guard API endpoints and Streamlit UI in public deploys.",
    )
    auto_ingest_sample_docs: bool = Field(
        default=True,
        description="Auto-ingest sample docs on startup when the vector store is empty.",
    )
    sample_docs_dir: Path = Field(default=Path("data/sample_docs"))

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 800)
        if v >= chunk_size:
            raise ValueError(f"chunk_overlap ({v}) must be smaller than chunk_size ({chunk_size})")
        return v

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def persist_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def sample_docs_path(self) -> Path:
        return self.resolve_path(self.sample_docs_dir)

    @property
    def has_valid_groq_key(self) -> bool:
        key = (self.groq_api_key or "").strip()
        return bool(key) and key != "your_groq_api_key_here"

    @property
    def has_access_key(self) -> bool:
        return bool((self.app_access_key or "").strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
