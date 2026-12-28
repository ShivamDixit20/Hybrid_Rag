"""Local embedding providers (Groq does not offer an embeddings API)."""

import logging
from typing import Protocol

from rag_app.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol implemented by all embedding backends."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class FastEmbedProvider:
    """Fast ONNX-based local embeddings via fastembed (no PyTorch required)."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        logger.info("Loading local FastEmbed model: %s", model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        # query_embed applies model-specific query prefixes (e.g., BGE instruction prefix)
        vec = next(self._model.query_embed(query))
        return vec.tolist()


class ChromaDefaultEmbeddingProvider:
    """Uses ChromaDB's built-in ONNX MiniLM-L6-v2 embedding function."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self.model_name = "all-MiniLM-L6-v2 (chroma-default)"
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [list(map(float, vec)) for vec in self._fn(texts)]

    def embed_query(self, query: str) -> list[float]:
        return list(map(float, self._fn([query])[0]))


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    if settings.embedding_provider == "fastembed":
        return FastEmbedProvider(settings.embedding_model)
    return ChromaDefaultEmbeddingProvider()
