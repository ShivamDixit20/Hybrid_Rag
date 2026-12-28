"""FastAPI HTTP endpoints for RAG ingestion, document management, and streaming chat."""

import hmac
import json
import logging
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from groq import APIStatusError

from rag_app import __version__
from rag_app.config import Settings, get_settings
from rag_app.generation.llm import LLMConfigurationError
from rag_app.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_app.schemas import (
    DeleteResponse,
    DocumentSummary,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
)
from rag_app.service import RAGService

logger = logging.getLogger(__name__)
router = APIRouter()


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


def get_app_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def require_access_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce X-API-Key header only when APP_ACCESS_KEY is configured."""
    if not settings.has_access_key:
        return
    expected = settings.app_access_key.strip()
    provided = (x_api_key or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(status="ok", app_name=settings.app_name, version=__version__)


@router.get("/ready", response_model=ReadinessResponse, tags=["ops"])
def ready(service: RAGService = Depends(get_rag_service)) -> ReadinessResponse:
    return service.readiness()


@router.get(
    "/api/documents",
    response_model=list[DocumentSummary],
    tags=["documents"],
    dependencies=[Depends(require_access_key)],
)
def list_documents(service: RAGService = Depends(get_rag_service)) -> list[DocumentSummary]:
    return service.list_documents()


@router.delete(
    "/api/documents/{source}",
    response_model=DeleteResponse,
    tags=["documents"],
    dependencies=[Depends(require_access_key)],
)
def delete_document(
    source: str,
    service: RAGService = Depends(get_rag_service),
) -> DeleteResponse:
    res = service.delete_document(source)
    if res.chunks_deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{source}' not found in index.",
        )
    return res


@router.post(
    "/api/ingest",
    response_model=IngestResponse,
    tags=["documents"],
    dependencies=[Depends(require_access_key)],
)
def ingest(
    body: IngestRequest,
    service: RAGService = Depends(get_rag_service),
) -> IngestResponse:
    try:
        return service.ingest_path(body.path, force=body.force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/api/upload",
    response_model=IngestResponse,
    tags=["documents"],
    dependencies=[Depends(require_access_key)],
)
async def upload_and_ingest(
    file: UploadFile = File(...),
    service: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_app_settings),
) -> IngestResponse:
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    upload_dir = settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename
    dest.write_bytes(content)

    return service.ingest_path(dest, force=True)


@router.post(
    "/api/query",
    response_model=QueryResponse,
    tags=["rag"],
    dependencies=[Depends(require_access_key)],
)
def query(
    body: QueryRequest,
    service: RAGService = Depends(get_rag_service),
) -> QueryResponse:
    try:
        return service.query(
            question=body.question,
            top_k=body.top_k,
            source_filter=body.source_filter,
            temperature=body.temperature,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except APIStatusError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq API error ({exc.status_code}): {exc.message}",
        ) from exc


@router.post(
    "/api/query/stream",
    tags=["rag"],
    dependencies=[Depends(require_access_key)],
)
def query_stream(
    body: QueryRequest,
    service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Server-Sent Events (SSE) endpoint streaming citations first, then tokens, then metrics."""

    def event_generator():
        t_start = time.perf_counter()
        try:
            citations, retrieval_ms, token_iter = service.stream_query(
                question=body.question,
                top_k=body.top_k,
                source_filter=body.source_filter,
                temperature=body.temperature,
            )
            yield _sse(
                "citations",
                {
                    "citations": [c.model_dump() for c in citations],
                    "retrieval_ms": retrieval_ms,
                    "model": service.llm.model,
                    "grounded": bool(citations),
                },
            )
            t_gen_start = time.perf_counter()
            for token in token_iter:
                yield _sse("token", {"text": token})
            t_end = time.perf_counter()
            yield _sse(
                "done",
                {
                    "latency": {
                        "retrieval_ms": retrieval_ms,
                        "generation_ms": round((t_end - t_gen_start) * 1000, 2),
                        "total_ms": round((t_end - t_start) * 1000, 2),
                    }
                },
            )
        except LLMConfigurationError as exc:
            yield _sse("error", {"message": str(exc)})
        except APIStatusError as exc:
            yield _sse("error", {"message": f"Groq API error ({exc.status_code}): {exc.message}"})
        except Exception as exc:
            logger.exception("Streaming query failed")
            yield _sse("error", {"message": f"Unexpected error: {exc}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
