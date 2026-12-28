"""FastAPI application factory with lifecycle, request ID middleware, and static UI."""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag_app import __version__
from rag_app.api.routes import router
from rag_app.config import PROJECT_ROOT, Settings, get_settings
from rag_app.logging_config import configure_logging, request_id_ctx
from rag_app.service import RAGService

logger = logging.getLogger(__name__)
STATIC_DIR = PROJECT_ROOT / "static"


def create_app(
    settings: Settings | None = None,
    rag_service: RAGService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, app_env=cfg.app_env)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if rag_service is not None:
            app.state.rag_service = rag_service
        else:
            logger.info("Initializing RAGService (ChromaDB + Embeddings + BM25)...")
            service = RAGService(settings=cfg)
            service.ensure_sample_docs_loaded()
            app.state.rag_service = service
        yield
        logger.info("Shutting down %s", cfg.app_name)

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description="Production-ready Hybrid RAG API powered by Groq, ChromaDB, BM25, and RRF.",
        lifespan=lifespan,
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:8]
        token = request_id_ctx.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            response.headers["X-Request-ID"] = rid
            if not request.url.path.startswith("/static"):
                logger.info(
                    "%s %s -> %s (%.1fms)",
                    request.method,
                    request.url.path,
                    response.status_code,
                    elapsed_ms,
                )
            return response
        finally:
            request_id_ctx.reset(token)

    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
