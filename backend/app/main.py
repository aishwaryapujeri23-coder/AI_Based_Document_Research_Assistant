"""Application factory. `uvicorn app.main:app`."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.agents.graph import build_graph
from app.api.errors import register_exception_handlers
from app.api.middleware import RequestContextMiddleware, RequestSizeLimitMiddleware
from app.api.process_metrics import ProcessMetrics
from app.api.ratelimit import SlidingWindowRateLimiter
from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.rag.embeddings import get_embedder

logger = logging.getLogger(__name__)
_MULTIPART_OVERHEAD_BYTES = 256 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.warmup_embedder:
            try:
                await run_in_threadpool(lambda: get_embedder().embed_query("warm-up"))
                logger.info("embedder_ready", extra={"model": settings.embedding_model})
            except Exception:  # the app still starts; the first upload/query will report the problem
                logger.exception("embedder_warmup_failed")
        logger.info("app_started", extra={"env": settings.app_env, "version": settings.app_version, "llm_provider": settings.llm_provider})
        yield
        llm = getattr(app.state, "llm", None)
        if llm is not None and hasattr(llm, "aclose"):
            await llm.aclose()

    app = FastAPI(
        title="AI Agentic Research & Document Intelligence Platform", version=settings.app_version, lifespan=lifespan,
        description="Upload documents, then ask questions. An agent retrieves evidence (RAG), calls MCP tools, and answers with page citations.",
        docs_url="/docs" if settings.docs_enabled else None, redoc_url=None, openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.agent_graph = build_graph()
    app.state.process_metrics = ProcessMetrics()
    app.state.llm = None
    app.state.limiters = {
        "query": SlidingWindowRateLimiter(settings.rate_limit_query_per_minute),
        "upload": SlidingWindowRateLimiter(settings.rate_limit_upload_per_minute),
    }

    # add_middleware is LIFO: the last one added is the outermost.
    app.add_middleware(RequestSizeLimitMiddleware, max_body_bytes=settings.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Content-Type", "X-Request-ID"],
                       expose_headers=["X-Request-ID", "Retry-After", "Location"], max_age=600)
    app.add_middleware(RequestContextMiddleware, metrics=app.state.process_metrics)

    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
