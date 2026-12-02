import asyncio
import logging

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm_dep, get_settings_dep, get_tool_client_dep
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.mcp.client import MCPToolClient
from app.schemas.system import ComponentCheck, HealthOut, MetricsOut
from app.services.metrics import compute_metrics

logger = logging.getLogger(__name__)
router = APIRouter(tags=["system"])


def _check_database(db: Session) -> str | None:
    db.execute(text("SELECT 1"))
    return db.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")).scalar()


@router.get("/health", response_model=HealthOut, summary="Readiness: database, pgvector, LLM configuration (and the tool server with ?deep=true)")
async def health(
    request: Request, response: Response, deep: bool = Query(False, description="Also connect to the MCP tool server."),
    db: Session = Depends(get_db), settings: Settings = Depends(get_settings_dep), tool_client: MCPToolClient = Depends(get_tool_client_dep),
) -> HealthOut:
    checks: dict[str, ComponentCheck] = {}
    try:
        pgvector = await run_in_threadpool(_check_database, db)
        checks["database"] = ComponentCheck(status="ok")
        checks["pgvector"] = ComponentCheck(status="ok", detail=f"v{pgvector}") if pgvector else ComponentCheck(status="unavailable", detail="extension not installed")
    except Exception:
        logger.exception("health_database_failed")
        checks["database"] = ComponentCheck(status="unavailable", detail="connection failed")
        checks["pgvector"] = ComponentCheck(status="skipped")

    try:
        get_llm_dep(request, settings)  # configuration only; no network call to the provider
        checks["llm"] = ComponentCheck(status="ok", detail=f"{settings.llm_provider}:{settings.groq_model}")
    except ServiceUnavailableError as exc:
        checks["llm"] = ComponentCheck(status="not_configured", detail=str(exc))

    checks["embeddings"] = ComponentCheck(status="ok", detail=f"{settings.embedding_provider}:{settings.embedding_model} ({settings.embedding_dim}d)")

    if deep:
        try:
            async with asyncio.timeout(5):
                async with tool_client.connect(retries=0) as tools:
                    checks["mcp_server"] = ComponentCheck(status="ok", detail=f"{len(tools.tools)} tools")
        except Exception:
            checks["mcp_server"] = ComponentCheck(status="unavailable", detail="could not connect")
    else:
        checks["mcp_server"] = ComponentCheck(status="skipped", detail="pass ?deep=true to check")

    critical_ok = checks["database"].status == "ok" and checks["pgvector"].status == "ok"
    degraded = any(c.status in {"unavailable", "not_configured"} for c in checks.values())
    status = "unhealthy" if not critical_ok else ("degraded" if degraded else "ok")
    if status == "unhealthy":
        response.status_code = 503
    return HealthOut(status=status, version=settings.app_version, checks=checks)


@router.get("/metrics", response_model=MetricsOut, summary="Query, retrieval, latency and tool-success statistics")
def metrics(request: Request, hours: int | None = Query(None, ge=1, le=24 * 90, description="Only count the last N hours (default: all time)."),
            db: Session = Depends(get_db)) -> MetricsOut:
    return MetricsOut(**compute_metrics(db, hours), process=request.app.state.process_metrics.snapshot())
