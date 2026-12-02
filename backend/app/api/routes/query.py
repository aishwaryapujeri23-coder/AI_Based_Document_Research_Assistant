from collections.abc import Callable

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.result import AgentResult
from app.api.deps import get_agent_factory, get_db
from app.api.ratelimit import rate_limit
from app.core.exceptions import BadGatewayError, ServiceUnavailableError
from app.models import QueryHistory
from app.schemas.common import ErrorResponse
from app.schemas.query import QueryHistoryItem, QueryHistoryOut, QueryRequest
from app.services.agent_service import AgentService

router = APIRouter(tags=["query"])
_UNAVAILABLE = {"not_configured", "tools_unavailable", "unavailable"}


@router.post(
    "/query", response_model=AgentResult, dependencies=[Depends(rate_limit("query"))],
    summary="Ask a question about the uploaded documents",
    responses={422: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def ask(body: QueryRequest, request: Request, build_agent: Callable[[], AgentService] = Depends(get_agent_factory)) -> AgentResult:
    """Runs the agent. `answered` and `insufficient_evidence` are both normal 200 responses (check `status`);
    infrastructure failures (LLM or tool server down) return 502/503 with the standard error body."""
    result = await build_agent().answer(body.question, [str(d) for d in body.document_ids or []], request_id=request.state.request_id)
    if result.status == "error":
        code = result.error_code or "upstream_error"
        raise (ServiceUnavailableError if code in _UNAVAILABLE else BadGatewayError)(result.answer, code=code)
    return result


@router.get("/queries", response_model=QueryHistoryOut, summary="Recent questions (newest first)")
def recent_queries(limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db)) -> QueryHistoryOut:
    rows = db.scalars(select(QueryHistory).order_by(QueryHistory.created_at.desc()).limit(limit)).all()
    return QueryHistoryOut(items=[QueryHistoryItem.model_validate(r) for r in rows])
