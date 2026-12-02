"""Runs the agent graph for one question and records the run (query_history + tool_execution_logs)."""

import logging
import time
import uuid
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.orm import Session

from app.agents.graph import build_graph
from app.agents.result import AgentResult, CalculationOut, SourceOut, StepOut, TimingsOut, ToolCallOut
from app.agents.state import AgentDeps, ToolSession
from app.core.config import Settings
from app.core.exceptions import InvalidQueryError
from app.llm import LLMClient
from app.mcp.client import MCPConnectionError
from app.models import QueryHistory, ToolExecutionLog

logger = logging.getLogger(__name__)
_MAX_LOGGED_STRING = 200


class ToolClient(Protocol):
    def connect(self) -> AbstractAsyncContextManager[ToolSession]: ...


def _sanitise(value: Any) -> Any:
    """Bound the size of anything stored in the logs. Arguments never contain secrets, but may contain long text."""
    if isinstance(value, str):
        return value if len(value) <= _MAX_LOGGED_STRING else value[:_MAX_LOGGED_STRING] + "…"
    if isinstance(value, dict):
        return {k: _sanitise(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitise(v) for v in value[:20]]
    return value


def route_label(tools_used: list[str], status: str) -> str:
    if status == "error" and not tools_used:
        return "error"
    if not tools_used:
        return "direct"
    names = {"search_documents": "rag", "query_document_database": "rag", "get_document_metadata": "metadata", "calculate": "calculator"}
    return "+".join(dict.fromkeys(names.get(t, t) for t in tools_used))


class AgentService:
    def __init__(self, session: Session, llm: LLMClient, tool_client: ToolClient, settings: Settings,
                 graph: CompiledStateGraph | None = None, persist: bool = True) -> None:
        self._session, self._llm, self._tools, self._settings = session, llm, tool_client, settings
        self._persist_enabled = persist
        self._graph = graph or build_graph()

    async def answer(self, query: str, document_ids: list[str] | None = None, request_id: str | None = None) -> AgentResult:
        query = (query or "").strip()
        if not query:
            raise InvalidQueryError("The question must not be empty.")
        if len(query) > self._settings.max_query_chars:
            raise InvalidQueryError(f"The question is longer than {self._settings.max_query_chars} characters.")
        scope = self._validate_scope(document_ids)
        request_id = request_id or uuid.uuid4().hex
        started = time.perf_counter()

        try:
            async with self._tools.connect() as tools:
                final = await self._graph.ainvoke(
                    {"query": query, "document_ids": scope, "request_id": request_id},
                    config={"configurable": {"deps": AgentDeps(self._llm, tools, self._settings)}},
                )
        except MCPConnectionError:
            logger.error("agent_tools_unavailable", extra={"request_id": request_id})
            final = {"status": "error", "error": "tools_unavailable",
                     "answer": "The document tools are unavailable right now. Please try again shortly."}

        result = self._build_result(request_id, query, final, round((time.perf_counter() - started) * 1000, 2))
        if self._persist_enabled:
            self._persist(result, final)
        logger.info("agent_run", extra={
            "request_id": request_id, "query": query[:200], "route": result.route, "intent": result.intent, "status": result.status,
            "tools": result.tools_used, "retrieval_count": result.retrieval_count, "retrieval_ms": result.timings.retrieval_ms,
            "llm_ms": result.timings.llm_ms, "total_ms": result.timings.total_ms, "llm_calls": result.llm_calls,
            "error": final.get("error"), "warnings": len(result.warnings)})
        return result

    @staticmethod
    def _validate_scope(document_ids: list[str] | None) -> list[str]:
        try:
            return list(dict.fromkeys(str(uuid.UUID(str(d))) for d in (document_ids or [])))
        except ValueError:
            raise InvalidQueryError("document_ids must be valid UUIDs.") from None

    @staticmethod
    def _build_result(request_id: str, query: str, final: dict[str, Any], total_ms: float) -> AgentResult:
        calls = final.get("tool_calls", [])
        tools_used = list(dict.fromkeys(c.tool for c in calls))
        status = final.get("status", "error")
        calc = final.get("calculation")
        return AgentResult(
            request_id=request_id, query=query, answer=final.get("answer", ""), status=status,
            intent=final["analysis"].intent.value if final.get("analysis") else None,
            route=route_label(tools_used, status), tools_used=tools_used,
            tool_calls=[ToolCallOut(tool=c.tool, arguments=_sanitise(c.arguments), ok=c.ok, summary=c.summary, latency_ms=c.latency_ms,
                                    error_code=c.error_code) for c in calls],
            sources=[SourceOut.model_validate(s) for s in final.get("sources", [])],
            calculation=CalculationOut(expression=calc.resolved_expression, inputs=calc.values, result=calc.result, formatted=calc.formatted)
            if calc and calc.ok else None,
            steps=[StepOut.model_validate(s) for s in final.get("steps", [])],
            timings=TimingsOut(retrieval_ms=round(final.get("retrieval_ms", 0.0), 2), llm_ms=round(final.get("llm_ms", 0.0), 2), total_ms=total_ms),
            llm_calls=final.get("llm_calls", 0), retrieval_count=len(final.get("candidates", [])), warnings=final.get("warnings", []),
            error_code=final.get("error"),
        )

    def _persist(self, result: AgentResult, final: dict[str, Any]) -> None:
        """Logging must never break an answer: failures here are logged and swallowed."""
        try:
            history = QueryHistory(
                request_id=result.request_id, query=result.query, route=result.route, intent=result.intent, status=result.status,
                answer=result.answer, tools_used=result.tools_used,
                sources=[s.model_dump() for s in result.sources], retrieval_count=result.retrieval_count,
                retrieval_latency_ms=result.timings.retrieval_ms, llm_latency_ms=result.timings.llm_ms,
                total_latency_ms=result.timings.total_ms, success=result.status != "error", error=final.get("error"))
            self._session.add(history)
            self._session.flush()
            self._session.add_all(
                ToolExecutionLog(query_id=history.id, tool_name=c.tool, arguments=_sanitise(c.arguments), result_summary=c.summary,
                                 success=c.ok, latency_ms=c.latency_ms, error=c.error_message)
                for c in final.get("tool_calls", []))
            self._session.commit()
        except Exception:
            self._session.rollback()
            logger.exception("agent_persist_failed", extra={"request_id": result.request_id})
