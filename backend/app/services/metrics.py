"""Aggregates the data the agent already records (query_history, tool_execution_logs) for GET /metrics."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, QueryHistory, ToolExecutionLog


def _f(value) -> float | None:
    return None if value is None else round(float(value), 2)


def compute_metrics(session: Session, hours: int | None) -> dict:
    since = datetime.now(timezone.utc) - timedelta(hours=hours) if hours else None
    q_cond = [QueryHistory.created_at >= since] if since else []
    t_cond = [ToolExecutionLog.created_at >= since] if since else []

    total = session.scalar(select(func.count()).select_from(QueryHistory).where(*q_cond)) or 0
    status_col = func.coalesce(QueryHistory.status, "unknown")
    by_status = dict(session.execute(select(status_col, func.count()).where(*q_cond).group_by(status_col)).all())
    route_col = func.coalesce(QueryHistory.route, "unknown")
    by_route = dict(session.execute(select(route_col, func.count()).where(*q_cond).group_by(route_col)).all())

    latency = QueryHistory.total_latency_ms
    avg, p50, p95 = session.execute(
        select(func.avg(latency), func.percentile_cont(0.5).within_group(latency), func.percentile_cont(0.95).within_group(latency))
        .where(*q_cond, latency.is_not(None))
    ).one()
    avg_retrieval, avg_llm = session.execute(
        select(func.avg(QueryHistory.retrieval_latency_ms), func.avg(QueryHistory.llm_latency_ms)).where(*q_cond)
    ).one()

    tool_rows = session.execute(
        select(ToolExecutionLog.tool_name, func.count(), func.sum(case((ToolExecutionLog.success.is_(True), 1), else_=0)),
               func.avg(ToolExecutionLog.latency_ms))
        .where(*t_cond).group_by(ToolExecutionLog.tool_name).order_by(ToolExecutionLog.tool_name)
    ).all()
    total_calls = sum(r[1] for r in tool_rows)
    total_ok = sum(int(r[2] or 0) for r in tool_rows)

    return {
        "window_hours": hours,
        "storage": {
            "documents": session.scalar(select(func.count()).select_from(Document)) or 0,
            "chunks": session.scalar(select(func.count()).select_from(DocumentChunk)) or 0,
        },
        "queries": {
            "total": total, "by_status": by_status, "by_route": by_route,
            "insufficient_evidence_rate": round(by_status.get("insufficient_evidence", 0) / total, 4) if total else None,
            "error_rate": round(by_status.get("error", 0) / total, 4) if total else None,
            "total_latency_ms": {"avg": _f(avg), "p50": _f(p50), "p95": _f(p95)},
            "avg_retrieval_ms": _f(avg_retrieval), "avg_llm_ms": _f(avg_llm),
        },
        "tools": {
            "total_calls": total_calls,
            "success_rate": round(total_ok / total_calls, 4) if total_calls else None,
            "per_tool": [{"tool": name, "calls": n, "success_rate": round(int(ok or 0) / n, 4), "avg_latency_ms": _f(lat)}
                         for name, n, ok, lat in tool_rows],
        },
    }
