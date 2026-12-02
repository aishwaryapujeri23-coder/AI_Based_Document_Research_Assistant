from typing import Literal

from pydantic import BaseModel


class ComponentCheck(BaseModel):
    status: Literal["ok", "unavailable", "not_configured", "skipped"]
    detail: str | None = None


class HealthOut(BaseModel):
    status: Literal["ok", "degraded", "unhealthy"]
    version: str
    checks: dict[str, ComponentCheck]


class LatencyStats(BaseModel):
    avg: float | None
    p50: float | None
    p95: float | None


class QueryMetrics(BaseModel):
    total: int
    by_status: dict[str, int]
    by_route: dict[str, int]
    insufficient_evidence_rate: float | None
    error_rate: float | None
    total_latency_ms: LatencyStats
    avg_retrieval_ms: float | None
    avg_llm_ms: float | None


class ToolStats(BaseModel):
    tool: str
    calls: int
    success_rate: float
    avg_latency_ms: float | None


class ToolMetrics(BaseModel):
    total_calls: int
    success_rate: float | None
    per_tool: list[ToolStats]


class StorageMetrics(BaseModel):
    documents: int
    chunks: int


class RouteStats(BaseModel):
    method: str
    route: str
    requests: int
    avg_ms: float
    status_classes: dict[str, int]


class ProcessMetrics(BaseModel):
    uptime_seconds: float
    requests_total: int
    routes: list[RouteStats]


class MetricsOut(BaseModel):
    window_hours: int | None
    storage: StorageMetrics
    queries: QueryMetrics
    tools: ToolMetrics
    process: ProcessMetrics
