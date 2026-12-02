"""The public result of one agent run (consumed by the REST API and the UI)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class SourceOut(_Out):
    index: int
    document_id: str | None
    document_name: str
    page_number: int | None
    section_title: str | None
    snippet: str
    score: float | None
    cited: bool


class ToolCallOut(_Out):
    tool: str
    arguments: dict[str, Any]
    ok: bool
    summary: str
    latency_ms: float
    error_code: str | None = None


class StepOut(_Out):
    node: str
    status: Literal["ok", "skipped", "error"]
    duration_ms: float
    detail: str


class CalculationOut(BaseModel):
    expression: str
    inputs: list[dict[str, Any]]
    result: float | None
    formatted: str | None


class TimingsOut(BaseModel):
    retrieval_ms: float
    llm_ms: float
    total_ms: float


class AgentResult(BaseModel):
    request_id: str
    query: str
    answer: str
    status: Literal["answered", "insufficient_evidence", "error"]
    intent: str | None
    route: str
    tools_used: list[str]
    tool_calls: list[ToolCallOut]
    sources: list[SourceOut]
    calculation: CalculationOut | None
    steps: list[StepOut]
    timings: TimingsOut
    llm_calls: int
    retrieval_count: int
    warnings: list[str]
    error_code: str | None = None
