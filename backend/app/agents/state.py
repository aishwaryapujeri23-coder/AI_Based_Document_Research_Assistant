"""LangGraph state and the per-run dependencies injected through the run config."""

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypedDict

from app.agents.schemas import (AssessmentReport, CalculationPlan, CalculationRecord, Evidence, QueryAnalysis, SourceRef, StepTrace,
                                ToolCallRecord, ToolStep)
from app.core.config import Settings
from app.llm import LLMClient
from app.mcp.client import ToolResult, ToolSpec


class ToolSession(Protocol):
    """What the agent needs from a tool connection (satisfied by MCPToolSession)."""

    tools: dict[str, ToolSpec]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult: ...


@dataclass
class AgentDeps:
    llm: LLMClient
    tools: ToolSession
    settings: Settings


class AgentState(TypedDict, total=False):
    # input
    query: str
    document_ids: list[str]
    request_id: str
    # planning
    analysis: QueryAnalysis
    plan: list[ToolStep]
    # retrieval
    candidates: list[Evidence]          # everything retrieved
    evidence: list[Evidence]            # strong, indexed evidence given to the LLM
    assessment: AssessmentReport
    # calculation
    calc_plan: CalculationPlan | None
    calc_feedback: str | None
    calc_ready: bool
    calc_expression: str | None
    calc_attempts: int
    calculation: CalculationRecord | None
    # output
    answer: str
    status: str                          # answered | insufficient_evidence | error
    cited: list[int]
    sources: list[SourceRef]
    insufficient_reason: str
    insufficient_detail: str
    error: str | None
    # accumulators (reducers append/add across nodes)
    warnings: Annotated[list[str], operator.add]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    steps: Annotated[list[StepTrace], operator.add]
    llm_ms: Annotated[float, operator.add]
    llm_calls: Annotated[int, operator.add]
    retrieval_ms: Annotated[float, operator.add]
