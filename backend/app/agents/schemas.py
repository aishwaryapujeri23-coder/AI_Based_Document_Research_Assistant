"""Typed data passed between agent nodes."""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Intent(str, Enum):
    document_qa = "document_qa"          # a factual question answered from document passages
    summarization = "summarization"      # summarise a topic/section (e.g. "major risks")
    calculation = "calculation"          # pure arithmetic, no documents needed
    metadata = "metadata"                # about the documents themselves (pages, sections, titles)
    multi_step = "multi_step"            # retrieval followed by calculation / several lookups
    out_of_scope = "out_of_scope"        # not about documents (greetings, general chat)


class ToolStep(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = ""


class QueryAnalysis(BaseModel):
    intent: Intent
    steps: list[ToolStep] = Field(default_factory=list)
    needs_calculation: bool = False
    rationale: str = ""

    @field_validator("intent", mode="before")
    @classmethod
    def _normalise_intent(cls, value: Any) -> Any:
        return value.strip().lower().replace("-", "_").replace(" ", "_") if isinstance(value, str) else value


_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


class ExtractedValue(BaseModel):
    name: str
    value: float
    source: int = Field(ge=0, description="0 = the user's question, 1..n = passage index")
    quote: str = Field(min_length=1, max_length=400)
    label: str = ""

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _NAME.match(v):
            raise ValueError("name must be snake_case, e.g. revenue_2025")
        return v


class CalculationPlan(BaseModel):
    values: list[ExtractedValue] = Field(min_length=1, max_length=12)
    expression: str = Field(min_length=1, max_length=300)
    explanation: str = ""


@dataclass
class ToolCallRecord:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    summary: str
    latency_ms: float
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class Evidence:
    kind: Literal["passage", "metadata"]
    document_name: str
    text: str
    document_id: str | None = None
    page_number: int | None = None
    section_title: str | None = None
    score: float | None = None  # cosine similarity; None for exact/metadata matches (treated as strong)
    chunk_id: str | None = None
    origin: str = ""
    index: int = 0  # 1-based position in the answer prompt, assigned after selection


@dataclass
class AssessmentReport:
    sufficient: bool
    reason: str
    best_score: float | None = None
    strong_count: int = 0
    dropped_count: int = 0


@dataclass
class CalculationRecord:
    template: str
    resolved_expression: str
    values: list[dict[str, Any]]
    ok: bool = False
    result: float | None = None
    formatted: str | None = None
    error: str | None = None


@dataclass
class StepTrace:
    node: str
    status: Literal["ok", "skipped", "error"]
    duration_ms: float
    detail: str = ""


@dataclass
class SourceRef:
    index: int
    document_name: str
    page_number: int | None
    section_title: str | None
    snippet: str
    score: float | None
    cited: bool
    document_id: str | None = None
    chunk_id: str | None = None


@dataclass
class Meter:
    """Accumulates LLM usage for one node, even if the node ends up failing."""

    llm_ms: float = 0.0
    calls: int = 0
    notes: list[str] = field(default_factory=list)
