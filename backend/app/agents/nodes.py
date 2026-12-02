"""Graph nodes. Each takes the state and returns a partial update.

LLM calls happen in analyze_query, plan_calculation, generate_answer and direct_answer only.
Everything else (plan validation, tool execution, evidence assessment, value verification, source
attachment) is deterministic code, so the model cannot skip or alter those safeguards.
"""

import functools
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app.agents import prompts
from app.agents.evidence import assess_evidence, evidence_from_tool, merge_evidence
from app.agents.planning import RETRIEVAL_TOOLS, validate_plan
from app.agents.schemas import (CalculationPlan, CalculationRecord, Evidence, Intent, Meter, QueryAnalysis, SourceRef, StepTrace,
                                ToolCallRecord)
from app.agents.state import AgentDeps, AgentState
from app.agents.verification import build_expression, extract_citations, ungrounded_numbers, verify_values
from app.llm import ChatMessage, LLMError
from app.llm.json_utils import LLMOutputError, parse_model

logger = logging.getLogger(__name__)

MAX_CALC_ATTEMPTS = 2
SNIPPET_CHARS = 300
_MATH_HINT = re.compile(r"\b(percent|percentage|growth|grew|increase|decrease|change|difference|ratio|total|sum|average|calculate|compute|times|margin|cagr|%)", re.I)

NodeFn = Callable[[AgentState, RunnableConfig], Awaitable[dict[str, Any]]]

_ERROR_MESSAGES = {
    "not_configured": "The language model is not configured on the server, so I can't answer right now.",
    "auth": "The server's credentials for the language model were rejected, so I can't answer right now.",
    "rate_limit": "The language model is rate-limited at the moment. Please try again shortly.",
    "timeout": "The language model took too long to respond. Please try again.",
    "unavailable": "I couldn't reach the language model. Please try again shortly.",
    "tool_failure": "The document tools failed, so I couldn't look anything up. Please try again.",
}
_GENERIC_ERROR = "Something went wrong while answering your question. Please try again."


def _deps(config: RunnableConfig) -> AgentDeps:
    return config["configurable"]["deps"]


def traced(name: str) -> Callable[[NodeFn], NodeFn]:
    """Time the node, record a StepTrace, and convert failures into state['error'] (never an exception)."""

    def decorator(fn: NodeFn) -> NodeFn:
        @functools.wraps(fn)
        async def wrapper(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            started = time.perf_counter()
            status, detail = "ok", ""
            try:
                update = await fn(state, config)
                status, detail = update.pop("_status", "ok"), update.pop("_detail", "")
            except LLMError as exc:
                logger.warning("agent_node_llm_error", extra={"node": name, "error_code": exc.code})
                update, status, detail = {"error": exc.code}, "error", exc.code
            except Exception:
                logger.exception("agent_node_failed", extra={"node": name})
                update, status, detail = {"error": "internal_error"}, "error", "unexpected error"
            duration = round((time.perf_counter() - started) * 1000, 2)
            update["steps"] = [StepTrace(name, status, duration, detail)]
            return update

        return wrapper

    return decorator


async def ask_json(deps: AgentDeps, system: str, user: str, model: type[BaseModel], meter: Meter, retries: int = 1) -> Any:
    """One structured LLM call with a corrective retry. Raises LLMOutputError if the model never complies."""
    messages = [ChatMessage("system", system), ChatMessage("user", user)]
    last_error = "unknown"
    for attempt in range(retries + 1):
        response = await deps.llm.complete(messages, json_mode=True)
        meter.calls += 1
        meter.llm_ms += response.latency_ms
        try:
            return parse_model(response.text, model)
        except LLMOutputError as exc:
            last_error = str(exc)
            messages = messages[:2] + [ChatMessage("assistant", response.text[:1500]),
                                       ChatMessage("user", f"That reply was invalid: {last_error} Reply again with ONLY the JSON object.")]
    raise LLMOutputError(last_error)


def heuristic_analysis(query: str) -> QueryAnalysis:
    """Used only when the model cannot produce a valid plan: plain retrieval, plus calculation if it sounds numeric."""
    numeric = bool(_MATH_HINT.search(query))
    return QueryAnalysis(intent=Intent.multi_step if numeric else Intent.document_qa, needs_calculation=numeric,
                         rationale="fallback: model plan unavailable")


# ---- planning ---------------------------------------------------------------------------------------------

@traced("analyze_query")
async def analyze_query(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps, meter = _deps(config), Meter()
    specs = deps.tools.tools
    names = [n for n in sorted(RETRIEVAL_TOOLS) if n in specs]
    system, user = prompts.analyze_messages(state["query"], {n: specs[n].input_schema for n in names},
                                            {n: specs[n].description for n in names}, names, len(state.get("document_ids", [])))
    warnings, detail = [], ""
    try:
        analysis = await ask_json(deps, system, user, QueryAnalysis, meter)
        detail = f"intent={analysis.intent.value}"
    except LLMOutputError as exc:
        analysis = heuristic_analysis(state["query"])
        warnings.append(f"The model's query plan was invalid ({exc}); used a default plan.")
        detail = "fallback plan"
    return {"analysis": analysis, "warnings": warnings, "llm_ms": meter.llm_ms, "llm_calls": meter.calls, "_detail": detail}


@traced("plan_tools")
async def plan_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    analysis = state["analysis"]
    if analysis.intent == Intent.out_of_scope:
        analysis.steps, analysis.needs_calculation = [], False
    schemas = {n: s.input_schema for n, s in deps.tools.tools.items()}
    result = validate_plan(analysis, state["query"], schemas, state.get("document_ids", []), deps.settings)
    return {"plan": result.steps, "warnings": result.warnings,
            "_detail": ", ".join(s.tool for s in result.steps) or ("calculation only" if analysis.needs_calculation else "no tools")}


# ---- retrieval --------------------------------------------------------------------------------------------

@traced("execute_tools")
async def execute_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    scope = set(state.get("document_ids", []))
    records: list[ToolCallRecord] = []
    found: list[Evidence] = []
    retrieval_ms = 0.0
    for step in state["plan"]:
        result = await deps.tools.call_tool(step.tool, step.arguments)
        retrieval_ms += result.latency_ms
        records.append(ToolCallRecord(step.tool, step.arguments, result.ok, result.summary(), result.latency_ms,
                                      result.error_code, result.error_message))
        if result.ok:
            found += evidence_from_tool(step.tool, step.arguments, result.data or {})
    if scope:  # defence in depth: never let out-of-scope documents reach the prompt
        found = [e for e in found if e.document_id is None or e.document_id in scope]
    update: dict[str, Any] = {"tool_calls": records, "candidates": merge_evidence(found), "retrieval_ms": retrieval_ms,
                              "_detail": f"{sum(r.ok for r in records)}/{len(records)} tool calls ok"}
    if records and not any(r.ok for r in records):
        update["error"] = "tool_failure"
        update["_status"] = "error"
    return update


@traced("assess_evidence")
async def assess_evidence_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    settings = _deps(config).settings
    report, kept = assess_evidence(state.get("candidates", []), min_score=settings.evidence_min_score, max_items=settings.agent_max_evidence)
    return {"assessment": report, "evidence": kept,
            "_detail": f"{report.strong_count} strong, {report.dropped_count} dropped" + ("" if report.sufficient else f" ({report.reason})")}


# ---- calculation ------------------------------------------------------------------------------------------

@traced("plan_calculation")
async def plan_calculation(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps, meter = _deps(config), Meter()
    system, user = prompts.calculation_messages(state["query"], state.get("evidence", []), state.get("calc_feedback"))
    attempts = state.get("calc_attempts", 0) + 1
    try:
        plan = await ask_json(deps, system, user, CalculationPlan, meter)
        update: dict[str, Any] = {"calc_plan": plan, "calc_feedback": None}
    except LLMOutputError as exc:
        update = {"calc_plan": None, "calc_feedback": f"Your reply was not a valid calculation plan: {exc}"}
    return {**update, "calc_attempts": attempts, "calc_ready": False, "llm_ms": meter.llm_ms, "llm_calls": meter.calls,
            "_detail": f"attempt {attempts}"}


@traced("verify_values")
async def verify_values_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    plan = state.get("calc_plan")
    if plan is None:
        return {"calc_ready": False, "_status": "error", "_detail": "no valid plan"}
    problems = verify_values(plan, state.get("evidence", []), state["query"])
    expression, expr_problems = build_expression(plan, state["query"]) if not problems else (None, [])
    problems += expr_problems
    if problems:
        return {"calc_ready": False, "calc_feedback": " ".join(problems), "_status": "error", "_detail": f"{len(problems)} problem(s)"}
    return {"calc_ready": True, "calc_expression": expression, "calc_feedback": None, "_detail": f"{len(plan.values)} values verified"}


@traced("execute_calculation")
async def execute_calculation(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    plan, expression = state["calc_plan"], state["calc_expression"]
    args = {"expression": expression, "precision": 4}
    result = await deps.tools.call_tool("calculate", args)
    record = ToolCallRecord("calculate", args, result.ok, result.summary(), result.latency_ms, result.error_code, result.error_message)
    values = [{"name": v.name, "value": v.value, "source": v.source, "quote": v.quote, "label": v.label} for v in plan.values]
    calc = CalculationRecord(plan.expression, expression, values, ok=result.ok)
    update: dict[str, Any] = {"tool_calls": [record], "retrieval_ms": result.latency_ms, "calculation": calc}
    if result.ok:
        calc.result, calc.formatted = result.data["result"], result.data["formatted"]
        update["_detail"] = f"{expression} = {calc.formatted}"
    else:
        calc.error = result.error_message
        update.update(insufficient_reason="calc_failed", insufficient_detail=result.error_message or result.error_code or "", _status="error",
                      _detail=result.error_code or "failed")
    return update


# ---- answering --------------------------------------------------------------------------------------------

@traced("generate_answer")
async def generate_answer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    evidence, calc = state.get("evidence", []), state.get("calculation")
    system, user = prompts.answer_messages(state["query"], evidence, calc)
    response = await deps.llm.complete([ChatMessage("system", system), ChatMessage("user", user)])
    text, cited, invalid = extract_citations(response.text, len(evidence))
    if not text.strip():
        raise LLMError("bad_response", "The model returned an empty answer.")
    warnings = []
    if invalid:
        warnings.append(f"Removed citation(s) to nonexistent passages: {sorted(set(invalid))}.")
    if evidence and not cited:
        warnings.append("The answer did not cite any passage.")
    calc_results = [calc.result] if calc and calc.ok and calc.result is not None else []
    flagged = ungrounded_numbers(text, [e.text for e in evidence] + [state["query"]], calc_results)
    if flagged:
        warnings.append(f"Numbers in the answer not found in the sources: {', '.join(flagged)}.")
    return {"answer": text, "cited": cited, "status": "answered", "warnings": warnings, "llm_ms": response.latency_ms, "llm_calls": 1,
            "_detail": f"{len(cited)} citation(s)"}


@traced("attach_sources")
async def attach_sources(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    evidence, cited = state.get("evidence", []), state.get("cited", [])
    chosen = [(e, True) for e in evidence if e.index in cited] or [(e, False) for e in evidence[:3]]
    sources, seen = [], set()
    for e, was_cited in chosen:
        key = (e.document_name, e.page_number, e.text[:80])
        if key in seen:
            continue
        seen.add(key)
        sources.append(_source(e, was_cited))
    return {"sources": sources, "_detail": f"{len(sources)} source(s)"}


def _source(e: Evidence, cited: bool) -> SourceRef:
    return SourceRef(e.index, e.document_name, e.page_number, e.section_title, e.text[:SNIPPET_CHARS], e.score, cited, e.document_id, e.chunk_id)


@traced("direct_answer")
async def direct_answer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    system, user = prompts.direct_messages(state["query"])
    response = await deps.llm.complete([ChatMessage("system", system), ChatMessage("user", user)])
    if not response.text.strip():
        raise LLMError("bad_response", "The model returned an empty answer.")
    return {"answer": response.text.strip(), "status": "answered", "sources": [], "llm_ms": response.latency_ms, "llm_calls": 1,
            "_detail": "no documents consulted"}


@traced("insufficient_answer")
async def insufficient_answer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Deterministic 'not enough evidence' response. No LLM call, so nothing can be invented."""
    assessment = state.get("assessment")
    reason = state.get("insufficient_reason")
    if not reason and state.get("calc_attempts") and not state.get("calc_ready"):
        reason = "calc_unverified"  # verification retries were exhausted (routers cannot write state)
    reason = reason or (assessment.reason if assessment else "no_results")
    detail = state.get("insufficient_detail") or state.get("calc_feedback") or ""
    searched = [s.arguments.get("query") or s.arguments.get("keyword") for s in state.get("plan", []) if s.arguments.get("query") or s.arguments.get("keyword")]
    searched_text = f" I searched for: {'; '.join(map(str, searched))}." if searched else ""
    weak = [e for e in state.get("candidates", []) if e.kind == "passage"][:3]
    for i, e in enumerate(weak, start=1):
        e.index = i
    if reason == "calc_unverified":
        text = f"I found relevant passages, but I could not verify the figures needed for the calculation, so I won't guess. Problem: {detail}"
    elif reason == "calc_failed":
        text = f"The calculation could not be completed: {detail}"
    elif reason == "low_relevance":
        best = state["assessment"].best_score
        text = ("I couldn't find sufficient evidence in the uploaded documents to answer this question. "
                f"The closest passages (best similarity {best:.2f}) don't appear relevant enough.{searched_text}")
    else:
        text = f"I couldn't find any content in the uploaded documents that relates to this question.{searched_text}"
    sources = [_source(e, False) for e in weak] if reason in {"low_relevance", "calc_unverified"} else []
    return {"answer": text, "status": "insufficient_evidence", "sources": sources, "insufficient_reason": reason,
            "_detail": reason}


@traced("fail_answer")
async def fail_answer(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    code = state.get("error") or "internal_error"
    return {"answer": _ERROR_MESSAGES.get(code, _GENERIC_ERROR), "status": "error", "sources": [], "_detail": code}
