"""Plan validation: the LLM *proposes* tool calls, this module decides what actually runs.

Guarantees for every executed step:
  * the tool is on the retrieval allow-list AND advertised by the MCP server
  * arguments validate against the tool's real JSON Schema
  * document scope comes from the request, never from model-invented ids
  * limits (steps, top_k) are enforced
`calculate` is deliberately not plannable here: it runs later, fed only with verified values.
"""

import copy
import uuid
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from app.agents.schemas import Intent, QueryAnalysis, ToolStep
from app.core.config import Settings

RETRIEVAL_TOOLS = frozenset({"search_documents", "get_document_metadata", "query_document_database"})
_TEXT_INTENTS = {Intent.document_qa, Intent.summarization, Intent.multi_step}


@dataclass
class PlanResult:
    steps: list[ToolStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_uuid(value: Any) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except ValueError:
        return False


def _normalise_arguments(step: ToolStep, query: str, scope: list[str], settings: Settings) -> dict[str, Any]:
    args = copy.deepcopy(step.arguments)
    if step.tool == "search_documents":
        args["query"] = str(args.get("query") or query).strip()[:500] or query[:500]
        top_k = args.get("top_k", settings.agent_top_k)
        args["top_k"] = max(1, min(int(top_k) if isinstance(top_k, (int, float)) else settings.agent_top_k, settings.agent_top_k_max))
        args.pop("min_score", None)  # relevance threshold is applied by the agent, not the model
        args.pop("document_ids", None)
        if scope:
            args["document_ids"] = scope
    else:
        doc = args.get("document_id")
        if scope:
            if doc not in scope:
                args.pop("document_id", None)
                if len(scope) == 1:
                    args["document_id"] = scope[0]  # multi-document scopes are enforced by filtering evidence afterwards
        elif doc is not None and not _is_uuid(doc):
            args.pop("document_id", None)
    return args


def validate_plan(
    analysis: QueryAnalysis, query: str, schemas: dict[str, dict[str, Any]], scope: list[str], settings: Settings
) -> PlanResult:
    result = PlanResult()
    seen: set[str] = set()
    for step in analysis.steps:
        if step.tool not in RETRIEVAL_TOOLS:
            result.warnings.append(f"Dropped step: tool '{step.tool}' is not an allowed retrieval tool.")
            continue
        if step.tool not in schemas:
            result.warnings.append(f"Dropped step: tool '{step.tool}' is not available on the tool server.")
            continue
        if len(result.steps) >= settings.agent_max_steps:
            result.warnings.append(f"Dropped step: limit of {settings.agent_max_steps} tool calls reached.")
            continue
        try:
            args = _normalise_arguments(step, query, scope, settings)
        except (TypeError, ValueError):
            result.warnings.append(f"Dropped step: invalid arguments for '{step.tool}'.")
            continue
        errors = sorted(Draft202012Validator(schemas[step.tool]).iter_errors(args), key=lambda e: list(e.path))
        if errors:
            result.warnings.append(f"Dropped step: arguments for '{step.tool}' failed validation ({errors[0].message[:120]}).")
            continue
        fingerprint = f"{step.tool}:{sorted(args.items(), key=lambda kv: kv[0])}"
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        result.steps.append(ToolStep(tool=step.tool, arguments=args, purpose=step.purpose[:200]))

    needs_documents = analysis.intent in _TEXT_INTENTS or (analysis.intent == Intent.metadata)
    if not result.steps and needs_documents:
        fallback = ToolStep(tool="get_document_metadata", purpose="default for metadata question") if analysis.intent == Intent.metadata \
            else ToolStep(tool="search_documents", arguments={"query": query[:500], "top_k": settings.agent_top_k}, purpose="default retrieval")
        args = _normalise_arguments(fallback, query, scope, settings)
        if fallback.tool in schemas:
            result.steps.append(ToolStep(tool=fallback.tool, arguments=args, purpose=fallback.purpose))
            result.warnings.append("No valid retrieval step was planned; used a default one.")
    return result
