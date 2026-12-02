"""End-to-end agent evaluation: runs every question through the real agent (needs a configured LLM)."""

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from app.llm import LLMError
from evaluation import metrics as m
from evaluation.metrics import EvalItem
from evaluation.runner import Corpus, Environment, run_metadata

SUMMARY_KEYS = ["correct", "answer_correct", "citation_hit", "false_refusal", "refusal_correct", "direct_correct", "error", "ungrounded_numbers", "calculator_used"]
_UNGROUNDED = "Numbers in the answer not found in the sources"


class AgentLike(Protocol):
    async def answer(self, query: str, document_ids: list[str] | None = None, request_id: str | None = None) -> Any: ...


JudgeFn = Callable[[str, str, list[str]], Awaitable[m.JudgeVerdict | None]]


def score_item(item: EvalItem, result: Any, corpus: Corpus) -> dict[str, Any]:
    """Turn one AgentResult into a flat row of booleans/numbers (one column per metric; None = not applicable)."""
    sources = [(corpus.name_of(s.document_id) or s.document_name, s.page_number, s.cited) for s in result.sources]
    row: dict[str, Any] = {
        "id": item.id, "category": item.category, "question": item.question, "behavior": item.expected_behavior, "status": result.status,
        "answer": result.answer, "intent": result.intent, "route": result.route, "tools_used": result.tools_used,
        "tool_calls_total": len(result.tool_calls), "tool_calls_ok": sum(1 for c in result.tool_calls if c.ok),
        "total_ms": result.timings.total_ms, "retrieval_ms": result.timings.retrieval_ms, "llm_ms": result.timings.llm_ms,
        "warnings": result.warnings, "sources": [{"document": d, "page": p, "cited": c} for d, p, c in sources],
        "answer_correct": None, "citation_hit": None, "false_refusal": None, "refusal_correct": None, "direct_correct": None,
        "ungrounded_numbers": None, "calculator_used": None, "error": result.status == "error", "detail": {},
    }
    if item.expected_behavior == "answer":
        ok, detail = m.answer_correct(item, result.answer) if result.status == "answered" else (False, {"reason": result.status})
        row.update(answer_correct=ok, detail=detail, false_refusal=result.status == "insufficient_evidence",
                   ungrounded_numbers=any(w.startswith(_UNGROUNDED) for w in result.warnings) if result.status == "answered" else None)
        if item.sources:
            cited = [(d, p) for d, p, c in sources if c]
            row.update(m.citation_metrics(item, cited))
        if item.category in {"multi_step", "calculation"}:
            row["calculator_used"] = "calculate" in result.tools_used
        row["correct"] = ok
    elif item.expected_behavior == "refuse":
        row["refusal_correct"] = row["correct"] = m.refusal_correct(result.status, result.answer)
    else:
        row["direct_correct"] = row["correct"] = m.direct_correct(result.status, result.tools_used, len(result.sources), result.answer, item.forbidden_keywords)
    if result.status == "error":
        row["correct"] = False
    return row


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answer_rows = [r for r in rows if r["behavior"] == "answer"]
    calls = sum(r["tool_calls_total"] for r in rows)
    summary = {**m.aggregate(rows, ["correct", "error"]), **{k: m.aggregate(answer_rows, [k])[k] for k in ["answer_correct", "citation_hit", "false_refusal", "ungrounded_numbers"]},
               "refusal_correct": m.aggregate([r for r in rows if r["behavior"] == "refuse"], ["refusal_correct"])["refusal_correct"],
               "direct_correct": m.aggregate([r for r in rows if r["behavior"] == "direct"], ["direct_correct"])["direct_correct"],
               "calculator_used": m.aggregate([r for r in rows if r["calculator_used"] is not None], ["calculator_used"])["calculator_used"],
               "tool_success_rate": (sum(r["tool_calls_ok"] for r in rows) / calls) if calls else None, "tool_calls": calls}
    for field, label in (("total_ms", "latency"), ("retrieval_ms", "retrieval"), ("llm_ms", "llm")):
        values = [r[field] for r in rows]
        summary[f"{label}_ms"] = {"avg": m.mean(values), "p50": m.percentile(values, 50), "p95": m.percentile(values, 95)}
    judged = [r for r in rows if r.get("judge")]
    if judged:
        summary["judge"] = {"n": len(judged), "relevance": m.mean(r["judge"]["relevance"] for r in judged), "faithfulness": m.mean(r["judge"]["faithfulness"] for r in judged),
                            "failed": sum(1 for r in rows if r.get("judge_failed"))}
    return summary


async def run_agent_eval(env: Environment, agent: AgentLike, items: list[EvalItem], corpus: Corpus, dataset_sha: str, llm_info: dict[str, str],
                         tools_mode: str, judge_fn: JudgeFn | None = None, progress: Callable[[int, int, EvalItem], None] | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if progress:
            progress(index, len(items), item)
        result = await agent.answer(item.question, corpus.ids, request_id=f"eval-{item.id}")
        row = score_item(item, result, corpus)
        if judge_fn and result.status == "answered":
            try:  # one flaky judge call must not abort a long, paid run and lose every result
                verdict = await judge_fn(item.question, result.answer, [s.snippet for s in result.sources])
                row["judge_error"] = None
            except LLMError as exc:
                verdict, row["judge_error"] = None, exc.code
            row["judge"] = verdict.model_dump() if verdict else None
            row["judge_failed"] = verdict is None
        rows.append(row)
    return {
        "kind": "agent",
        "run": run_metadata(env, dataset_sha, len(items), llm=llm_info, tools=tools_mode, judge=bool(judge_fn)),
        "summary": summarise(rows),
        "by_category": {cat: {**m.aggregate(group, ["correct"]), "error": m.aggregate(group, ["error"])["error"]} for cat, group in sorted(m.group_by(rows, "category").items())},
        "failures": [{k: r[k] for k in ("id", "category", "question", "status", "answer", "detail", "warnings")} for r in rows if r.get("correct") is False],
        "items": rows,
    }
