"""Render evaluation results as Markdown tables and a dependency-free SVG bar chart."""

import json
from html import escape
from pathlib import Path
from typing import Any


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def _ms(v: float | None) -> str:
    return "–" if v is None else (f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms")


def _num(v: float | None, digits: int = 3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _run_block(run: dict[str, Any]) -> list[str]:
    lines = ["## Run configuration", "", "| | |", "|---|---|"]
    lines += [f"| Time (UTC) | {run['timestamp_utc']} |", f"| Dataset sha256 | `{run['dataset_sha256'][:16]}…` ({run['n_questions']} questions) |",
              f"| Embedder | `{run['embedder']['provider']}` / `{run['embedder']['model']}` ({run['embedder']['dimension']}d) |",
              f"| Evidence threshold | {run['evidence_min_score']} |"]
    if "llm" in run:
        lines.append(f"| LLM | `{run['llm']['provider']}` / `{run['llm']['model']}` |")
        lines.append(f"| Tools / judge | {run['tools']} / {'on' if run['judge'] else 'off'} |")
    return lines + [""]


def retrieval_markdown(r: dict[str, Any], caveat: str = "") -> str:
    s = r["summary"]
    out = ["# Retrieval evaluation", ""]
    if caveat:
        out += [f"> **{caveat}**", ""]
    out += _run_block(r["run"])
    out += ["## Summary", "", f"Questions with a retrieval target: **{s['n']}**", "", "| hit@1 | hit@3 | hit@5 | MRR | page recall@5 | precision@5 |", "|---|---|---|---|---|---|",
            f"| {_pct(s['hit@1'])} | {_pct(s['hit@3'])} | {_pct(s['hit@5'])} | {_num(s['rr'])} | {_pct(s['page_recall@5'])} | {_pct(s['precision@5'])} |", "",
            "## By category", "", "| Category | n | hit@1 | hit@5 | MRR |", "|---|---|---|---|---|"]
    out += [f"| {c} | {v['n']} | {_pct(v['hit@1'])} | {_pct(v['hit@5'])} | {_num(v['rr'])} |" for c, v in r["by_category"].items()]
    out += ["", "## Evidence-threshold sweep", "",
            "Pass rate = answerable questions whose best *relevant* chunk scores at least the threshold; refusal rate = unanswerable questions whose best chunk scores below it. "
            "Pick the threshold that balances the two for your embedder, and set `EVIDENCE_MIN_SCORE` to it.", "",
            "| Threshold | Answerable pass rate | Unanswerable refusal rate | Balanced |", "|---|---|---|---|"]
    out += [f"| {t['threshold']:.2f} | {_pct(t['answerable_pass_rate'])} | {_pct(t['unanswerable_refusal_rate'])} | {_pct(t['balanced'])} |" for t in r["threshold_sweep"]]
    if r["misses"]:
        out += ["", f"## Misses (no relevant chunk in the top {r['run']['top_k']})", ""]
        for miss in r["misses"]:
            top = ", ".join(f"p{x['page']} {x['score']}" for x in miss["top_results"])
            out.append(f"- `{miss['id']}` {miss['question']}  → top: {top}")
    return "\n".join(out) + "\n"


def agent_markdown(r: dict[str, Any]) -> str:
    s = r["summary"]
    out = ["# Agent evaluation", ""] + _run_block(r["run"])
    out += ["## Summary", "", "| Metric | Value |", "|---|---|",
            f"| Overall accuracy (all behaviours) | {_pct(s['correct'])} |", f"| Answer correctness (answerable) | {_pct(s['answer_correct'])} |",
            f"| Citation hit rate | {_pct(s['citation_hit'])} |", f"| False refusal rate (answerable but refused) | {_pct(s['false_refusal'])} |",
            f"| Correct refusal of unanswerable | {_pct(s['refusal_correct'])} |", f"| Correct handling of out-of-scope | {_pct(s['direct_correct'])} |",
            f"| Answers with ungrounded numbers | {_pct(s['ungrounded_numbers'])} |", f"| Calculator used on calculation questions | {_pct(s['calculator_used'])} |",
            f"| Tool execution success | {_pct(s['tool_success_rate'])} ({s['tool_calls']} calls) |", f"| Error rate | {_pct(s['error'])} |",
            f"| Latency avg / p50 / p95 | {_ms(s['latency_ms']['avg'])} / {_ms(s['latency_ms']['p50'])} / {_ms(s['latency_ms']['p95'])} |",
            f"| Retrieval avg | {_ms(s['retrieval_ms']['avg'])} |", f"| LLM avg | {_ms(s['llm_ms']['avg'])} |"]
    if "judge" in s:
        j = s["judge"]
        out += [f"| LLM-judge relevance (1-5) | {_num(j['relevance'], 2)} (n={j['n']}, failed={j['failed']}) |", f"| LLM-judge faithfulness (1-5) | {_num(j['faithfulness'], 2)} |"]
    out += ["", "## Accuracy by category", "", "| Category | n | Accuracy | Errors |", "|---|---|---|---|"]
    out += [f"| {c} | {v['n']} | {_pct(v['correct'])} | {_pct(v['error'])} |" for c, v in r["by_category"].items()]
    if r["failures"]:
        out += ["", "## Failures", ""]
        for f in r["failures"]:
            out += [f"- `{f['id']}` ({f['category']}) {f['question']}", f"  - status `{f['status']}`, detail `{json.dumps(f['detail'])}`", f"  - answer: {f['answer'][:240]!r}"]
    return "\n".join(out) + "\n"


def svg_bar_chart(title: str, values: dict[str, float | None], width: int = 640) -> str:
    """Horizontal bars for rates in [0, 1]."""
    rows = [(k, v) for k, v in values.items() if v is not None]
    row_h, left, top = 26, 170, 40
    height = top + row_h * len(rows) + 16
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{escape(title)}" font-family="sans-serif" font-size="13">',
             f'<text x="8" y="22" font-size="15" font-weight="bold">{escape(title)}</text>']
    for i, (label, value) in enumerate(rows):
        y = top + i * row_h
        bar = max(1.0, (width - left - 70) * value)
        parts += [f'<text x="8" y="{y + 15}">{escape(label)}</text>', f'<rect x="{left}" y="{y}" width="{bar:.1f}" height="18" rx="3" fill="#2556d9"/>',
                  f'<text x="{left + bar + 6:.1f}" y="{y + 14}">{value * 100:.0f}%</text>']
    return "\n".join(parts + ["</svg>"]) + "\n"


def write_outputs(directory: Path, name: str, results: dict[str, Any], markdown: str, chart: str | None = None) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{name}.json", directory / f"{name}.md"]
    paths[0].write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths[1].write_text(markdown, encoding="utf-8")
    if chart:
        paths.append(directory / f"{name}.svg")
        paths[-1].write_text(chart, encoding="utf-8")
    return paths
