#!/usr/bin/env python3
"""End-to-end agent evaluation. Requires a configured LLM (GROQ_API_KEY / GROQ_MODEL in .env); makes real API calls.

    python evaluation/scripts/eval_agent.py                    # in-process tools (no MCP server needed)
    python evaluation/scripts/eval_agent.py --tools mcp        # use the running MCP server (MCP_SERVER_URL)
    python evaluation/scripts/eval_agent.py --judge --limit 10
Nothing is written to query_history. Exits with code 2 (and writes no results) if the LLM is not configured.
"""

import argparse
import asyncio
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app.llm import LLMError, build_llm_client  # noqa: E402
from app.mcp.client import MCPToolClient  # noqa: E402
from app.services.agent_service import AgentService  # noqa: E402
from evaluation import metrics  # noqa: E402
from evaluation.agent_eval import run_agent_eval  # noqa: E402
from evaluation.report import agent_markdown, svg_bar_chart, write_outputs  # noqa: E402
from evaluation.runner import DEFAULT_DATASET, RESULTS_DIR, build_environment, ingested_corpus  # noqa: E402
from mcp_server.context import ToolContext  # noqa: E402
from mcp_server.inmemory import InMemoryToolClient  # noqa: E402


async def run(args: argparse.Namespace) -> int:
    logging.getLogger().setLevel(logging.WARNING)  # keep httpx/MCP/agent INFO chatter out of the progress output
    env = build_environment(args.database_url, args.embedding_provider)
    try:
        llm = build_llm_client(env.settings)
    except LLMError as exc:
        print(f"Cannot run the agent evaluation: {exc.message}", file=sys.stderr)
        print("No results were written. (Use eval_retrieval.py for an LLM-free evaluation.)", file=sys.stderr)
        return 2

    items = metrics.load_dataset(args.dataset)
    if args.categories:
        items = [i for i in items if i.category in args.categories]
    if args.limit:
        items = items[: args.limit]
    tool_client = InMemoryToolClient(ToolContext(env.settings, env.embedder, env.session_factory)) if args.tools == "inprocess" else MCPToolClient(env.settings)

    with env.session_factory() as session, ingested_corpus(session, env.embedder, env.settings, keep=args.keep_corpus) as corpus:
        agent = AgentService(session, llm, tool_client, env.settings, persist=False)
        judge_fn = (lambda q, a, ev: metrics.judge(llm, q, a, ev)) if args.judge else None
        results = await run_agent_eval(env, agent, items, corpus, metrics.dataset_sha256(args.dataset), {"provider": llm.provider, "model": llm.model}, args.tools, judge_fn,
                                       progress=lambda i, n, item: print(f"[{i}/{n}] {item.id}: {item.question[:70]}", flush=True))
    if hasattr(llm, "aclose"):
        await llm.aclose()

    label = args.label or f"agent_{re.sub(r'[^A-Za-z0-9.-]+', '-', llm.model)}"
    summary = results["summary"]
    chart = svg_bar_chart(f"Accuracy by category ({llm.model})", {c: v["correct"] for c, v in results["by_category"].items()})
    for path in write_outputs(args.out, label, results, agent_markdown(results), chart):
        print("wrote", path)
    print(f"overall accuracy {summary['correct']:.3f}; answer correctness {summary['answer_correct']:.3f}; errors {summary['error']:.3f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--label")
    parser.add_argument("--tools", choices=["inprocess", "mcp"], default="inprocess")
    parser.add_argument("--judge", action="store_true", help="add LLM-as-judge relevance/faithfulness scores (extra API calls; noisy, self-preferring)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--database-url")
    parser.add_argument("--embedding-provider", choices=["sentence_transformers", "hashing"])
    parser.add_argument("--keep-corpus", action="store_true")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
