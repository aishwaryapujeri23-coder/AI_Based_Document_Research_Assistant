#!/usr/bin/env python3
"""Retrieval evaluation (no LLM needed).

    python evaluation/scripts/eval_retrieval.py                       # uses your .env (DATABASE_URL, EMBEDDING_*)
    python evaluation/scripts/eval_retrieval.py --label minilm --k 5
Ingests the fictional sample reports (reusing them if already present), evaluates, then removes what it added.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from evaluation.metrics import dataset_sha256, load_dataset  # noqa: E402
from evaluation.report import retrieval_markdown, svg_bar_chart, write_outputs  # noqa: E402
from evaluation.retrieval_eval import run_retrieval_eval  # noqa: E402
from evaluation.runner import DEFAULT_DATASET, RESULTS_DIR, build_environment, ingested_corpus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--label", help="result file name (default: derived from the embedder)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--database-url")
    parser.add_argument("--embedding-provider", choices=["sentence_transformers", "hashing"])
    parser.add_argument("--keep-corpus", action="store_true", help="leave the sample documents in the database")
    args = parser.parse_args()

    env = build_environment(args.database_url, args.embedding_provider)
    items = load_dataset(args.dataset)
    with env.session_factory() as session, ingested_corpus(session, env.embedder, env.settings, keep=args.keep_corpus) as corpus:
        results = run_retrieval_eval(env, session, items, corpus, dataset_sha256(args.dataset), k=args.k)

    test_embedder = env.settings.embedding_provider == "hashing"
    caveat = ("Produced with the lexical TEST embedder (feature hashing). It measures word overlap, not meaning, so these numbers are NOT representative "
              "of the production embedder. Re-run with EMBEDDING_PROVIDER=sentence_transformers for real results.") if test_embedder else ""
    label = args.label or f"retrieval_{'hashing-test-embedder' if test_embedder else re.sub(r'[^A-Za-z0-9.-]+', '-', env.embedder.name.split('/')[-1])}"
    summary = results["summary"]
    chart = svg_bar_chart(f"Retrieval ({env.embedder.name})", {"hit@1": summary["hit@1"], "hit@3": summary["hit@3"], "hit@5": summary["hit@5"], "page recall@5": summary["page_recall@5"]})
    for path in write_outputs(args.out, label, results, retrieval_markdown(results, caveat), chart):
        print("wrote", path)
    print(f"hit@1={summary['hit@1']:.3f} hit@5={summary['hit@5']:.3f} MRR={summary['rr']:.3f} over {summary['n']} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
