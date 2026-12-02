"""Retrieval evaluation. No LLM involved: it measures the embedder + chunker + pgvector pipeline on its own.

The raw question is used as the search query. The real agent rewrites queries with the LLM, so these numbers are a
baseline for the retrieval layer, not for the whole system (use agent_eval for that).
"""

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.rag.retriever import PgVectorRetriever
from evaluation.metrics import EvalItem, Ranked, aggregate, group_by, retrieval_metrics, threshold_sweep
from evaluation.runner import Corpus, Environment, run_metadata

KS = (1, 3, 5)
SUMMARY_KEYS = ["hit@1", "hit@3", "hit@5", "rr", "page_recall@5", "precision@5"]
THRESHOLDS = [round(0.05 * i, 2) for i in range(0, 13)]


def run_retrieval_eval(env: Environment, session: Session, items: list[EvalItem], corpus: Corpus, dataset_sha: str, k: int = 5) -> dict[str, Any]:
    retriever = PgVectorRetriever(session, env.embedder)

    def rank(question: str) -> list[Ranked]:
        return [Ranked(corpus.name_of(r.document_id) or r.document_name, r.page_number, r.text, r.score)
                for r in retriever.retrieve(question, top_k=max(k, max(KS)), document_ids=[uuid.UUID(i) for i in corpus.ids])]

    rows: list[dict[str, Any]] = []
    positive_scores: list[float | None] = []
    negative_scores: list[float | None] = []
    for item in items:
        ranked = rank(item.question)
        if item.has_retrieval_target:
            metrics = retrieval_metrics(item, ranked, KS)
            positive_scores.append(metrics["best_relevant_score"])
            rows.append({"id": item.id, "category": item.category, "question": item.question, **metrics,
                         "top_results": [{"rank": i, "document": c.document, "page": c.page, "score": c.score,
                                          "relevant": retrieval_metrics(item, [c], (1,))["hit@1"]} for i, c in enumerate(ranked[:3], start=1)]})
        elif item.expected_behavior == "refuse":
            negative_scores.append(ranked[0].score if ranked else None)

    by_category = {cat: aggregate(group, SUMMARY_KEYS) for cat, group in sorted(group_by(rows, "category").items())}
    return {
        "kind": "retrieval",
        "run": run_metadata(env, dataset_sha, len(items), top_k=k, retrieval_questions=len(rows), unanswerable_questions=len(negative_scores)),
        "summary": aggregate(rows, SUMMARY_KEYS),
        "by_category": by_category,
        "threshold_sweep": threshold_sweep(positive_scores, negative_scores, THRESHOLDS),
        "unanswerable_top_scores": negative_scores,
        "misses": [{"id": r["id"], "question": r["question"], "top_results": r["top_results"]} for r in rows if not r["hit@5"]],
        "items": rows,
    }
