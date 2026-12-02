"""Shared plumbing for the evaluation scripts: environment, sample-corpus ingestion, run metadata."""

import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import DuplicateDocumentError
from app.database.session import create_session_factory
from app.rag.embeddings import Embedder, build_embedder
from app.services.documents import DocumentService
from app.services.ingestion import IngestionService
from evaluation.sample_corpus import REPORTS, build_pdf

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "datasets" / "qa.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


@dataclass
class Environment:
    settings: Settings
    embedder: Embedder
    session_factory: sessionmaker[Session]


def build_environment(database_url: str | None = None, embedding_provider: str | None = None, **overrides: Any) -> Environment:
    updates: dict[str, Any] = {"upload_dir": Path(tempfile.mkdtemp(prefix="eval_uploads_")), **overrides}
    if database_url:
        updates["database_url"] = database_url
    if embedding_provider:
        updates["embedding_provider"] = embedding_provider
    settings = Settings().model_copy(update=updates)
    return Environment(settings, build_embedder(settings), create_session_factory(settings.database_url))


@dataclass
class Corpus:
    name_to_id: dict[str, str]  # logical filename (as used in the dataset) -> document id

    @property
    def ids(self) -> list[str]:
        return list(self.name_to_id.values())

    def name_of(self, document_id: str | None) -> str | None:
        return next((n for n, i in self.name_to_id.items() if i == document_id), None)


@contextmanager
def ingested_corpus(session: Session, embedder: Embedder, settings: Settings, keep: bool = False) -> Iterator[Corpus]:
    """Ingest the sample reports (reusing identical ones already present) and remove only what we added."""
    ingestion, documents = IngestionService(session, embedder, settings), DocumentService(session, settings)
    ids: dict[str, str] = {}
    created: list[str] = []
    for report in REPORTS:
        try:
            ids[report.filename] = str(ingestion.ingest(report.filename, build_pdf(report)).id)
            created.append(ids[report.filename])
        except DuplicateDocumentError as exc:
            ids[report.filename] = exc.existing_id
    try:
        yield Corpus(ids)
    finally:
        if not keep:
            import uuid
            for doc_id in created:
                documents.delete(uuid.UUID(doc_id))


def run_metadata(env: Environment, dataset_sha: str, n_questions: int, **extra: Any) -> dict[str, Any]:
    s = env.settings
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": sys.version.split()[0], "dataset_sha256": dataset_sha,
        "n_questions": n_questions,
        "embedder": {"provider": s.embedding_provider, "model": env.embedder.name, "dimension": env.embedder.dimension},
        "chunking": {"target_words": s.chunk_target_words, "max_words": s.chunk_max_words, "overlap_words": s.chunk_overlap_words, "min_words": s.chunk_min_words},
        "evidence_min_score": s.evidence_min_score, **extra,
    }
