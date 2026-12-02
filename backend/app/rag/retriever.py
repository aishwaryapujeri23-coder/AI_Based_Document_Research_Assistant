"""Retrieval layer. `Retriever` is the interface the agent and MCP tools depend on."""

import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.rag.embeddings import Embedder


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    section_title: str | None
    chunk_index: int
    text: str
    score: float  # cosine similarity in [-1, 1]; higher is closer

    def to_dict(self) -> dict:
        return asdict(self)


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]: ...


class PgVectorRetriever:
    """Cosine-similarity search over pgvector (served by the HNSW index)."""

    def __init__(self, session: Session, embedder: Embedder) -> None:
        self._session = session
        self._embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip() or top_k < 1:
            return []
        distance = DocumentChunk.embedding.cosine_distance(self._embedder.embed_query(query))
        stmt = (
            select(DocumentChunk, Document.filename, distance.label("distance"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .order_by(distance)
            .limit(top_k)
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

        results = []
        for chunk, filename, dist in self._session.execute(stmt):
            score = 1.0 - float(dist)
            if min_score is not None and score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk.id),
                    document_id=str(chunk.document_id),
                    document_name=filename,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        return results
