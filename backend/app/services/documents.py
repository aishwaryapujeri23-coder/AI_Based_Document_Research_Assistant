"""Read/delete operations on stored documents."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError
from app.models import Document, DocumentChunk


@dataclass(frozen=True)
class SectionInfo:
    title: str
    first_page: int
    last_page: int


def document_sections(session: Session, document_id: uuid.UUID) -> list[SectionInfo]:
    """Section titles in document order with the page range each covers."""
    rows = session.execute(
        select(DocumentChunk.section_title, func.min(DocumentChunk.page_number), func.max(DocumentChunk.page_number))
        .where(DocumentChunk.document_id == document_id, DocumentChunk.section_title.is_not(None))
        .group_by(DocumentChunk.section_title)
        .order_by(func.min(DocumentChunk.chunk_index))
    ).all()
    return [SectionInfo(title, lo, hi) for title, lo, hi in rows]


class DocumentService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self._session = session
        self._settings = settings

    def list(self, limit: int | None = None, offset: int = 0) -> list[Document]:
        stmt = select(Document).order_by(Document.created_at.desc(), Document.id).offset(offset)
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(self._session.scalars(stmt))

    def count(self) -> int:
        return self._session.scalar(select(func.count()).select_from(Document)) or 0

    def get(self, document_id: uuid.UUID) -> Document:
        document = self._session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} not found.")
        return document

    def sections(self, document_id: uuid.UUID) -> list[SectionInfo]:
        return document_sections(self._session, document_id)

    def file_path(self, document: Document):
        return self._settings.upload_dir / document.storage_name

    def delete(self, document_id: uuid.UUID) -> None:
        document = self.get(document_id)
        storage_path = self.file_path(document)
        self._session.delete(document)  # chunks are removed by ON DELETE CASCADE
        self._session.commit()
        storage_path.unlink(missing_ok=True)
