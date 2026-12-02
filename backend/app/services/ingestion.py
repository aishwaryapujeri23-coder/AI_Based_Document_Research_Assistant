"""Upload validation + the ingestion pipeline: validate -> extract -> clean -> chunk -> embed -> store."""

import hashlib
import logging
import re
import uuid
from pathlib import PurePosixPath, PureWindowsPath

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    DocumentProcessingError,
    DocumentValidationError,
    DuplicateDocumentError,
)
from app.models import Document, DocumentChunk
from app.rag.chunking import ChunkingConfig, StructureAwareChunker
from app.rag.cleaning import clean_pages
from app.rag.embeddings import Embedder
from app.rag.extraction import extract_pdf

from app.services.documents import DocumentService  # noqa: F401  (re-exported for backwards compatibility)

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ \-()]")


def sanitize_filename(raw: str) -> str:
    """Return a display-safe filename: no path components, restricted charset, .pdf extension."""
    name = PureWindowsPath(PurePosixPath(raw or "").name).name  # strip both / and \ paths
    stem = _UNSAFE_CHARS.sub("_", name.rsplit(".", 1)[0]).strip(" ._")[:120]
    return f"{stem or 'document'}.pdf"


def validate_upload(filename: str, data: bytes, max_bytes: int) -> None:
    if not (filename or "").lower().endswith(".pdf"):
        raise UnsupportedFileTypeError("Only .pdf files are supported.")
    if not data:
        raise DocumentValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise FileTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    if not data.startswith(_PDF_MAGIC):  # don't trust the extension or client-supplied content type
        raise UnsupportedFileTypeError("The file content is not a valid PDF.")


class IngestionService:
    def __init__(self, session: Session, embedder: Embedder, settings: Settings) -> None:
        self._session = session
        self._embedder = embedder
        self._settings = settings
        self._chunker = StructureAwareChunker(
            ChunkingConfig(
                target_words=settings.chunk_target_words,
                max_words=settings.chunk_max_words,
                overlap_words=settings.chunk_overlap_words,
                min_words=settings.chunk_min_words,
            )
        )

    def ingest(self, filename: str, data: bytes) -> Document:
        validate_upload(filename, data, self._settings.max_upload_bytes)
        content_hash = hashlib.sha256(data).hexdigest()

        existing = self._session.scalar(select(Document).where(Document.content_hash == content_hash))
        if existing:
            raise DuplicateDocumentError(str(existing.id), existing.filename)

        extracted = extract_pdf(data, max_pages=self._settings.max_pdf_pages)
        pages = clean_pages(extracted.pages)
        chunks = self._chunker.chunk(pages)
        if not chunks:
            raise DocumentProcessingError(
                "No extractable text found. Scanned/image-only PDFs need OCR, which is not supported."
            )

        embeddings = self._embedder.embed_documents([c.embedding_text for c in chunks])

        doc_id = uuid.uuid4()
        storage_name = f"{doc_id}.pdf"
        document = Document(
            id=doc_id,
            filename=sanitize_filename(filename),
            storage_name=storage_name,
            content_hash=content_hash,
            size_bytes=len(data),
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            title=extracted.metadata.get("Title"),
            author=extracted.metadata.get("Author"),
            pdf_metadata=extracted.metadata,
        )
        document.chunks = [
            DocumentChunk(
                document_id=doc_id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                section_title=c.section_title,
                text=c.text,
                word_count=c.word_count,
                embedding=vector,
            )
            for c, vector in zip(chunks, embeddings)
        ]

        path = self._settings.upload_dir / storage_name
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)
        try:
            path.write_bytes(data)
            self._session.add(document)
            self._session.commit()
        except Exception:
            self._session.rollback()
            path.unlink(missing_ok=True)  # never leave an orphaned file behind
            raise
        logger.info("document_ingested", extra={"document_id": str(doc_id), "pages": extracted.page_count, "chunks": len(chunks)})
        return document
