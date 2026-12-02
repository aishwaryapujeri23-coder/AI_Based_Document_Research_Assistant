"""PDF text extraction that preserves page numbers."""

import io
from dataclasses import dataclass, field

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import DocumentProcessingError, DocumentValidationError


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based
    text: str


@dataclass
class ExtractedDocument:
    pages: list[PageText]
    page_count: int
    metadata: dict[str, str] = field(default_factory=dict)


def extract_pdf(data: bytes, max_pages: int = 600) -> ExtractedDocument:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentValidationError("Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentProcessingError("The PDF contains no pages.")
        if page_count > max_pages:
            raise DocumentValidationError(f"PDF has {page_count} pages; the limit is {max_pages}.")
        pages = [PageText(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        raw_meta = reader.metadata or {}
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise DocumentProcessingError("The file is not a readable PDF.") from exc

    metadata = {
        key.lstrip("/"): str(value)[:512]
        for key, value in dict(raw_meta).items()
        if value is not None
    }
    return ExtractedDocument(pages=pages, page_count=page_count, metadata=metadata)
