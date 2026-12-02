"""query_document_database: read-only, allow-listed queries over the document store.

The model never writes SQL. It picks a named query and supplies typed parameters; each query is
an ORM statement with bound parameters, executed in a READ ONLY transaction.
"""

import uuid
from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from mcp_server.context import ToolContext
from mcp_server.tools.base import Envelope, ToolDefinition, ToolError, ok, tool_boundary

QueryName = Literal["list_documents", "document_stats", "find_sections", "chunks_on_page", "search_text"]
SNIPPET_RADIUS = 120


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _require(value: Any, name: str, query: str) -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ToolError("invalid_argument", f"'{name}' is required for query '{query}'.")
    return value


def _list_documents(s: Session, limit: int, **_: Any) -> dict[str, Any]:
    rows = s.execute(select(Document).order_by(Document.created_at.desc()).limit(limit)).scalars()
    return {"documents": [
        {"document_id": str(d.id), "filename": d.filename, "page_count": d.page_count, "chunk_count": d.chunk_count}
        for d in rows
    ]}


def _document_stats(s: Session, document_id: uuid.UUID | None, **_: Any) -> dict[str, Any]:
    stmt = select(
        func.count(func.distinct(DocumentChunk.document_id)),
        func.count(DocumentChunk.id),
        func.coalesce(func.sum(DocumentChunk.word_count), 0),
        func.count(func.distinct(DocumentChunk.page_number)),
    )
    if document_id:
        stmt = stmt.where(DocumentChunk.document_id == document_id)
    docs, chunks, words, pages_with_text = s.execute(stmt).one()
    return {"documents": docs, "chunks": chunks, "total_words": int(words), "pages_with_text": pages_with_text}


def _find_sections(s: Session, keyword: str | None, document_id: uuid.UUID | None, limit: int, **_: Any) -> dict[str, Any]:
    keyword = _require(keyword, "keyword", "find_sections")
    stmt = (
        select(Document.filename, DocumentChunk.section_title, func.min(DocumentChunk.page_number), func.max(DocumentChunk.page_number), Document.id)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.section_title.ilike(f"%{_escape_like(keyword.strip())}%", escape="\\"))
        .group_by(Document.filename, DocumentChunk.section_title, Document.id)
        .order_by(Document.filename, func.min(DocumentChunk.chunk_index))  # document order, deterministic
        .limit(limit)
    )
    if document_id:
        stmt = stmt.where(DocumentChunk.document_id == document_id)
    return {"sections": [
        {"document": f, "document_id": str(doc_id), "section_title": t, "first_page": lo, "last_page": hi}
        for f, t, lo, hi, doc_id in s.execute(stmt)
    ]}


def _chunks_on_page(s: Session, document_id: uuid.UUID | None, page_number: int | None, limit: int, **_: Any) -> dict[str, Any]:
    _require(document_id, "document_id", "chunks_on_page")
    _require(page_number, "page_number", "chunks_on_page")
    rows = s.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id, DocumentChunk.page_number == page_number)
        .order_by(DocumentChunk.chunk_index)
        .limit(limit)
    ).all()
    filename = s.scalar(select(Document.filename).where(Document.id == document_id))
    return {"document": filename, "document_id": str(document_id), "page_number": page_number, "chunks": [
        {"chunk_id": str(c.id), "section_title": c.section_title, "text": c.text} for c in rows
    ]}


def _snippet(text: str, keyword: str) -> str:
    at = text.lower().find(keyword.lower())
    lo, hi = max(0, at - SNIPPET_RADIUS), min(len(text), at + len(keyword) + SNIPPET_RADIUS)
    return ("…" if lo else "") + text[lo:hi].replace("\n", " ") + ("…" if hi < len(text) else "")


def _search_text(s: Session, keyword: str | None, document_id: uuid.UUID | None, limit: int, **_: Any) -> dict[str, Any]:
    """Exact (case-insensitive) phrase match: complements semantic search for figures like '4,210'."""
    keyword = _require(keyword, "keyword", "search_text").strip()
    stmt = (
        select(Document.filename, DocumentChunk)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.text.ilike(f"%{_escape_like(keyword)}%", escape="\\"))
        .order_by(Document.filename, DocumentChunk.page_number, DocumentChunk.chunk_index)
        .limit(limit)
    )
    if document_id:
        stmt = stmt.where(DocumentChunk.document_id == document_id)
    return {"matches": [
        {"document": f, "document_id": str(c.document_id), "page_number": c.page_number,
         "section_title": c.section_title, "snippet": _snippet(c.text, keyword)}
        for f, c in s.execute(stmt)
    ]}


_QUERIES: dict[str, Callable[..., dict[str, Any]]] = {
    "list_documents": _list_documents,
    "document_stats": _document_stats,
    "find_sections": _find_sections,
    "chunks_on_page": _chunks_on_page,
    "search_text": _search_text,
}


def build(ctx: ToolContext) -> ToolDefinition:
    @tool_boundary("query_document_database")
    def query_document_database(
        query_name: Annotated[QueryName, Field(description="Which predefined read-only query to run.")],
        document_id: Annotated[uuid.UUID | None, Field(description="Limit to one document (required for chunks_on_page).")] = None,
        keyword: Annotated[str | None, Field(max_length=100, description="Text to look for (find_sections, search_text).")] = None,
        page_number: Annotated[int | None, Field(ge=1, le=10_000, description="1-based page (chunks_on_page).")] = None,
        limit: Annotated[int, Field(ge=1, le=50, description="Maximum rows to return.")] = 20,
    ) -> Envelope:
        with ctx.session() as session:
            data = _QUERIES[query_name](
                session, document_id=document_id, keyword=keyword, page_number=page_number, limit=limit
            )
        return ok({"query_name": query_name, **data})

    return ToolDefinition(
        name="query_document_database",
        description=(
            "Run a predefined READ-ONLY query on the document database. query_name is one of: "
            "list_documents; document_stats (counts, optionally for one document); find_sections "
            "(keyword -> section titles and pages); chunks_on_page (document_id + page_number -> text on "
            "that page); search_text (keyword -> exact phrase matches with page numbers; best for "
            "specific figures, names or terms)."
        ),
        fn=query_document_database,
    )
