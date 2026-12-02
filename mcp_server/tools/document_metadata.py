"""get_document_metadata: document details and a section -> pages map."""

import uuid
from typing import Annotated, Any

from pydantic import Field
from sqlalchemy import select

from app.models import Document
from app.services.documents import document_sections
from mcp_server.context import ToolContext
from mcp_server.tools.base import Envelope, ToolDefinition, ToolError, ok, tool_boundary


def _summary(doc: Document) -> dict[str, Any]:
    return {
        "document_id": str(doc.id),
        "filename": doc.filename,
        "title": doc.title,
        "author": doc.author,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "uploaded_at": doc.created_at.isoformat() if doc.created_at else None,
    }


def build(ctx: ToolContext) -> ToolDefinition:
    @tool_boundary("get_document_metadata")
    def get_document_metadata(
        document_id: Annotated[
            uuid.UUID | None, Field(description="Document to describe. Omit to list every document.")
        ] = None,
    ) -> Envelope:
        with ctx.session() as session:
            if document_id is None:
                docs = session.scalars(select(Document).order_by(Document.created_at.desc())).all()
                return ok({"count": len(docs), "documents": [_summary(d) for d in docs]})

            doc = session.get(Document, document_id)
            if doc is None:
                raise ToolError("not_found", f"No document with id {document_id}.")

            sections = document_sections(session, doc.id)
            return ok(
                {
                    **_summary(doc),
                    "pdf_metadata": doc.pdf_metadata,
                    "sections": [{"title": x.title, "first_page": x.first_page, "last_page": x.last_page} for x in sections],
                }
            )

    return ToolDefinition(
        name="get_document_metadata",
        description=(
            "Get metadata about documents: title, author, page count, and a map of section titles to page "
            "numbers (useful for 'which section/page covers X?'). Omit document_id to list all documents."
        ),
        fn=get_document_metadata,
    )
