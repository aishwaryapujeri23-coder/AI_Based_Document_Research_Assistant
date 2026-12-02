"""search_documents: semantic search over ingested documents (the RAG retrieval step)."""

import time
import uuid
from typing import Annotated

from pydantic import Field

from app.rag.retriever import PgVectorRetriever
from mcp_server.context import ToolContext
from mcp_server.tools.base import Envelope, ToolDefinition, ToolError, ok, tool_boundary


def build(ctx: ToolContext) -> ToolDefinition:
    @tool_boundary("search_documents")
    def search_documents(
        query: Annotated[str, Field(min_length=1, max_length=500, description="Natural-language search query.")],
        top_k: Annotated[int, Field(ge=1, le=20, description="Number of passages to return.")] = 5,
        document_ids: Annotated[
            list[uuid.UUID] | None,
            Field(max_length=20, description="Restrict the search to these documents. Omit to search all."),
        ] = None,
        min_score: Annotated[
            float | None, Field(ge=-1, le=1, description="Drop passages with cosine similarity below this value.")
        ] = None,
    ) -> Envelope:
        if not query.strip():
            raise ToolError("invalid_argument", "query must not be blank.")
        started = time.perf_counter()
        with ctx.session() as session:
            hits = PgVectorRetriever(session, ctx.embedder).retrieve(
                query.strip(), top_k=top_k, document_ids=document_ids, min_score=min_score
            )
        return ok(
            {
                "query": query.strip(),
                "count": len(hits),
                "retrieval_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "results": [hit.to_dict() for hit in hits],
            }
        )

    return ToolDefinition(
        name="search_documents",
        description=(
            "Semantic search over the uploaded documents. Returns the most relevant passages with "
            "document name, page number, section title and similarity score. Use this to find facts, "
            "figures and explanations before answering questions about document content."
        ),
        fn=search_documents,
    )
