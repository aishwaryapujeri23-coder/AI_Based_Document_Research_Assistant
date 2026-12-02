import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="The user's question.")
    document_ids: list[uuid.UUID] | None = Field(
        default=None, max_length=20, description="Restrict the search to these documents. Omit to search everything."
    )


class QueryHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request_id: str | None
    query: str
    status: str | None
    intent: str | None
    route: str | None
    tools_used: list[str]
    retrieval_count: int
    total_latency_ms: float | None
    created_at: datetime


class QueryHistoryOut(BaseModel):
    items: list[QueryHistoryItem]
