import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    title: str | None
    author: str | None
    page_count: int
    chunk_count: int
    size_bytes: int
    created_at: datetime


class SectionOut(BaseModel):
    title: str
    first_page: int
    last_page: int


class DocumentDetailOut(DocumentOut):
    pdf_metadata: dict[str, Any]
    sections: list[SectionOut]


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int
