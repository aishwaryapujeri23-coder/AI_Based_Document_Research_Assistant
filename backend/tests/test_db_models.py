import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.models import DocumentChunk, QueryHistory, ToolExecutionLog


def test_query_history_and_tool_logs_roundtrip(db):
    query = QueryHistory(query="growth?", route="rag+calculator", tools_used=["search_documents", "calculate"],
                         sources=[{"document": "r.pdf", "page": 2}], retrieval_count=3, total_latency_ms=812.5)
    db.add(query)
    db.flush()
    db.add_all([
        ToolExecutionLog(query_id=query.id, tool_name="calculate", arguments={"expression": "(4210-3650)/3650*100"},
                         result_summary="15.34", success=True, latency_ms=2.1),
        ToolExecutionLog(query_id=query.id, tool_name="search_documents", arguments={"query": "revenue"}, success=False, error="boom"),
    ])
    db.commit()

    saved = db.scalar(select(QueryHistory))
    assert saved.sources == [{"document": "r.pdf", "page": 2}] and saved.success is True
    assert saved.created_at is not None
    assert db.scalars(select(ToolExecutionLog).where(ToolExecutionLog.success.is_(False))).one().error == "boom"


def test_deleting_query_cascades_to_tool_logs(db):
    query = QueryHistory(query="q")
    db.add(query)
    db.flush()
    db.add(ToolExecutionLog(query_id=query.id, tool_name="calculate", success=True))
    db.commit()
    db.delete(query)
    db.commit()
    assert db.scalars(select(ToolExecutionLog)).all() == []


def test_duplicate_chunk_index_per_document_is_rejected(db, ingested_sample):
    db.add(DocumentChunk(document_id=ingested_sample.id, chunk_index=0, page_number=1, text="x", word_count=1,
                         embedding=[0.0] * 384))
    with pytest.raises(IntegrityError):
        db.flush()


def test_embedding_with_wrong_dimension_is_rejected(db, ingested_sample):
    db.add(DocumentChunk(document_id=ingested_sample.id, chunk_index=99, page_number=1, text="x", word_count=1,
                         embedding=[0.1, 0.2, 0.3]))
    with pytest.raises((DBAPIError, ValueError)):
        db.flush()


def test_chunk_requires_existing_document(db):
    db.add(DocumentChunk(document_id=uuid.uuid4(), chunk_index=0, page_number=1, text="x", word_count=1,
                         embedding=[0.0] * 384))
    with pytest.raises(IntegrityError):
        db.flush()


def test_hnsw_index_exists_on_embedding_column(db):
    row = db.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_document_chunks_embedding_hnsw'")).scalar()
    assert row and "hnsw" in row and "vector_cosine_ops" in row
