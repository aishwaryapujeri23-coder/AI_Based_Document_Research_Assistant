import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from app.models import Document, DocumentChunk
from mcp_server.tools import database_query, document_metadata, search_documents
from tests.pdf_factory import make_pdf


@pytest.fixture
def search(ctx):
    return search_documents.build(ctx).fn


@pytest.fixture
def metadata(ctx):
    return document_metadata.build(ctx).fn


@pytest.fixture
def dbq(ctx):
    return database_query.build(ctx).fn


class TestSearchDocuments:
    def test_returns_ranked_passages_with_page_references(self, search, ingested_sample):
        out = search("What supply chain risks does the company face?", top_k=3)
        assert out["ok"] is True
        top = out["data"]["results"][0]
        assert (top["page_number"], top["section_title"], top["document_name"]) == (3, "Risk Factors", "ACME Annual Report 2025.pdf")
        assert out["data"]["count"] == 3 and out["data"]["retrieval_latency_ms"] >= 0

    def test_document_filter(self, search, ingestion, ingested_sample):
        other = ingestion.ingest("Other.pdf", make_pdf(pages=[["Safety", "Battery recall procedures are strict."]], title="Other"))
        out = search("risk", top_k=10, document_ids=[other.id])
        assert {r["document_id"] for r in out["data"]["results"]} == {str(other.id)}

    def test_blank_query_is_a_structured_error(self, search):
        out = search("   ")
        assert out == {"ok": False, "error": {"code": "invalid_argument", "message": "query must not be blank."}}

    def test_empty_database_returns_zero_results_not_an_error(self, search):
        assert search("anything")["data"]["count"] == 0

    def test_min_score_filters(self, search, ingested_sample):
        assert search("quantum chromodynamics lattice", min_score=0.5)["data"]["results"] == []


class TestGetDocumentMetadata:
    def test_lists_all_documents(self, metadata, ingested_sample):
        data = metadata()["data"]
        assert data["count"] == 1
        assert data["documents"][0]["filename"] == "ACME Annual Report 2025.pdf"
        assert data["documents"][0]["page_count"] == 4

    def test_detail_includes_section_to_page_map(self, metadata, ingested_sample):
        data = metadata(document_id=ingested_sample.id)["data"]
        assert data["title"] == "ACME Annual Report 2025" and data["author"] == "ACME Investor Relations"
        assert [(s["title"], s["first_page"], s["last_page"]) for s in data["sections"]] == [
            ("Business Overview", 1, 1), ("Financial Results", 2, 2), ("Risk Factors", 3, 3),
            ("Regulatory Risk", 3, 3), ("Outlook", 4, 4),
        ]

    def test_unknown_document_is_not_found(self, metadata):
        out = metadata(document_id=uuid.uuid4())
        assert out["ok"] is False and out["error"]["code"] == "not_found"


class TestQueryDocumentDatabase:
    def test_list_documents(self, dbq, ingested_sample):
        docs = dbq("list_documents")["data"]["documents"]
        assert [d["filename"] for d in docs] == ["ACME Annual Report 2025.pdf"]

    def test_document_stats_overall_and_per_document(self, dbq, ingested_sample):
        overall = dbq("document_stats")["data"]
        assert (overall["documents"], overall["chunks"], overall["pages_with_text"]) == (1, 5, 4)
        assert dbq("document_stats", document_id=ingested_sample.id)["data"]["chunks"] == 5

    def test_find_sections_answers_which_section_questions(self, dbq, ingested_sample):
        sections = dbq("find_sections", keyword="risk")["data"]["sections"]
        assert [(s["section_title"], s["first_page"]) for s in sections] == [("Risk Factors", 3), ("Regulatory Risk", 3)]

    def test_chunks_on_page(self, dbq, ingested_sample):
        data = dbq("chunks_on_page", document_id=ingested_sample.id, page_number=2)["data"]
        assert data["page_number"] == 2 and "Revenue 4,210 3,650" in data["chunks"][0]["text"]
        assert data["document"] == "ACME Annual Report 2025.pdf" and data["document_id"] == str(ingested_sample.id)

    def test_search_text_finds_exact_figures_with_page_numbers(self, dbq, ingested_sample):
        matches = dbq("search_text", keyword="4,210")["data"]["matches"]
        assert len(matches) == 1 and matches[0]["page_number"] == 2
        assert "4,210" in matches[0]["snippet"]

    def test_search_text_is_case_insensitive(self, dbq, ingested_sample):
        assert dbq("search_text", keyword="SEMICONDUCTOR")["data"]["matches"][0]["page_number"] == 3

    @pytest.mark.parametrize("name, args", [("find_sections", {}), ("search_text", {}), ("search_text", {"keyword": "  "}),
                                            ("chunks_on_page", {"page_number": 1}), ("chunks_on_page", {"document_id": uuid.uuid4()})])
    def test_missing_required_parameters_are_structured_errors(self, dbq, name, args):
        out = dbq(name, **args)
        assert out["ok"] is False and out["error"]["code"] == "invalid_argument"

    def test_like_wildcards_in_keyword_are_literal(self, dbq, ingested_sample):
        assert dbq("search_text", keyword="%")["data"]["matches"] == []
        assert dbq("search_text", keyword="_")["data"]["matches"] == []
        assert dbq("find_sections", keyword="%")["data"]["sections"] == []

    @pytest.mark.parametrize("payload", ["'; DROP TABLE documents; --", "x' OR '1'='1", "\\'; DELETE FROM document_chunks; --"])
    def test_sql_injection_attempts_are_inert(self, dbq, db, ingested_sample, payload):
        assert dbq("search_text", keyword=payload)["data"]["matches"] == []
        assert dbq("find_sections", keyword=payload)["data"]["sections"] == []
        assert db.scalar(select(func.count()).select_from(Document)) == 1
        assert db.scalar(select(func.count()).select_from(DocumentChunk)) == 5

    def test_limit_is_applied(self, dbq, ingested_sample):
        assert len(dbq("search_text", keyword="the", limit=2)["data"]["matches"]) == 2


class TestReadOnlyEnforcement:
    def test_writes_fail_inside_a_tool_session(self, ctx, ingested_sample):
        with pytest.raises(DBAPIError, match="read-only"):
            with ctx.session() as session:
                session.execute(text("DELETE FROM document_chunks"))

    def test_data_is_untouched_after_failed_write(self, ctx, db, ingested_sample):
        with pytest.raises(DBAPIError):
            with ctx.session() as session:
                session.execute(text("DELETE FROM documents"))
        assert db.scalar(select(func.count()).select_from(Document)) == 1

    def test_unexpected_errors_do_not_leak_internals(self, ctx):
        from mcp_server.tools.base import ToolDefinition, tool_boundary

        @tool_boundary("boom")
        def boom():
            raise RuntimeError("password=hunter2 SELECT * FROM secrets")

        out = boom()
        assert out == {"ok": False, "error": {"code": "internal_error", "message": "The tool failed unexpectedly. See server logs."}}
