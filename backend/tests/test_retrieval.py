import uuid

from app.rag.retriever import PgVectorRetriever
from tests.pdf_factory import make_pdf


def retriever(db, embedder) -> PgVectorRetriever:
    return PgVectorRetriever(db, embedder)


class TestSemanticSearch:
    def test_risk_question_retrieves_risk_page_first(self, db, embedder, ingested_sample):
        top = retriever(db, embedder).retrieve("What supply chain risks does the company face?", top_k=3)[0]
        assert top.page_number == 3
        assert top.section_title == "Risk Factors"
        assert "semiconductor" in top.text

    def test_revenue_question_retrieves_financial_table_page(self, db, embedder, ingested_sample):
        top = retriever(db, embedder).retrieve("What was revenue in 2025 and 2024?", top_k=3)[0]
        assert top.page_number == 2
        assert "Revenue 4,210 3,650" in top.text

    def test_results_carry_source_metadata(self, db, embedder, ingested_sample):
        result = retriever(db, embedder).retrieve("predictive maintenance strategy", top_k=1)[0]
        assert result.document_name == "ACME Annual Report 2025.pdf"
        assert result.document_id == str(ingested_sample.id)
        assert result.page_number >= 1 and result.chunk_id and isinstance(result.score, float)

    def test_results_are_ordered_by_descending_score(self, db, embedder, ingested_sample):
        scores = [r.score for r in retriever(db, embedder).retrieve("environmental regulation compliance", top_k=5)]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limits_results(self, db, embedder, ingested_sample):
        assert len(retriever(db, embedder).retrieve("company", top_k=2)) == 2

    def test_min_score_filters_weak_matches(self, db, embedder, ingested_sample):
        hits = retriever(db, embedder).retrieve("quantum chromodynamics lattice", top_k=5, min_score=0.3)
        assert hits == []

    def test_blank_query_returns_nothing(self, db, embedder, ingested_sample):
        assert retriever(db, embedder).retrieve("   ") == []


class TestDocumentFiltering:
    def test_filter_restricts_results_to_selected_document(self, db, embedder, ingestion, ingested_sample):
        other = ingestion.ingest(
            "Other.pdf", make_pdf(pages=[["Product Safety", "Recall procedures for faulty batteries are strict."]] * 1, title="Other")
        )
        everywhere = retriever(db, embedder).retrieve("risk", top_k=10)
        assert {r.document_id for r in everywhere} == {str(ingested_sample.id), str(other.id)}

        only_other = retriever(db, embedder).retrieve("risk", top_k=10, document_ids=[other.id])
        assert {r.document_id for r in only_other} == {str(other.id)}

    def test_unknown_document_id_yields_no_results(self, db, embedder, ingested_sample):
        assert retriever(db, embedder).retrieve("revenue", document_ids=[uuid.uuid4()]) == []

    def test_deleted_document_is_no_longer_searchable(self, db, embedder, settings, ingested_sample):
        from app.services.ingestion import DocumentService
        DocumentService(db, settings).delete(ingested_sample.id)
        assert retriever(db, embedder).retrieve("revenue") == []
