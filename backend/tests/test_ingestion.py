import pytest
from sqlalchemy import func, select

from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    DocumentValidationError,
    DuplicateDocumentError,
)
from app.models import Document, DocumentChunk
from app.services.ingestion import DocumentService, sanitize_filename, validate_upload
from tests.pdf_factory import make_pdf


class TestValidation:
    def test_rejects_non_pdf_extension(self):
        with pytest.raises(DocumentValidationError, match="Only .pdf"):
            validate_upload("notes.txt", b"%PDF-1.4 x", 1000)

    def test_rejects_empty_file(self):
        with pytest.raises(DocumentValidationError, match="empty"):
            validate_upload("a.pdf", b"", 1000)

    def test_rejects_oversized_file(self):
        with pytest.raises(DocumentValidationError, match="limit"):
            validate_upload("a.pdf", b"%PDF-" + b"0" * 2000, 1000)

    def test_rejects_wrong_magic_bytes_even_with_pdf_extension(self):
        with pytest.raises(DocumentValidationError, match="not a valid PDF"):
            validate_upload("evil.pdf", b"MZ\x90\x00 executable", 1000)

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("../../etc/passwd.pdf", "passwd.pdf"),
            ("C:\\Users\\me\\report.pdf", "report.pdf"),
            ("annual report (final).pdf", "annual report (final).pdf"),
            ("bad<>|name?.pdf", "bad___name.pdf"),
            ("", "document.pdf"),
            ("....pdf", "document.pdf"),
            ("a" * 300 + ".pdf", "a" * 120 + ".pdf"),
        ],
    )
    def test_filename_sanitisation(self, raw, expected):
        assert sanitize_filename(raw) == expected


class TestIngestion:
    def test_ingest_persists_document_and_chunks(self, ingested_sample, db):
        doc = ingested_sample
        assert (doc.page_count, doc.chunk_count) == (4, 5)
        assert doc.title == "ACME Annual Report 2025" and doc.author == "ACME Investor Relations"
        assert len(doc.content_hash) == 64
        stored = db.scalar(select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        assert stored == 5

    def test_chunk_metadata_preserved(self, ingested_sample, db):
        chunks = db.scalars(select(DocumentChunk).order_by(DocumentChunk.chunk_index)).all()
        assert [c.page_number for c in chunks] == [1, 2, 3, 3, 4]
        assert [c.section_title for c in chunks] == [
            "Business Overview", "Financial Results", "Risk Factors", "Regulatory Risk", "Outlook"
        ]
        assert all(len(c.embedding) == 384 for c in chunks)

    def test_original_file_stored_under_server_generated_name(self, ingested_sample, settings):
        path = settings.upload_dir / ingested_sample.storage_name
        assert path.exists() and path.read_bytes().startswith(b"%PDF-")
        assert ingested_sample.storage_name == f"{ingested_sample.id}.pdf"

    def test_malicious_filename_never_touches_disk_path(self, ingestion, settings):
        doc = ingestion.ingest("../../evil.pdf", make_pdf())
        assert doc.filename == "evil.pdf"
        assert [p.name for p in settings.upload_dir.iterdir()] == [doc.storage_name]

    def test_duplicate_upload_is_rejected_with_existing_id(self, ingestion, ingested_sample, sample_pdf):
        with pytest.raises(DuplicateDocumentError) as err:
            ingestion.ingest("copy.pdf", sample_pdf)
        assert err.value.existing_id == str(ingested_sample.id)

    def test_corrupt_pdf_is_rejected_and_nothing_saved(self, ingestion, db, settings):
        with pytest.raises(DocumentProcessingError):
            ingestion.ingest("broken.pdf", b"%PDF-1.4 garbage garbage")
        assert db.scalar(select(func.count()).select_from(Document)) == 0
        assert not settings.upload_dir.exists() or not list(settings.upload_dir.iterdir())

    def test_pdf_without_text_is_rejected_with_ocr_hint(self, ingestion):
        blank = make_pdf(pages=[[""], [""]], header=None, footers=False)
        with pytest.raises(DocumentProcessingError, match="OCR"):
            ingestion.ingest("scan.pdf", blank)

    def test_failed_commit_rolls_back_and_removes_stored_file(self, ingestion, db, settings, sample_pdf, monkeypatch):
        monkeypatch.setattr(db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
        with pytest.raises(RuntimeError):
            ingestion.ingest("x.pdf", sample_pdf)
        assert not list(settings.upload_dir.iterdir())


class TestDocumentService:
    def test_list_get_and_delete(self, db, settings, ingested_sample):
        service = DocumentService(db, settings)
        assert [d.id for d in service.list()] == [ingested_sample.id]
        assert service.get(ingested_sample.id).filename == "ACME Annual Report 2025.pdf"

        service.delete(ingested_sample.id)
        assert service.list() == []
        assert db.scalar(select(func.count()).select_from(DocumentChunk)) == 0  # cascade
        assert not (settings.upload_dir / ingested_sample.storage_name).exists()

    def test_get_unknown_document_raises(self, db, settings):
        import uuid
        with pytest.raises(DocumentNotFoundError):
            DocumentService(db, settings).get(uuid.uuid4())
