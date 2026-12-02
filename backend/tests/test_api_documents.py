import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select, update

from app.models import Document, DocumentChunk
from tests.conftest import make_client
from tests.pdf_factory import make_pdf

PDF = ("report.pdf", None, "application/pdf")


def upload(client, data: bytes | None = None, name: str = "ACME Report.pdf", content_type: str = "application/pdf", **kw):
    return client.post("/api/v1/documents/upload", files={"file": (name, make_pdf() if data is None else data, content_type)}, **kw)


class TestUpload:
    async def test_upload_ingests_and_returns_the_document(self, client, db, settings):
        response = await upload(client)
        assert response.status_code == 201
        body = response.json()
        assert (body["filename"], body["page_count"], body["chunk_count"], body["title"]) == ("ACME Report.pdf", 4, 5, "ACME Annual Report 2025")
        assert response.headers["location"] == f"/api/v1/documents/{body['id']}"
        assert db.scalar(select(func.count()).select_from(DocumentChunk)) == 5
        assert (settings.upload_dir / f"{body['id']}.pdf").is_file()

    async def test_unsafe_filename_is_sanitised(self, client):
        assert (await upload(client, name="../../etc/evil.pdf")).json()["filename"] == "evil.pdf"

    async def test_duplicate_returns_409_with_the_existing_id(self, client):
        pdf = make_pdf()  # make_pdf() embeds a timestamp, so reuse the exact same bytes
        first = (await upload(client, data=pdf)).json()
        second = await upload(client, data=pdf, name="again.pdf")
        assert second.status_code == 409 and second.json()["error"]["code"] == "duplicate_document"
        assert second.json()["error"]["details"]["existing_document_id"] == first["id"]

    @pytest.mark.parametrize("name, data, ctype, status, code", [
        ("notes.txt", b"%PDF-1.4 hi", "text/plain", 415, "unsupported_file_type"),
        ("fake.pdf", b"MZ\x90\x00 this is an exe", "application/pdf", 415, "unsupported_file_type"),
        ("empty.pdf", b"", "application/pdf", 400, "invalid_document"),
        ("broken.pdf", b"%PDF-1.4 garbage garbage garbage", "application/pdf", 422, "document_unprocessable"),
    ])
    async def test_invalid_files_get_specific_errors(self, client, db, name, data, ctype, status, code):
        response = await upload(client, data=data, name=name, content_type=ctype)
        assert response.status_code == status and response.json()["error"]["code"] == code
        assert db.scalar(select(func.count()).select_from(Document)) == 0

    async def test_file_over_limit_but_under_transport_cap_is_rejected_by_validation(self, client):
        data = b"%PDF-" + b"0" * (1024 * 1024 + 10)  # limit is 1 MB in tests; transport cap adds 256 KB of multipart slack
        response = await upload(client, data=data)
        assert (response.status_code, response.json()["error"]["code"]) == (413, "file_too_large")

    async def test_huge_body_is_rejected_from_content_length_before_parsing(self, client):
        response = await upload(client, data=b"%PDF-" + b"0" * (3 * 1024 * 1024))
        assert (response.status_code, response.json()["error"]["code"]) == (413, "payload_too_large")
        assert response.json()["error"]["request_id"] == response.headers["x-request-id"]

    async def test_chunked_body_without_content_length_is_cut_off_while_streaming(self, client):
        sent = 0

        async def body():
            nonlocal sent
            yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\nContent-Type: application/pdf\r\n\r\n%PDF-'
            for _ in range(60):
                sent += 64 * 1024
                yield b"0" * 64 * 1024
            yield b"\r\n--b--\r\n"

        response = await client.post("/api/v1/documents/upload", content=body(), headers={"content-type": "multipart/form-data; boundary=b"})
        assert response.status_code == 413
        assert sent < 60 * 64 * 1024  # the server stopped reading before the whole body was sent

    async def test_missing_file_field_and_wrong_content_type(self, client):
        assert (await client.post("/api/v1/documents/upload", files={"other": ("a.pdf", b"x")})).status_code == 422
        assert (await client.post("/api/v1/documents/upload", json={"file": "x"})).status_code == 422


class TestReadAndDelete:
    async def test_list_orders_newest_first_and_paginates(self, client, db):
        ids = []
        for i in range(3):
            body = (await upload(client, data=make_pdf(pages=[[f"Doc {i}", f"Body text number {i} for ordering."]], title=f"T{i}"), name=f"d{i}.pdf")).json()
            ids.append(body["id"])
            # Postgres now() is the *transaction* start and the whole test is one transaction, so set distinct times explicitly.
            db.execute(update(Document).where(Document.id == uuid.UUID(body["id"])).values(created_at=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i)))
        full = (await client.get("/api/v1/documents")).json()
        assert full["total"] == 3 and [d["id"] for d in full["items"]] == ids[::-1]
        page = (await client.get("/api/v1/documents", params={"limit": 1, "offset": 1})).json()
        assert [d["id"] for d in page["items"]] == [ids[1]] and page["total"] == 3 and page["limit"] == 1

    @pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 501}, {"offset": -1}, {"limit": "abc"}])
    async def test_list_rejects_bad_paging(self, client, params):
        assert (await client.get("/api/v1/documents", params=params)).status_code == 422

    async def test_detail_includes_section_page_map(self, client):
        doc_id = (await upload(client)).json()["id"]
        body = (await client.get(f"/api/v1/documents/{doc_id}")).json()
        assert body["author"] == "ACME Investor Relations" and body["pdf_metadata"]["Title"] == "ACME Annual Report 2025"
        assert [(s["title"], s["first_page"]) for s in body["sections"]] == [
            ("Business Overview", 1), ("Financial Results", 2), ("Risk Factors", 3), ("Regulatory Risk", 3), ("Outlook", 4)]

    async def test_unknown_document_is_a_structured_404(self, client):
        response = await client.get(f"/api/v1/documents/{uuid.uuid4()}")
        error = response.json()["error"]
        assert response.status_code == 404 and error["code"] == "document_not_found" and error["request_id"] == response.headers["x-request-id"]

    async def test_invalid_id_is_422_and_does_not_echo_input(self, client):
        response = await client.get("/api/v1/documents/<script>alert(1)</script>")
        assert response.status_code in (404, 422)
        assert "<script>" not in response.text
        bad = await client.get("/api/v1/documents/not-a-uuid")
        assert bad.status_code == 422 and bad.json()["error"]["details"][0]["field"] == "document_id" and "not-a-uuid" not in bad.text

    async def test_original_pdf_can_be_viewed_inline(self, client):
        pdf = make_pdf()
        doc_id = (await upload(client, data=pdf)).json()["id"]
        response = await client.get(f"/api/v1/documents/{doc_id}/file")
        assert response.status_code == 200 and response.content == pdf
        assert response.headers["content-type"] == "application/pdf" and response.headers["content-disposition"].startswith("inline")
        assert response.headers["x-content-type-options"] == "nosniff"

    async def test_missing_file_on_disk_is_404_not_500(self, client, settings):
        doc_id = (await upload(client)).json()["id"]
        (settings.upload_dir / f"{doc_id}.pdf").unlink()
        assert (await client.get(f"/api/v1/documents/{doc_id}/file")).status_code == 404

    async def test_delete_removes_document_chunks_and_file(self, client, db, settings):
        doc_id = (await upload(client)).json()["id"]
        assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 204
        assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404
        assert db.scalar(select(func.count()).select_from(DocumentChunk)) == 0
        assert not (settings.upload_dir / f"{doc_id}.pdf").exists()
        assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 404
