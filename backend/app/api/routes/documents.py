import uuid

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_document_service, get_embedder_dep, get_settings_dep
from app.api.ratelimit import rate_limit
from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError
from app.rag.embeddings import Embedder
from app.schemas.common import ErrorResponse
from app.schemas.document import DocumentDetailOut, DocumentListOut, DocumentOut, SectionOut
from app.services.documents import DocumentService
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])
_ERRORS = {404: {"model": ErrorResponse}}


@router.post(
    "/upload", response_model=DocumentOut, status_code=201, dependencies=[Depends(rate_limit("upload"))],
    summary="Upload and ingest a PDF",
    responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
               415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)
async def upload_document(
    response: Response,
    file: UploadFile = File(..., description="A PDF file (text-based; scanned PDFs are not supported)."),
    db: Session = Depends(get_db),
    embedder: Embedder = Depends(get_embedder_dep),
    settings: Settings = Depends(get_settings_dep),
) -> DocumentOut:
    data = await file.read(settings.max_upload_bytes + 1)  # never buffer more than the limit
    document = await run_in_threadpool(IngestionService(db, embedder, settings).ingest, file.filename or "", data)
    response.headers["Location"] = f"/api/v1/documents/{document.id}"
    return DocumentOut.model_validate(document)


@router.get("", response_model=DocumentListOut, summary="List documents (newest first)")
def list_documents(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), service: DocumentService = Depends(get_document_service)) -> DocumentListOut:
    return DocumentListOut(items=[DocumentOut.model_validate(d) for d in service.list(limit, offset)], total=service.count(), limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentDetailOut, responses=_ERRORS, summary="Document details with section-to-page map")
def get_document(document_id: uuid.UUID, service: DocumentService = Depends(get_document_service)) -> DocumentDetailOut:
    document = service.get(document_id)
    return DocumentDetailOut(**DocumentOut.model_validate(document).model_dump(), pdf_metadata=document.pdf_metadata or {},
                             sections=[SectionOut(title=s.title, first_page=s.first_page, last_page=s.last_page) for s in service.sections(document_id)])


@router.get("/{document_id}/file", responses={**_ERRORS, 200: {"content": {"application/pdf": {}}}}, summary="The original PDF (for the source viewer)")
def download_document(document_id: uuid.UUID, service: DocumentService = Depends(get_document_service)) -> FileResponse:
    document = service.get(document_id)
    path = service.file_path(document)
    if not path.is_file():
        raise DocumentNotFoundError("The stored file is missing.")
    return FileResponse(path, media_type="application/pdf", filename=document.filename, content_disposition_type="inline")


@router.delete("/{document_id}", status_code=204, responses=_ERRORS, summary="Delete a document, its chunks and its stored file")
def delete_document(document_id: uuid.UUID, service: DocumentService = Depends(get_document_service)) -> Response:
    service.delete(document_id)
    return Response(status_code=204)
