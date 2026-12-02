"""One JSON error envelope for every failure. Messages are safe by construction: no stack traces,
no echoed request input, no internal exception text."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import (BadGatewayError, DocumentNotFoundError, DocumentProcessingError, DocumentValidationError,
                                 DuplicateDocumentError, FileTooLargeError, InvalidQueryError, RateLimitedError,
                                 ServiceUnavailableError, UnsupportedFileTypeError)

logger = logging.getLogger(__name__)

_HTTP_CODES = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
               409: "conflict", 413: "payload_too_large", 415: "unsupported_media_type", 422: "validation_error", 429: "rate_limited"}


def error_response(request: Request, status: int, code: str, message: str, details: Any = None, headers: dict[str, str] | None = None) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    body = {"error": {"code": code, "message": message, "request_id": request_id}}
    if details is not None:
        body["error"]["details"] = details
    response = JSONResponse(body, status_code=status, headers=headers)
    if request_id:
        response.headers["X-Request-ID"] = request_id  # also set when the response bypasses the middleware (unhandled errors)
    return response


def register_exception_handlers(app: FastAPI) -> None:
    def simple(exc_type: type[Exception], status: int, code: str) -> None:
        @app.exception_handler(exc_type)
        async def handler(request: Request, exc: Exception) -> JSONResponse:  # noqa: ANN202
            return error_response(request, status, code, str(exc))

    simple(DocumentNotFoundError, 404, "document_not_found")
    simple(FileTooLargeError, 413, "file_too_large")
    simple(UnsupportedFileTypeError, 415, "unsupported_file_type")
    simple(DocumentValidationError, 400, "invalid_document")
    simple(DocumentProcessingError, 422, "document_unprocessable")
    simple(InvalidQueryError, 422, "invalid_query")

    @app.exception_handler(DuplicateDocumentError)
    async def duplicate(request: Request, exc: DuplicateDocumentError) -> JSONResponse:
        return error_response(request, 409, "duplicate_document", str(exc), {"existing_document_id": exc.existing_id})

    @app.exception_handler(ServiceUnavailableError)
    async def unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
        return error_response(request, 503, exc.code, str(exc))

    @app.exception_handler(BadGatewayError)
    async def bad_gateway(request: Request, exc: BadGatewayError) -> JSONResponse:
        return error_response(request, 502, exc.code, str(exc))

    @app.exception_handler(RateLimitedError)
    async def rate_limited(request: Request, exc: RateLimitedError) -> JSONResponse:
        return error_response(request, 429, "rate_limited", str(exc), headers={"Retry-After": str(exc.retry_after)})

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"]} for e in exc.errors()]
        return error_response(request, 422, "validation_error", "The request is invalid.", jsonable_encoder(details))  # input values are never echoed

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "http_error")
        message = exc.detail if isinstance(exc.detail, str) and exc.status_code < 500 else "An error occurred."
        return error_response(request, exc.status_code, code, message, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"path": request.url.path, "request_id": getattr(request.state, "request_id", None)})
        return error_response(request, 500, "internal_error", "An unexpected error occurred.")
