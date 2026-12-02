"""Domain exceptions. The API layer maps these to HTTP status codes."""


class AppError(Exception):
    """Base class for expected, user-presentable errors."""


class DocumentValidationError(AppError):
    """The uploaded file is not acceptable (type, size, empty, encrypted...)."""


class FileTooLargeError(DocumentValidationError):
    """Upload exceeds the configured size limit (HTTP 413)."""


class UnsupportedFileTypeError(DocumentValidationError):
    """Not a PDF by extension or content (HTTP 415)."""


class DocumentProcessingError(AppError):
    """The file looked valid but could not be processed (corrupt, no text...)."""


class DuplicateDocumentError(AppError):
    def __init__(self, existing_id: str, filename: str) -> None:
        super().__init__(f"This file was already uploaded as '{filename}'.")
        self.existing_id = existing_id


class DocumentNotFoundError(AppError):
    pass


class InvalidQueryError(AppError):
    """The question is empty, too long, or its document scope is malformed."""


class ServiceUnavailableError(AppError):
    """A required backing service is not configured or reachable (HTTP 503)."""

    def __init__(self, message: str, code: str = "service_unavailable") -> None:
        super().__init__(message)
        self.code = code


class BadGatewayError(AppError):
    """An upstream dependency (LLM provider, tool server) failed (HTTP 502)."""

    def __init__(self, message: str, code: str = "upstream_error") -> None:
        super().__init__(message)
        self.code = code


class RateLimitedError(AppError):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Too many requests. Please slow down.")
        self.retry_after = retry_after
