"""Structured JSON logging with request-id correlation and secret redaction."""

import contextvars
import json
import logging
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from app.core.config import Settings

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

# color_message: uvicorn attaches an ANSI-coloured duplicate of the message; it is noise in JSON logs.
_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime", "taskName", "color_message"}
_SENSITIVE_KEYS = re.compile(r"(api[_-]?key|token|secret|password|passwd|authorization|credential)", re.IGNORECASE)
_SECRET_PATTERNS = [
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(?:xai|sk|pk|gsk)[-_][A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)(postgres(?:ql)?(?:\+\w+)?://[^:/\s]+:)[^@\s]+(@)"),  # password inside a DSN
]
REDACTED = "[REDACTED]"


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    for secret in secrets:
        if len(secret) >= 6:
            text = text.replace(secret, REDACTED)
    text = _SECRET_PATTERNS[0].sub(f"Bearer {REDACTED}", text)
    text = _SECRET_PATTERNS[1].sub(REDACTED, text)
    return _SECRET_PATTERNS[2].sub(rf"\1{REDACTED}\2", text)


def _clean(key: str, value: Any, secrets: Iterable[str]) -> Any:
    if _SENSITIVE_KEYS.search(key):
        return REDACTED
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, dict):
        return {str(k): _clean(str(k), v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(key, v, secrets) for v in value]
    return value


class JsonFormatter(logging.Formatter):
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage(), self._secrets),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = _clean(key, value, self._secrets)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info), self._secrets)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(settings: Settings) -> None:
    secrets = [settings.groq_api_key.get_secret_value()] if settings.groq_api_key else []
    handler = logging.StreamHandler(sys.stdout)
    if settings.log_format == "json":
        handler.setFormatter(JsonFormatter(secrets))
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level.upper())
    for name in ("uvicorn", "uvicorn.error"):  # route uvicorn through the same formatter and honour LOG_LEVEL
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(settings.log_level.upper())  # uvicorn sets its own level, which would otherwise ignore LOG_LEVEL
    logging.getLogger("uvicorn.access").disabled = True  # replaced by our own access log (has request id + route)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs full URLs at INFO
