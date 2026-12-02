"""Common contract for MCP tools.

Every tool returns a JSON-serialisable envelope:
    {"ok": true,  "data": {...}}
    {"ok": false, "error": {"code": "...", "message": "..."}}

Malformed arguments (wrong type, out of range) are rejected earlier by the MCP SDK using the JSON
Schema derived from each tool's signature. Errors raised here are *domain* errors the agent can
reason about (e.g. division by zero, unknown document).
"""

import functools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("mcp_server.tools")

Envelope = dict[str, Any]


class ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def ok(data: dict[str, Any]) -> Envelope:
    return {"ok": True, "data": data}


def fail(code: str, message: str) -> Envelope:
    return {"ok": False, "error": {"code": code, "message": message}}


def tool_boundary(name: str) -> Callable[[Callable[..., Envelope]], Callable[..., Envelope]]:
    """Turn exceptions into envelopes and log one structured line per call (no argument values)."""

    def decorator(fn: Callable[..., Envelope]) -> Callable[..., Envelope]:
        @functools.wraps(fn)  # keeps the signature visible so the SDK can build the schema
        def wrapper(*args: Any, **kwargs: Any) -> Envelope:
            started = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except ToolError as exc:
                result = fail(exc.code, exc.message)
            except Exception:  # never leak internals (stack traces, SQL) to the caller
                logger.exception("tool_internal_error", extra={"tool": name})
                result = fail("internal_error", "The tool failed unexpectedly. See server logs.")
            logger.info(
                "tool_call",
                extra={
                    "tool": name,
                    "ok": result["ok"],
                    "error_code": result.get("error", {}).get("code"),
                    "arg_names": sorted(kwargs),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            return result

        return wrapper

    return decorator


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    fn: Callable[..., Envelope]
