"""MCP client used by the agent.

    client = MCPToolClient(settings)
    async with client.connect() as tools:        # one connection per agent run
        result = await tools.call_tool("calculate", {"expression": "2 + 2"})

`call_tool` never raises for tool-level problems (bad arguments, domain errors, timeouts, a dropped
connection): it returns a `ToolResult` the agent can reason about. Only failing to *connect* raises
`MCPConnectionError`.
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mcp import Client, StdioServerParameters

from app.core.config import Settings

logger = logging.getLogger(__name__)

# Environment forwarded to a stdio subprocess. Deliberately excludes secrets such as GROQ_API_KEY.
_STDIO_ENV_PREFIXES = ("DATABASE_URL", "EMBEDDING_", "APP_ENV", "LOG_LEVEL", "MCP_", "HF_", "TRANSFORMERS_",
                       "UPLOAD_DIR", "PATH", "HOME", "LANG", "LC_", "VIRTUAL_ENV")
_PYDANTIC_URL = re.compile(r"\s*For further information visit https://errors\.pydantic\.dev\S*")
_MAX_ERROR_CHARS = 500


class MCPConnectionError(RuntimeError):
    """The MCP server could not be reached."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    ok: bool
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    latency_ms: float = 0.0

    def summary(self, max_chars: int = 300) -> str:
        """Short, log-friendly description (never the full payload)."""
        text = json.dumps(self.data, default=str) if self.ok else f"{self.error_code}: {self.error_message}"
        return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


class _McpSession(Protocol):
    async def list_tools(self) -> Any: ...
    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any: ...


@dataclass
class MCPToolSession:
    """An open connection. Wraps the SDK session with allow-listing, timeouts and result parsing."""

    _session: _McpSession
    timeout_seconds: float
    tools: dict[str, ToolSpec] = field(default_factory=dict)

    async def load_tools(self) -> list[ToolSpec]:
        listing = await self._session.list_tools()
        self.tools = {t.name: ToolSpec(t.name, t.description or "", t.input_schema) for t in listing.tools}
        return list(self.tools.values())

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        started = time.perf_counter()

        def finish(**kwargs: Any) -> ToolResult:
            return ToolResult(tool_name=name, latency_ms=round((time.perf_counter() - started) * 1000, 2), **kwargs)

        if name not in self.tools:  # controlled execution: only tools the server advertised
            return finish(ok=False, error_code="unknown_tool", error_message=f"Tool '{name}' is not available.")
        try:
            raw = await asyncio.wait_for(self._session.call_tool(name, arguments or {}), self.timeout_seconds)
        except asyncio.TimeoutError:
            return finish(ok=False, error_code="timeout", error_message=f"Tool timed out after {self.timeout_seconds}s.")
        except Exception as exc:  # connection dropped mid-call, protocol error, ...
            logger.warning("mcp_transport_error", extra={"tool": name, "error_type": type(exc).__name__})
            return finish(ok=False, error_code="transport_error", error_message="Could not reach the tool server.")
        return self._parse(raw, finish)

    @staticmethod
    def _parse(raw: Any, finish) -> ToolResult:
        if raw.is_error:  # the SDK rejected the call (schema validation) or the tool crashed
            text = " ".join(getattr(c, "text", "") for c in raw.content)
            return finish(ok=False, error_code="invalid_arguments", error_message=_PYDANTIC_URL.sub("", text)[:_MAX_ERROR_CHARS])

        envelope = raw.structured_content
        if envelope is None:  # servers without structured output: fall back to the text block
            try:
                envelope = json.loads(next(c.text for c in raw.content if hasattr(c, "text")))
            except (StopIteration, ValueError):
                envelope = None
        if not isinstance(envelope, dict) or "ok" not in envelope:
            return finish(ok=False, error_code="malformed_result", error_message="The tool returned an unexpected payload.")
        if envelope["ok"]:
            return finish(ok=True, data=envelope.get("data", {}))
        error = envelope.get("error") or {}
        return finish(ok=False, error_code=error.get("code", "tool_error"), error_message=error.get("message", ""))


def _stdio_environment(settings: Settings) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k.startswith(_STDIO_ENV_PREFIXES)}
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "backend"), str(repo_root)])
    return env


class MCPToolClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _server_target(self) -> StdioServerParameters | str:
        if self._settings.mcp_transport == "stdio":
            return StdioServerParameters(
                command=sys.executable,
                args=["-m", "mcp_server.server"],
                env=_stdio_environment(self._settings),
            )
        return self._settings.mcp_server_url

    @asynccontextmanager
    async def connect(self, retries: int = 1, backoff_seconds: float = 0.5) -> AsyncIterator[MCPToolSession]:
        attempt = 0
        while True:
            client = Client(self._server_target(), read_timeout_seconds=self._settings.mcp_call_timeout_seconds)
            try:
                entered = await client.__aenter__()
                session = MCPToolSession(entered, self._settings.mcp_call_timeout_seconds)
                await session.load_tools()
                break
            except Exception as exc:  # includes ExceptionGroup from the SDK's task groups
                await _quiet_close(client)
                if attempt >= retries:
                    raise MCPConnectionError(f"Could not connect to the MCP server ({type(exc).__name__}).") from exc
                attempt += 1
                await asyncio.sleep(backoff_seconds)
        try:
            yield session
        finally:
            await _quiet_close(client)


async def _quiet_close(client: Client) -> None:
    try:
        await client.__aexit__(None, None, None)
    except Exception as exc:  # closing must never mask the real result (cancellation still propagates)
        logger.debug("mcp_close_error", extra={"error_type": type(exc).__name__})
