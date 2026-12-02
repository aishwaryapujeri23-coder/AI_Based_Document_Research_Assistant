"""Unit tests for the MCP client's failure handling, using fakes (no server needed)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.mcp.client import MCPToolSession, ToolResult, _stdio_environment


def raw(structured=None, text=None, is_error=False):
    content = [SimpleNamespace(text=text)] if text is not None else []
    return SimpleNamespace(structured_content=structured, content=content, is_error=is_error)


class FakeSession:
    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, []

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(name="calculate", description="d", input_schema={"type": "object"})])

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return await self.behaviour()


async def session_with(behaviour, timeout=1.0) -> tuple[MCPToolSession, FakeSession]:
    fake = FakeSession(behaviour)
    session = MCPToolSession(fake, timeout)
    await session.load_tools()
    return session, fake


async def test_success_envelope_is_parsed():
    async def ok(): return raw(structured={"ok": True, "data": {"result": 4}})
    session, _ = await session_with(ok)
    result = await session.call_tool("calculate", {"expression": "2+2"})
    assert result == ToolResult("calculate", True, {"result": 4}, latency_ms=result.latency_ms)


async def test_tool_error_envelope_is_parsed():
    async def err(): return raw(structured={"ok": False, "error": {"code": "math_error", "message": "Division by zero."}})
    session, _ = await session_with(err)
    result = await session.call_tool("calculate", {})
    assert (result.ok, result.error_code, result.error_message) == (False, "math_error", "Division by zero.")


async def test_falls_back_to_json_text_when_no_structured_content():
    async def text_only(): return raw(text=json.dumps({"ok": True, "data": {"x": 1}}))
    session, _ = await session_with(text_only)
    assert (await session.call_tool("calculate", {})).data == {"x": 1}


@pytest.mark.parametrize("payload", [raw(structured={"unexpected": 1}), raw(text="not json"), raw()])
async def test_malformed_payloads_become_errors(payload):
    async def bad(): return payload
    session, _ = await session_with(bad)
    assert (await session.call_tool("calculate", {})).error_code == "malformed_result"


async def test_sdk_validation_error_is_cleaned_and_truncated():
    async def invalid():
        return raw(text="Error: 1 validation error\n  Field required [type=missing]\n    For further information visit https://errors.pydantic.dev/2.13/v/missing" + "x" * 2000, is_error=True)
    session, _ = await session_with(invalid)
    result = await session.call_tool("calculate", {})
    assert result.error_code == "invalid_arguments" and "pydantic.dev" not in result.error_message and len(result.error_message) <= 500


async def test_timeout_is_reported_not_raised():
    async def slow():
        await asyncio.sleep(5)
    session, _ = await session_with(slow, timeout=0.05)
    result = await session.call_tool("calculate", {})
    assert (result.ok, result.error_code) == (False, "timeout")


async def test_dropped_connection_is_reported_not_raised():
    async def broken(): raise ConnectionResetError("boom with secret-token")
    session, _ = await session_with(broken)
    result = await session.call_tool("calculate", {})
    assert result.error_code == "transport_error" and "secret-token" not in result.error_message


async def test_unknown_tool_never_reaches_the_server():
    async def never(): raise AssertionError("must not be called")
    session, fake = await session_with(never)
    result = await session.call_tool("drop_database", {})
    assert result.error_code == "unknown_tool" and fake.calls == []


def test_summary_is_truncated():
    long = ToolResult("t", True, {"text": "x" * 1000})
    assert len(long.summary(100)) == 100 and long.summary(100).endswith("…")


def test_stdio_subprocess_does_not_inherit_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://x")
    env = _stdio_environment(Settings())
    assert "GROQ_API_KEY" not in env and "AWS_SECRET_ACCESS_KEY" not in env
    assert env["DATABASE_URL"] == "postgresql://x"
