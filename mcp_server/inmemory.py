"""Run the real MCP server and the real client wrapper in one process (no subprocess, no network).

Used by the evaluation harness and the test-suite. Production uses MCPToolClient over HTTP (see app/mcp/client.py).
"""

from contextlib import asynccontextmanager

from mcp import Client

from app.mcp.client import MCPToolSession
from mcp_server.context import ToolContext
from mcp_server.server import create_server


class InMemoryToolClient:
    def __init__(self, ctx: ToolContext, timeout: float = 30.0) -> None:
        self._ctx, self._timeout = ctx, timeout
        self.sessions: list[MCPToolSession] = []

    @asynccontextmanager
    async def connect(self, retries: int = 0, backoff_seconds: float = 0.0):
        async with Client(create_server(self._ctx)) as client:
            session = MCPToolSession(client, self._timeout)
            await session.load_tools()
            self.sessions.append(session)
            yield session
