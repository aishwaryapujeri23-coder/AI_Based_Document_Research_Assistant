"""MCP server entry point.

    python -m mcp_server.server                       # stdio (spawned by a client)
    python -m mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8001
"""

import argparse
import functools
import logging
import sys
from typing import Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from app.core.config import get_settings
from mcp_server.context import ToolContext, build_default_context
from mcp_server.tools import build_tools
from mcp_server.tools.base import ToolDefinition

logger = logging.getLogger("mcp_server")

INSTRUCTIONS = (
    "Tools for question answering over uploaded documents. Search first, cite page numbers, "
    "and use `calculate` for any arithmetic."
)


def _offload(definition: ToolDefinition):
    """Run the (blocking, DB/embedding-bound) tool in a worker thread so the event loop stays free."""

    @functools.wraps(definition.fn)
    async def runner(**kwargs: Any) -> dict[str, Any]:
        return await anyio.to_thread.run_sync(functools.partial(definition.fn, **kwargs))

    return runner


def create_server(ctx: ToolContext | None = None) -> MCPServer:
    ctx = ctx or build_default_context()
    server = MCPServer("research-assistant-tools", instructions=INSTRUCTIONS)
    for definition in build_tools(ctx):
        server.add_tool(
            _offload(definition),
            name=definition.name,
            description=definition.description,
            annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
        )
    return server


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Research assistant MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default=settings.mcp_server_host)
    parser.add_argument("--port", type=int, default=settings.mcp_server_port)
    args = parser.parse_args(argv)

    # stdout is the protocol channel for stdio, so logs must go to stderr.
    logging.basicConfig(level=settings.log_level, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    server = create_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run(
            "streamable-http",
            host=args.host,
            port=args.port,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=settings.mcp_allowed_host_list,
                allowed_origins=settings.cors_origin_list,
            ),
        )


if __name__ == "__main__":
    main()
