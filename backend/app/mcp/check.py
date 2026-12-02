"""Connectivity check for the MCP tool server, using the same client the agent uses.

    docker compose exec backend python -m app.mcp.check
The tool server is not published to the host (it has no authentication), so run this inside the backend container.
Exit code 0 = connected and the tools work; 1 = a problem (printed).
"""

import asyncio
import sys

from app.core.config import get_settings
from app.mcp.client import MCPConnectionError, MCPToolClient

EXPECTED_TOOLS = {"search_documents", "calculate", "get_document_metadata", "query_document_database"}


async def check() -> int:
    settings = get_settings()
    print(f"MCP transport={settings.mcp_transport} target={settings.mcp_server_url if settings.mcp_transport == 'streamable-http' else 'stdio subprocess'}")
    problems = 0
    try:
        async with MCPToolClient(settings).connect(retries=2) as tools:
            names = set(tools.tools)
            print(f"  tools advertised: {sorted(names)}")
            if names != EXPECTED_TOOLS:
                print(f"  PROBLEM: expected {sorted(EXPECTED_TOOLS)}")
                problems += 1
            result = await tools.call_tool("calculate", {"expression": "(4210 - 3650) / 3650 * 100", "precision": 2})
            print(f"  calculate -> ok={result.ok} {result.data and result.data['formatted']}")
            problems += not (result.ok and result.data["formatted"] == "15.34")
            result = await tools.call_tool("get_document_metadata", {})
            print(f"  get_document_metadata -> ok={result.ok} documents={result.data and result.data['count']}")
            problems += not result.ok
            if result.ok and result.data["count"]:
                result = await tools.call_tool("search_documents", {"query": "revenue", "top_k": 1})
                top = result.data["results"][0] if result.ok and result.data["results"] else None
                print(f"  search_documents -> ok={result.ok} top={top and (top['document_name'], 'p.%s' % top['page_number'], top['score'])}")
                problems += not result.ok
            else:
                print("  search_documents -> skipped (no documents uploaded yet)")
            bad = await tools.call_tool("calculate", {"expression": "__import__('os').getcwd()"})
            print(f"  sandbox probe -> rejected={not bad.ok} ({bad.error_code})")
            problems += bad.ok
    except MCPConnectionError as exc:
        print(f"  PROBLEM: {exc}")
        return 1
    print("MCP OK" if not problems else f"{problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(check()))
