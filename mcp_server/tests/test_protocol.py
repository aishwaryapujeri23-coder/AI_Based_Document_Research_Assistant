"""End-to-end MCP tests: a real server process, a real MCP connection, the real backend client."""

import httpx
import pytest

from app.core.config import Settings
from app.mcp.client import MCPConnectionError, MCPToolClient

EXPECTED_TOOLS = {"search_documents", "calculate", "get_document_metadata", "query_document_database"}


class TestStdioTransport:
    async def test_server_advertises_all_tools_with_schemas_and_descriptions(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            assert set(tools.tools) == EXPECTED_TOOLS
            for spec in tools.tools.values():
                assert len(spec.description) > 40 and spec.input_schema["type"] == "object"
            assert tools.tools["calculate"].input_schema["required"] == ["expression"]
            assert tools.tools["query_document_database"].input_schema["properties"]["query_name"]["enum"] == [
                "list_documents", "document_stats", "find_sections", "chunks_on_page", "search_text"]

    async def test_search_documents_returns_cited_passages(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            result = await tools.call_tool("search_documents", {"query": "major supply chain risks", "top_k": 3})
        assert result.ok and result.latency_ms > 0
        top = result.data["results"][0]
        assert (top["page_number"], top["section_title"]) == (3, "Risk Factors")

    async def test_rag_plus_calculator_workflow_over_one_connection(self, stdio_settings):
        """The canonical multi-step question: retrieve two figures, then compute growth."""
        async with MCPToolClient(stdio_settings).connect() as tools:
            hit = await tools.call_tool("query_document_database",
                                        {"query_name": "search_text", "keyword": "Revenue 4,210"})
            assert hit.ok and hit.data["matches"][0]["page_number"] == 2
            growth = await tools.call_tool("calculate", {"expression": "(4210 - 3650) / 3650 * 100", "precision": 2})
        assert growth.ok and growth.data["formatted"] == "15.34"

    async def test_metadata_tool(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            listing = await tools.call_tool("get_document_metadata", {})
            doc_id = listing.data["documents"][0]["document_id"]
            detail = await tools.call_tool("get_document_metadata", {"document_id": doc_id})
        assert detail.ok and {s["title"] for s in detail.data["sections"]} >= {"Risk Factors", "Financial Results"}

    async def test_domain_error_travels_as_structured_error(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            result = await tools.call_tool("calculate", {"expression": "1 / 0"})
        assert (result.ok, result.error_code, result.error_message) == (False, "math_error", "Division by zero.")

    async def test_sandbox_escape_attempt_is_rejected_over_the_wire(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            result = await tools.call_tool("calculate", {"expression": "__import__('os').getcwd()"})
        assert not result.ok and result.error_code == "invalid_expression"

    @pytest.mark.parametrize("tool, args", [
        ("calculate", {}),                                                         # missing required
        ("calculate", {"expression": 5}),                                          # wrong type
        ("search_documents", {"query": "x", "top_k": 999}),                        # out of range
        ("search_documents", {"query": "x", "document_ids": ["not-a-uuid"]}),      # bad uuid
        ("query_document_database", {"query_name": "DROP TABLE documents"}),      # not in allow-list
    ])
    async def test_schema_violations_are_rejected_by_the_server(self, stdio_settings, tool, args):
        async with MCPToolClient(stdio_settings).connect() as tools:
            result = await tools.call_tool(tool, args)
        assert not result.ok and result.error_code == "invalid_arguments"
        assert "pydantic.dev" not in result.error_message

    async def test_unknown_tool_is_blocked_client_side(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            result = await tools.call_tool("delete_everything", {})
        assert (result.ok, result.error_code) == (False, "unknown_tool")

    async def test_tools_cannot_modify_data_even_via_database_tool(self, stdio_settings):
        async with MCPToolClient(stdio_settings).connect() as tools:
            before = await tools.call_tool("query_document_database", {"query_name": "document_stats"})
            await tools.call_tool("query_document_database", {"query_name": "search_text", "keyword": "'; DROP TABLE documents; --"})
            after = await tools.call_tool("query_document_database", {"query_name": "document_stats"})
        assert before.data == after.data and after.data["chunks"] == 5


class TestStreamableHttpTransport:
    async def test_full_roundtrip_over_http(self, http_server):
        settings = Settings(app_env="test", mcp_transport="streamable-http", mcp_server_url=f"{http_server}/mcp")
        async with MCPToolClient(settings).connect() as tools:
            assert set(tools.tools) == EXPECTED_TOOLS
            search = await tools.call_tool("search_documents", {"query": "revenue 2025", "top_k": 2})
            calc = await tools.call_tool("calculate", {"expression": "512 / 4210 * 100", "precision": 1})
        assert search.ok and search.data["results"][0]["page_number"] == 2
        assert calc.ok and calc.data["formatted"] == "12.2"

    async def test_concurrent_sessions_are_independent(self, http_server):
        import asyncio
        settings = Settings(app_env="test", mcp_transport="streamable-http", mcp_server_url=f"{http_server}/mcp")

        async def one(n: int):
            async with MCPToolClient(settings).connect() as tools:
                return (await tools.call_tool("calculate", {"expression": f"{n} * 2"})).data["result"]

        assert await asyncio.gather(*(one(n) for n in range(1, 6))) == [2, 4, 6, 8, 10]

    async def test_foreign_host_header_is_rejected(self, http_server):
        """DNS-rebinding protection: a VALID request is served for an allow-listed Host and refused otherwise."""
        initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                      "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        async with httpx.AsyncClient() as http:
            allowed = await http.post(f"{http_server}/mcp", headers={**headers, "Host": http_server.split("//")[1]}, json=initialize)
            foreign = await http.post(f"{http_server}/mcp", headers={**headers, "Host": "evil.example.com"}, json=initialize)
        assert allowed.status_code == 200  # control: the request itself is valid
        assert foreign.status_code == 421

    async def test_unreachable_server_raises_connection_error(self):
        settings = Settings(app_env="test", mcp_transport="streamable-http", mcp_server_url="http://127.0.0.1:9/mcp")
        with pytest.raises(MCPConnectionError):
            async with MCPToolClient(settings).connect(retries=1, backoff_seconds=0.05):
                pytest.fail("should not connect")
