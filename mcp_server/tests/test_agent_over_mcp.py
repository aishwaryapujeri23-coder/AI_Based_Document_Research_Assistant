"""The agent talking to a REAL MCP server subprocess (stdio and streamable HTTP). Only the LLM is scripted."""

import re

import pytest

from app.core.config import Settings
from app.mcp.client import MCPToolClient
from app.services.agent_service import AgentService
from tests.agent_support import ScriptedLLM


def idx(messages, marker):
    return int(re.search(rf'<passage index="(\d+)"(?:(?!</passage>).)*?{re.escape(marker)}', messages[-1].content, re.S).group(1))


def growth_llm():
    return ScriptedLLM(
        analyze_query={"intent": "multi_step", "needs_calculation": True, "steps": [
            {"tool": "query_document_database", "arguments": {"query_name": "search_text", "keyword": "Revenue 4,210"}}]},
        plan_calculation=lambda m: {"values": [
            {"name": "revenue_2025", "value": 4210, "source": idx(m, "Revenue 4,210"), "quote": "Revenue 4,210 3,650"},
            {"name": "revenue_2024", "value": 3650, "source": idx(m, "Revenue 4,210"), "quote": "Revenue 4,210 3,650"}],
            "expression": "({revenue_2025} - {revenue_2024}) / {revenue_2024} * 100"},
        generate_answer=lambda m: f"Revenue grew 15.34% [{idx(m, 'Revenue 4,210')}].")


async def test_full_agent_run_over_stdio(stdio_settings, db):
    agent = AgentService(db, growth_llm(), MCPToolClient(stdio_settings), stdio_settings.model_copy(update={"evidence_min_score": 0.05}))
    result = await agent.answer("What was the revenue growth from 2024 to 2025?")
    assert result.status == "answered" and result.route == "rag+calculator"
    assert result.tools_used == ["query_document_database", "calculate"]
    assert result.calculation.formatted == "15.3425"
    assert (result.sources[0].document_name, result.sources[0].page_number) == ("ACME Annual Report 2025.pdf", 2)


async def test_full_agent_run_over_streamable_http(http_server, db, committed_database_url):
    settings = Settings(app_env="test", embedding_provider="hashing", mcp_transport="streamable-http",
                        mcp_server_url=f"{http_server}/mcp", evidence_min_score=0.05)
    result = await AgentService(db, growth_llm(), MCPToolClient(settings), settings).answer("What was the revenue growth?")
    assert result.status == "answered" and result.calculation.formatted == "15.3425" and result.sources[0].page_number == 2


async def test_agent_degrades_cleanly_when_the_tool_server_is_down(db):
    settings = Settings(app_env="test", mcp_transport="streamable-http", mcp_server_url="http://127.0.0.1:9/mcp")
    result = await AgentService(db, ScriptedLLM(), MCPToolClient(settings), settings).answer("anything?")
    assert result.status == "error" and "unavailable" in result.answer
