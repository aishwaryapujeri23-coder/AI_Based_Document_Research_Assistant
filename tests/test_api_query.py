"""POST /query and the surrounding workflow, end to end over HTTP. Real: API, ingestion, pgvector, agent graph,
MCP tools. Scripted: the LLM only."""

import re
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import select

from app.api import deps
from app.api.ratelimit import SlidingWindowRateLimiter
from app.mcp.client import MCPConnectionError
from app.models import QueryHistory
from tests.agent_support import ScriptedLLM, llm_error
from tests.conftest import make_client
from tests.pdf_factory import make_pdf

RISK = {"intent": "document_qa", "steps": [{"tool": "search_documents", "arguments": {"query": "supply chain disruption semiconductor risk"}}]}


def idx(messages, marker):
    return int(re.search(rf'<passage index="(\d+)"(?:(?!</passage>).)*?{re.escape(marker)}', messages[-1].content, re.S).group(1))


@pytest.fixture
def api(make_app, tool_client):
    def build(llm=None, **overrides):
        app = make_app(**{"evidence_min_score": 0.05, **overrides})
        app.state.llm = llm  # get_llm_dep returns the cached client; None keeps the real "not configured" behaviour
        app.dependency_overrides[deps.get_tool_client_dep] = lambda: tool_client
        return app
    return build


async def upload(c, data=None, name="ACME Annual Report 2025.pdf"):
    response = await c.post("/api/v1/documents/upload", files={"file": (name, data or make_pdf(), "application/pdf")})
    assert response.status_code == 201, response.text
    return response.json()


class TestAskQuestion:
    async def test_upload_then_ask_returns_a_cited_answer(self, api, db):
        llm = ScriptedLLM(analyze_query=RISK, generate_answer=lambda m: f"Supply chain disruption is the main risk [{idx(m, 'semiconductor')}].")
        async with make_client(api(llm)) as c:
            doc = await upload(c)
            response = await c.post("/api/v1/query", json={"question": "What is the main risk?"})
            body = response.json()
            assert response.status_code == 200 and body["status"] == "answered" and body["route"] == "rag"
            assert body["answer"].startswith("Supply chain disruption")
            top = body["sources"][0]
            assert (top["document_name"], top["document_id"], top["page_number"], top["section_title"], top["cited"]) == (
                "ACME Annual Report 2025.pdf", doc["id"], 3, "Risk Factors", True)
            assert body["request_id"] == response.headers["x-request-id"]
            assert [s["node"] for s in body["steps"]][:3] == ["analyze_query", "plan_tools", "execute_tools"]
            assert body["timings"]["total_ms"] > 0 and body["tool_calls"][0]["tool"] == "search_documents"

    async def test_multi_step_question_returns_the_calculation(self, api):
        llm = ScriptedLLM(
            analyze_query={"intent": "multi_step", "needs_calculation": True, "steps": [
                {"tool": "query_document_database", "arguments": {"query_name": "search_text", "keyword": "Revenue 4,210"}}]},
            plan_calculation=lambda m: {"values": [{"name": "r25", "value": 4210, "source": idx(m, "Revenue 4,210"), "quote": "Revenue 4,210 3,650"},
                                                   {"name": "r24", "value": 3650, "source": idx(m, "Revenue 4,210"), "quote": "Revenue 4,210 3,650"}],
                                        "expression": "({r25} - {r24}) / {r24} * 100"},
            generate_answer=lambda m: f"Revenue grew 15.34% [{idx(m, 'Revenue 4,210')}].")
        async with make_client(api(llm)) as c:
            await upload(c)
            body = (await c.post("/api/v1/query", json={"question": "What was revenue growth from 2024 to 2025?"})).json()
        assert body["route"] == "rag+calculator" and body["calculation"]["formatted"] == "15.3425"
        assert body["calculation"]["expression"] == "(4210 - 3650) / 3650 * 100" and body["sources"][0]["page_number"] == 2

    async def test_insufficient_evidence_is_a_normal_200(self, api):
        llm = ScriptedLLM(analyze_query={"intent": "document_qa", "steps": [{"tool": "search_documents", "arguments": {"query": "quantum chromodynamics lattice"}}]})
        async with make_client(api(llm, evidence_min_score=0.5)) as c:
            await upload(c)
            response = await c.post("/api/v1/query", json={"question": "What does it say about quantum chromodynamics?"})
        assert response.status_code == 200 and response.json()["status"] == "insufficient_evidence"

    async def test_document_scope_is_applied(self, api):
        llm = ScriptedLLM(analyze_query=RISK, generate_answer="Recall procedures [1].")
        async with make_client(api(llm, evidence_min_score=0.0)) as c:
            await upload(c)
            other = await upload(c, make_pdf(pages=[["Product Safety", "Battery recall procedures for faulty supply units are strict."]], title="Other"), "Other.pdf")
            body = (await c.post("/api/v1/query", json={"question": "supply risk?", "document_ids": [other["id"]]})).json()
        assert {s["document_name"] for s in body["sources"]} == {"Other.pdf"}

    async def test_run_is_recorded_and_visible_in_history_and_metrics(self, api, db):
        llm = ScriptedLLM(analyze_query=RISK, generate_answer="Supply chain [1].")
        async with make_client(api(llm)) as c:
            await upload(c)
            await c.post("/api/v1/query", json={"question": "What is the risk?"}, headers={"X-Request-ID": "client-trace-0001"})
            history = (await c.get("/api/v1/queries")).json()["items"]
            metrics = (await c.get("/api/v1/metrics")).json()
        assert history[0]["request_id"] == "client-trace-0001" and history[0]["status"] == "answered" and history[0]["route"] == "rag"
        assert db.scalars(select(QueryHistory)).one().intent == "document_qa"
        assert metrics["queries"]["total"] == 1 and metrics["queries"]["by_status"] == {"answered": 1}
        assert metrics["tools"]["per_tool"][0]["tool"] == "search_documents" and metrics["tools"]["success_rate"] == 1.0
        assert metrics["storage"] == {"documents": 1, "chunks": 5}


class TestRequestValidation:
    @pytest.mark.parametrize("body, code", [
        ({"question": ""}, "validation_error"), ({"question": "x" * 2001}, "validation_error"), ({}, "validation_error"),
        ({"question": "hi", "document_ids": ["nope"]}, "validation_error"), ({"question": "hi", "document_ids": ["00000000-0000-0000-0000-00000000000%d" % (i % 10) for i in range(21)]}, "validation_error"),
        ({"question": "   "}, "invalid_query"),
    ])
    async def test_invalid_requests_are_422_and_never_reach_the_llm(self, api, body, code):
        llm = ScriptedLLM()
        async with make_client(api(llm)) as c:
            response = await c.post("/api/v1/query", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == code and llm.calls == []

    async def test_non_json_body_is_422(self, api):
        async with make_client(api(ScriptedLLM())) as c:
            assert (await c.post("/api/v1/query", content="question=hi", headers={"content-type": "text/plain"})).status_code == 422


class TestInfrastructureFailures:
    async def test_unconfigured_llm_is_503_but_documents_still_work(self, api):
        async with make_client(api(llm=None)) as c:
            assert (await upload(c))["page_count"] == 4
            response = await c.post("/api/v1/query", json={"question": "hello?"})
            assert (await c.get("/api/v1/documents")).status_code == 200
        error = response.json()["error"]
        assert response.status_code == 503 and error["code"] == "not_configured" and "GROQ_API_KEY" in error["message"]

    @pytest.mark.parametrize("code, status", [("rate_limit", 502), ("timeout", 502), ("auth", 502), ("unavailable", 503)])
    async def test_provider_failures_map_to_502_or_503(self, api, code, status):
        llm = ScriptedLLM(analyze_query=llm_error(code))
        async with make_client(api(llm)) as c:
            response = await c.post("/api/v1/query", json={"question": "anything?"})
        error = response.json()["error"]
        assert response.status_code == status and error["code"] == code and "simulated" not in response.text and error["message"]

    async def test_tool_server_down_is_503(self, api, db):
        class Down:
            @asynccontextmanager
            async def connect(self):
                raise MCPConnectionError("down")
                yield
        app = api(ScriptedLLM())
        app.dependency_overrides[deps.get_tool_client_dep] = lambda: Down()
        async with make_client(app) as c:
            response = await c.post("/api/v1/query", json={"question": "anything?"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "tools_unavailable"
        assert db.scalars(select(QueryHistory)).one().status == "error"  # failures are recorded too

    async def test_query_rate_limit(self, api):
        app = api(ScriptedLLM(analyze_query={"intent": "out_of_scope"}, direct_answer="Hi!"))
        app.state.limiters["query"] = SlidingWindowRateLimiter(2, 60)
        async with make_client(app) as c:
            codes = [(await c.post("/api/v1/query", json={"question": "hello"})).status_code for _ in range(3)]
            blocked = await c.post("/api/v1/query", json={"question": "hello"})
        assert codes == [200, 200, 429] and blocked.headers["retry-after"].isdigit() and blocked.json()["error"]["code"] == "rate_limited"
