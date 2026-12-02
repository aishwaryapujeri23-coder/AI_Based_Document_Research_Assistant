import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.api import deps
from app.api.ratelimit import SlidingWindowRateLimiter
from app.core.logging import JsonFormatter
from app.mcp.client import MCPConnectionError
from app.models import QueryHistory, ToolExecutionLog
from tests.conftest import make_client
from tests.pdf_factory import make_pdf


class FakeToolClient:
    def __init__(self, tools: int = 4, fail: bool = False) -> None:
        self.tools, self.fail = tools, fail

    @asynccontextmanager
    async def connect(self, retries: int = 1, backoff_seconds: float = 0.5):
        if self.fail:
            raise MCPConnectionError("down")
        yield SimpleNamespace(tools={f"t{i}": None for i in range(self.tools)})


class TestHealth:
    async def test_reports_database_pgvector_and_unconfigured_llm_as_degraded(self, client):
        response = await client.get("/api/v1/health")
        body = response.json()
        assert response.status_code == 200 and body["status"] == "degraded" and body["version"]
        assert body["checks"]["database"]["status"] == "ok"
        assert body["checks"]["pgvector"] == {"status": "ok", "detail": "v0.6.0"}
        assert body["checks"]["llm"]["status"] == "not_configured" and "GROQ_API_KEY" in body["checks"]["llm"]["detail"]
        assert body["checks"]["mcp_server"]["status"] == "skipped"

    async def test_fully_ok_when_llm_configured(self, make_app):
        app = make_app(groq_api_key=SecretStr("k"), groq_model="some-model")
        async with make_client(app) as c:
            body = (await c.get("/api/v1/health")).json()
        assert body["status"] == "ok" and body["checks"]["llm"]["detail"] == "groq:some-model" and "k" != body["checks"]["llm"]["detail"]

    @pytest.mark.parametrize("fake, status, detail", [(FakeToolClient(4), "ok", "4 tools"), (FakeToolClient(fail=True), "unavailable", "could not connect")])
    async def test_deep_check_probes_the_tool_server(self, make_app, fake, status, detail):
        app = make_app(groq_api_key=SecretStr("k"), groq_model="m")
        app.dependency_overrides[deps.get_tool_client_dep] = lambda: fake
        async with make_client(app) as c:
            body = (await c.get("/api/v1/health", params={"deep": "true"})).json()
        assert body["checks"]["mcp_server"] == {"status": status, "detail": detail}
        assert body["status"] == ("ok" if status == "ok" else "degraded")

    async def test_database_outage_is_503_without_leaking_details(self, make_app):
        class Broken:
            def execute(self, *a, **k): raise RuntimeError("connection to db failed password=hunter2")
            def close(self): pass
        app = make_app()
        app.dependency_overrides[deps.get_db] = lambda: Broken()
        async with make_client(app) as c:
            response = await c.get("/api/v1/health")
        assert response.status_code == 503 and response.json()["status"] == "unhealthy"
        assert "hunter2" not in response.text and response.json()["checks"]["database"]["detail"] == "connection failed"


class TestMetrics:
    def seed(self, db):
        now = datetime.now(timezone.utc)
        rows = [("answered", "rag", 100.0, 20.0, 60.0, 0), ("answered", "rag+calculator", 300.0, 30.0, 200.0, 1),
                ("insufficient_evidence", "rag", 50.0, 10.0, 0.0, 2), ("error", "error", 10.0, 0.0, 0.0, 3000)]
        for status, route, total, retr, llm, age_hours in rows:
            q = QueryHistory(query="q", status=status, route=route, total_latency_ms=total, retrieval_latency_ms=retr, llm_latency_ms=llm,
                             created_at=now - timedelta(hours=age_hours))
            db.add(q)
            db.flush()
            db.add_all([ToolExecutionLog(query_id=q.id, tool_name="search_documents", success=status != "error", latency_ms=retr, created_at=q.created_at),
                        ToolExecutionLog(query_id=q.id, tool_name="calculate", success=True, latency_ms=2.0, created_at=q.created_at)] if route == "rag+calculator"
                       else [ToolExecutionLog(query_id=q.id, tool_name="search_documents", success=status != "error", latency_ms=retr, created_at=q.created_at)])
        db.flush()

    async def test_empty_database_has_null_rates_not_division_errors(self, client):
        body = (await client.get("/api/v1/metrics")).json()
        assert body["queries"]["total"] == 0 and body["queries"]["error_rate"] is None and body["tools"]["success_rate"] is None
        assert body["queries"]["total_latency_ms"] == {"avg": None, "p50": None, "p95": None}

    async def test_aggregates_queries_and_tools(self, client, db):
        self.seed(db)
        body = (await client.get("/api/v1/metrics")).json()
        q, t = body["queries"], body["tools"]
        assert q["total"] == 4 and q["by_status"] == {"answered": 2, "insufficient_evidence": 1, "error": 1}
        assert q["by_route"] == {"rag": 2, "rag+calculator": 1, "error": 1}
        assert (q["insufficient_evidence_rate"], q["error_rate"]) == (0.25, 0.25)
        assert q["total_latency_ms"]["avg"] == 115.0 and q["total_latency_ms"]["p50"] == 75.0
        assert q["avg_retrieval_ms"] == 15.0
        per_tool = {x["tool"]: x for x in t["per_tool"]}
        assert per_tool["search_documents"]["calls"] == 4 and per_tool["search_documents"]["success_rate"] == 0.75
        assert per_tool["calculate"] == {"tool": "calculate", "calls": 1, "success_rate": 1.0, "avg_latency_ms": 2.0}
        assert t["total_calls"] == 5 and t["success_rate"] == 0.8

    async def test_window_excludes_old_rows(self, client, db):
        self.seed(db)  # the 'error' row is 3000 hours old
        body = (await client.get("/api/v1/metrics", params={"hours": 24})).json()
        assert body["window_hours"] == 24 and body["queries"]["total"] == 3 and "error" not in body["queries"]["by_status"]

    async def test_legacy_rows_without_status_are_counted_as_unknown(self, client, db):
        db.add(QueryHistory(query="old", status=None, route=None))
        db.flush()
        assert (await client.get("/api/v1/metrics")).json()["queries"]["by_status"] == {"unknown": 1}

    async def test_process_counters_track_routes_with_templates_not_raw_paths(self, client):
        await client.get("/api/v1/documents")
        await client.get("/api/v1/documents/00000000-0000-0000-0000-000000000001")
        process = (await client.get("/api/v1/metrics")).json()["process"]
        routes = {(r["method"], r["route"]): r for r in process["routes"]}
        assert routes[("GET", "/api/v1/documents")]["requests"] == 1
        assert routes[("GET", "/api/v1/documents/{document_id}")]["status_classes"] == {"4xx": 1}
        assert process["requests_total"] >= 2 and process["uptime_seconds"] >= 0

    async def test_random_unmatched_urls_share_one_metrics_label(self, client):
        for i in range(25):
            await client.get(f"/scan/{i}/wp-login.php")
        routes = {(r["method"], r["route"]): r for r in (await client.get("/api/v1/metrics")).json()["process"]["routes"]}
        assert routes[("GET", "unmatched")]["requests"] == 25 and not any("wp-login" in r for _, r in routes)

    async def test_bad_window_is_rejected(self, client):
        assert (await client.get("/api/v1/metrics", params={"hours": 0})).status_code == 422

    async def test_query_history_endpoint(self, client, db):
        db.add(QueryHistory(query="what is revenue?", status="answered", route="rag", tools_used=["search_documents"], retrieval_count=3, total_latency_ms=12.0))
        db.flush()
        item = (await client.get("/api/v1/queries")).json()["items"][0]
        assert (item["query"], item["status"], item["tools_used"], item["retrieval_count"]) == ("what is revenue?", "answered", ["search_documents"], 3)


class TestRequestContext:
    async def test_valid_request_id_is_propagated_and_invalid_one_replaced(self, client):
        ok = await client.get("/api/v1/health", headers={"X-Request-ID": "trace-12345678"})
        bad = await client.get("/api/v1/health", headers={"X-Request-ID": "x\ninjected: header"})
        short = await client.get("/api/v1/health", headers={"X-Request-ID": "abc"})
        assert ok.headers["x-request-id"] == "trace-12345678"
        assert re.fullmatch(r"[0-9a-f]{32}", bad.headers["x-request-id"]) and re.fullmatch(r"[0-9a-f]{32}", short.headers["x-request-id"])

    async def test_security_headers_and_no_store(self, client):
        h = (await client.get("/api/v1/documents")).headers
        assert (h["x-content-type-options"], h["referrer-policy"], h["cache-control"]) == ("nosniff", "no-referrer", "no-store")

    async def test_access_log_carries_request_id_route_template_and_status(self, client):
        lines = []

        class Capture(logging.Handler):
            def emit(self, record): lines.append(json.loads(JsonFormatter().format(record)))  # format while the contextvar is still set

        logger = logging.getLogger("app.access")
        handler, old = Capture(), logger.level
        logger.addHandler(handler), logger.setLevel(logging.INFO)
        try:
            response = await client.get("/api/v1/documents/00000000-0000-0000-0000-000000000009")
        finally:
            logger.removeHandler(handler), logger.setLevel(old)
        line = lines[-1]
        assert (line["request_id"], line["method"], line["status"], line["route"]) == (response.headers["x-request-id"], "GET", 404, "/api/v1/documents/{document_id}")
        assert line["duration_ms"] >= 0


class TestErrorHandling:
    async def test_unhandled_exception_returns_generic_500_without_internals(self, make_app):
        app = make_app()

        @app.get("/boom")
        def boom():
            raise RuntimeError("db password=hunter2 at /srv/app/secret.py")

        async with make_client(app, raise_app_exceptions=False) as c:
            response = await c.get("/boom")
        body = response.json()["error"]
        assert response.status_code == 500 and body["code"] == "internal_error" and body["message"] == "An unexpected error occurred."
        assert "hunter2" not in response.text and "secret.py" not in response.text and "Traceback" not in response.text
        assert body["request_id"] == response.headers["x-request-id"]

    async def test_unknown_route_and_wrong_method_use_the_same_envelope(self, client):
        missing, wrong = await client.get("/api/v1/nope"), await client.put("/api/v1/documents")
        assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_found")
        assert (wrong.status_code, wrong.json()["error"]["code"]) == (405, "method_not_allowed")

    async def test_invalid_body_is_422_even_when_the_llm_is_not_configured(self, client):
        assert (await client.post("/api/v1/query", json={"question": ""})).status_code == 422  # not 503: validation comes first

    async def test_validation_errors_never_echo_submitted_values(self, client):
        response = await client.post("/api/v1/query", json={"question": "", "document_ids": ["super-secret-value"]})
        assert response.status_code == 422 and "super-secret-value" not in response.text
        fields = {d["field"] for d in response.json()["error"]["details"]}
        assert {"question", "document_ids.0"} <= fields


class TestCors:
    async def test_allowed_origin_is_echoed_without_credentials(self, client):
        response = await client.options("/api/v1/query", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                                                  "Access-Control-Request-Headers": "content-type"})
        assert response.status_code == 200 and response.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert "access-control-allow-credentials" not in response.headers

    async def test_unknown_origin_gets_no_cors_headers(self, client):
        response = await client.options("/api/v1/query", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in response.headers
        simple = await client.get("/api/v1/documents", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in simple.headers

    async def test_request_id_is_exposed_to_browsers(self, client):
        response = await client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        assert "x-request-id" in response.headers["access-control-expose-headers"].lower()


class TestRateLimiting:
    class Clock:
        now = 1000.0
        def __call__(self): return self.now

    async def test_limit_returns_429_with_retry_after_then_recovers(self, make_app):
        clock = self.Clock()
        app = make_app()
        app.state.limiters["upload"] = SlidingWindowRateLimiter(2, 60, clock=clock)
        async with make_client(app) as c:
            codes = [(await c.post("/api/v1/documents/upload", files={"file": ("a.txt", b"x")})).status_code for _ in range(2)]
            blocked = await c.post("/api/v1/documents/upload", files={"file": ("a.txt", b"x")})
            assert codes == [415, 415] and blocked.status_code == 429  # rejected uploads still count
            assert blocked.json()["error"]["code"] == "rate_limited" and 1 <= int(blocked.headers["retry-after"]) <= 61
            clock.now += 61
            assert (await c.post("/api/v1/documents/upload", files={"file": ("a.txt", b"x")})).status_code == 415

    async def test_proxy_header_is_ignored_unless_trusted(self, make_app):
        for trust, expected in ((False, [200, 200, 429]), (True, [200, 200, 200])):
            app = make_app(trust_proxy_headers=trust)
            app.state.limiters["query"] = SlidingWindowRateLimiter(2, 60)
            async with make_client(app) as c:
                codes = []
                for i in range(3):
                    r = await c.post("/api/v1/query", json={"question": ""}, headers={"X-Forwarded-For": f"10.0.0.{i}"})  # 422: no agent needed
                    codes.append(429 if r.status_code == 429 else 200)  # 422 counts as 'not limited'
            assert codes == expected, f"trust_proxy_headers={trust}"

    async def test_read_endpoints_are_not_rate_limited_by_upload_budget(self, make_app):
        app = make_app()
        app.state.limiters["upload"] = SlidingWindowRateLimiter(1, 60)
        async with make_client(app) as c:
            assert [(await c.get("/api/v1/documents")).status_code for _ in range(5)] == [200] * 5


class TestSlidingWindowUnit:
    def test_hits_expire_individually(self):
        t = [0.0]
        limiter = SlidingWindowRateLimiter(2, 10, clock=lambda: t[0])
        assert limiter.check("a") is None
        t[0] = 6
        assert limiter.check("a") is None and limiter.check("a") == 5  # oldest hit leaves the window at t=10
        t[0] = 10.5
        assert limiter.check("a") is None  # only the first hit expired

    def test_keys_are_independent(self):
        limiter = SlidingWindowRateLimiter(1, 60)
        assert limiter.check("a") is None and limiter.check("b") is None and limiter.check("a") is not None

    def test_memory_is_bounded_under_key_churn(self):
        t = [0.0]
        limiter = SlidingWindowRateLimiter(1, 1, clock=lambda: t[0])
        for i in range(10_001):
            limiter.check(f"k{i}")
        t[0] = 5
        limiter.check("trigger")
        assert len(limiter._hits) < 10_001


class TestDocsExposure:
    async def test_swagger_available_in_development_hidden_in_production(self, make_app):
        async with make_client(make_app()) as c:
            assert (await c.get("/docs")).status_code == 200 and (await c.get("/openapi.json")).status_code == 200
        async with make_client(make_app(app_env="production")) as c:
            assert (await c.get("/docs")).status_code == 404 and (await c.get("/openapi.json")).status_code == 404

    async def test_openapi_documents_every_required_endpoint(self, client):
        paths = (await client.get("/openapi.json")).json()["paths"]
        required = {("post", "/api/v1/documents/upload"), ("get", "/api/v1/documents"), ("get", "/api/v1/documents/{document_id}"),
                    ("delete", "/api/v1/documents/{document_id}"), ("post", "/api/v1/query"), ("get", "/api/v1/health"), ("get", "/api/v1/metrics")}
        assert {(m, p) for p, ops in paths.items() for m in ops} >= required


class TestSizeLimitMiddleware:
    """Driven at the ASGI level so we can observe whether the body is ever read."""

    @staticmethod
    async def run(headers, chunks, limit=100):
        from app.api.middleware import RequestSizeLimitMiddleware
        reads, started, sent = [], [], []

        async def inner(scope, receive, send):
            started.append(1)
            while True:
                message = await receive()
                reads.append(len(message.get("body", b"")))
                if not message.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        queue = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]

        async def receive():
            return queue.pop(0)

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/x", "headers": headers, "state": {"request_id": "r-1"}}
        try:
            await RequestSizeLimitMiddleware(inner, limit)(scope, receive, send)
            error = None
        except Exception as exc:  # the streaming cut-off raises inside the app (FastAPI turns it into a 413 response)
            error = exc
        return reads, started, sent, error

    async def test_declared_oversize_is_rejected_without_starting_the_app_or_reading_the_body(self):
        reads, started, sent, _ = await self.run([(b"content-length", b"5000")], [b"x" * 5000])
        assert started == [] and reads == [] and sent[0]["status"] == 413

    async def test_undeclared_oversize_is_cut_off_after_the_limit(self):
        reads, started, _, error = await self.run([], [b"x" * 60, b"x" * 60, b"x" * 60])
        assert started == [1] and getattr(error, "status_code", None) == 413 and sum(reads) <= 60

    async def test_bodies_within_the_limit_and_get_requests_pass_through(self):
        reads, started, sent, error = await self.run([(b"content-length", b"90")], [b"x" * 90])
        assert error is None and sum(reads) == 90 and sent[0]["status"] == 200
