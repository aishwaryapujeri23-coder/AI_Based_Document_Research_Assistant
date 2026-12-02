#!/usr/bin/env python3
"""End-to-end smoke test against a RUNNING stack (standard library only).

    python scripts/smoke_test.py                              # via the frontend/nginx on :8080
    python scripts/smoke_test.py --base-url http://localhost:8000
    python scripts/smoke_test.py --require-llm                # fail (instead of skip) if the LLM is not configured

Uploads the fictional sample report, then checks: health, upload, list/detail, original PDF, a simple RAG question,
a multi-step RAG + calculator question with page citations, metrics and history. Removes what it uploaded.
Exit code 0 = all checks passed (LLM checks may be skipped), 1 = a check failed.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample" / "Helios_Dynamics_Annual_Report_FY2025.pdf"
results: list[tuple[str, str, str]] = []


def call(method: str, url: str, body: bytes | None = None, headers: dict[str, str] | None = None, timeout: int = 180) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, {k.lower(): v for k, v in response.headers.items()}, response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def js(method: str, url: str, payload: dict | None = None, **kw) -> tuple[int, dict]:
    status, _, raw = call(method, url, json.dumps(payload).encode() if payload is not None else None, {"Content-Type": "application/json"} if payload is not None else {}, **kw)
    try:
        return status, json.loads(raw) if raw else {}
    except ValueError:
        return status, {"raw": raw[:200].decode("latin-1")}


def multipart(filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/pdf\r\n\r\n').encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def record(name: str, ok: bool | None, detail: str = "") -> bool:
    status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def run(base: str, require_llm: bool, keep: bool) -> int:
    api = base.rstrip("/") + "/api/v1"

    status, health = js("GET", f"{api}/health?deep=true")
    checks = health.get("checks", {})
    record("health: database + pgvector", status == 200 and checks.get("database", {}).get("status") == "ok" and checks.get("pgvector", {}).get("status") == "ok", f"overall={health.get('status')}")
    record("health: MCP tool server reachable", checks.get("mcp_server", {}).get("status") == "ok", checks.get("mcp_server", {}).get("detail") or "")
    llm_ok = checks.get("llm", {}).get("status") == "ok"
    record("health: LLM configured", llm_ok if require_llm else (True if llm_ok else None), checks.get("llm", {}).get("detail") or "")

    body, ctype = multipart(SAMPLE.name, SAMPLE.read_bytes())
    status, _, raw = call("POST", f"{api}/documents/upload", body, {"Content-Type": ctype})
    uploaded = status == 201
    payload = json.loads(raw)
    if status == 409:  # already there from an earlier run: use it, and do not delete it afterwards
        doc_id = payload["error"]["details"]["existing_document_id"]
        record("upload sample report", True, "already present (reusing)")
    else:
        doc_id = payload.get("id", "")
        record("upload sample report", uploaded and payload.get("page_count") == 8, f"HTTP {status}; pages={payload.get('page_count')} chunks={payload.get('chunk_count')}")

    try:
        status, listing = js("GET", f"{api}/documents")
        record("list documents", status == 200 and any(d["id"] == doc_id for d in listing.get("items", [])))
        status, detail = js("GET", f"{api}/documents/{doc_id}")
        sections = {s["title"]: s["first_page"] for s in detail.get("sections", [])}
        record("document details: section map", sections.get("Risk Factors") == 4 and sections.get("Outlook") == 7, f"{len(sections)} sections")
        status, headers, pdf = call("GET", f"{api}/documents/{doc_id}/file")
        record("original PDF is served", status == 200 and pdf.startswith(b"%PDF-") and "pdf" in headers.get("content-type", ""))

        scope = [doc_id]
        status, answer = js("POST", f"{api}/query", {"question": "What are the major risks mentioned in the annual report?", "document_ids": scope})
        if status == 503 and not require_llm:
            record("RAG question", None, f"skipped: {answer.get('error', {}).get('code')}")
            record("multi-step RAG + calculator question", None, "skipped: LLM not configured")
        else:
            pages = {s["page_number"] for s in answer.get("sources", [])}
            record("RAG question: answered with page citations", status == 200 and answer.get("status") == "answered" and bool(pages & {4, 5}),
                   f"status={answer.get('status')} route={answer.get('route')} pages={sorted(p for p in pages if p)}")
            status, growth = js("POST", f"{api}/query", {"question": "What was the percentage growth in revenue from fiscal 2024 to fiscal 2025?", "document_ids": scope})
            calc = growth.get("calculation") or {}
            formatted = calc.get("formatted")
            ok = status == 200 and "calculate" in growth.get("tools_used", []) and formatted is not None and abs(float(formatted) - 15.3425) < 0.01
            record("multi-step RAG + calculator question", ok, f"calculation={calc.get('expression')} = {formatted}; pages={sorted({s['page_number'] for s in growth.get('sources', []) if s['page_number']})}")
            record("answer shows its work (steps + tool calls)", bool(growth.get("steps")) and bool(growth.get("tool_calls")), f"{len(growth.get('steps', []))} steps")
            status, nope = js("POST", f"{api}/query", {"question": "What was the CEO's total compensation in fiscal 2025?", "document_ids": scope})
            record("unanswerable question (informational)", None, f"status={nope.get('status')}; answer={str(nope.get('answer'))[:90]!r}")

        status, metrics = js("GET", f"{api}/metrics")
        record("metrics endpoint", status == 200 and metrics["storage"]["documents"] >= 1, f"questions={metrics['queries']['total']} tool_success={metrics['tools']['success_rate']}")
        status, history = js("GET", f"{api}/queries?limit=5")
        record("query history endpoint", status == 200 and "items" in history)
    finally:
        if uploaded and not keep:
            status, _, _ = call("DELETE", f"{api}/documents/{doc_id}")
            record("cleanup: delete uploaded document", status == 204)

    failed = [r for r in results if r[1] == "FAIL"]
    print(f"\n{sum(r[1] == 'PASS' for r in results)} passed, {len(failed)} failed, {sum(r[1] == 'SKIP' for r in results)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--require-llm", action="store_true")
    parser.add_argument("--keep", action="store_true", help="do not delete the uploaded sample document")
    args = parser.parse_args()
    try:
        sys.exit(run(args.base_url, args.require_llm, args.keep))
    except urllib.error.URLError as exc:
        print(f"Cannot reach {args.base_url}: {exc.reason}. Is the stack running (docker compose up --build)?", file=sys.stderr)
        sys.exit(1)
