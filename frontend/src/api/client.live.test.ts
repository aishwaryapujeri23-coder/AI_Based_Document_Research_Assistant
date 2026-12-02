// @vitest-environment node
/**
 * Live contract test: the real API client against a RUNNING backend. Skipped unless LIVE_API_URL is set.
 *
 *   LIVE_API_URL=http://127.0.0.1:8000 npm test -- client.live
 *
 * It asserts response SHAPES and invariants only (not model wording), so it also works against a real LLM.
 * Each expected key list is the contract that src/api/types.ts claims; a backend change that adds, removes or
 * renames a field fails here instead of silently breaking the UI.
 * Set LIVE_REQUIRE_CALCULATION=1 to also require the growth question to produce a calculation.
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ApiError, createApiClient } from "./client";

const live = process.env.LIVE_API_URL;
const keys = (value: object) => Object.keys(value).sort();
const KEYS = {
  document: ["author", "chunk_count", "created_at", "filename", "id", "page_count", "size_bytes", "title"],
  detail: ["author", "chunk_count", "created_at", "filename", "id", "page_count", "pdf_metadata", "sections", "size_bytes", "title"],
  list: ["items", "limit", "offset", "total"],
  section: ["first_page", "last_page", "title"],
  result: ["answer", "calculation", "error_code", "intent", "llm_calls", "query", "request_id", "retrieval_count", "route", "sources", "status", "steps", "timings", "tool_calls", "tools_used", "warnings"],
  source: ["cited", "document_id", "document_name", "index", "page_number", "score", "section_title", "snippet"],
  toolCall: ["arguments", "error_code", "latency_ms", "ok", "summary", "tool"],
  step: ["detail", "duration_ms", "node", "status"],
  timings: ["llm_ms", "retrieval_ms", "total_ms"],
  calculation: ["expression", "formatted", "inputs", "result"],
  calcInput: ["label", "name", "quote", "source", "value"],
  health: ["checks", "status", "version"],
  check: ["detail", "status"],
  metrics: ["process", "queries", "storage", "tools", "window_hours"],
  queryMetrics: ["avg_llm_ms", "avg_retrieval_ms", "by_route", "by_status", "error_rate", "insufficient_evidence_rate", "total", "total_latency_ms"],
  toolMetrics: ["per_tool", "success_rate", "total_calls"],
  perTool: ["avg_latency_ms", "calls", "success_rate", "tool"],
  history: ["id", "intent", "query", "request_id", "retrieval_count", "route", "status", "tools_used", "total_latency_ms", "created_at"].sort(),
};

describe.skipIf(!live)("live API contract", () => {
  const api = createApiClient({ baseUrl: `${live}/api/v1`, timeoutMs: 90_000 });
  const pdf = readFileSync(new URL("../test/fixtures/sample-report.pdf", import.meta.url));
  let documentId = "";

  it("GET /health matches the Health type", async () => {
    const health = await api.health(true);
    expect(keys(health)).toEqual(KEYS.health);
    expect(["ok", "degraded", "unhealthy"]).toContain(health.status);
    for (const check of Object.values(health.checks)) expect(keys(check)).toEqual(KEYS.check);
    expect(health.checks.database?.status).toBe("ok");
    expect(health.checks.pgvector?.status).toBe("ok");
    expect(health.checks.mcp_server?.status).toBe("ok");
  });

  it("POST /documents/upload then GET list and detail", async () => {
    const doc = await api.uploadDocument(new File([pdf], "Contract Test Report.pdf", { type: "application/pdf" }));
    documentId = doc.id;
    expect(keys(doc)).toEqual(KEYS.document);
    expect(doc).toMatchObject({ filename: "Contract Test Report.pdf", page_count: 4 });

    const list = await api.listDocuments();
    expect(keys(list)).toEqual(KEYS.list);
    expect(list.items.map((d) => d.id)).toContain(doc.id);
    for (const item of list.items) expect(keys(item)).toEqual(KEYS.document);

    const detail = await api.getDocument(doc.id);
    expect(keys(detail)).toEqual(KEYS.detail);
    expect(detail.sections.length).toBeGreaterThan(0);
    for (const section of detail.sections) expect(keys(section)).toEqual(KEYS.section);
  });

  it("serves the original PDF at the URL the source viewer uses", async () => {
    const response = await fetch(api.fileUrl(documentId, 3).split("#")[0]!);
    expect(response.headers.get("content-type")).toBe("application/pdf");
    expect(new TextDecoder().decode((await response.arrayBuffer()).slice(0, 5))).toBe("%PDF-");
    expect(api.fileUrl(documentId, 3)).toMatch(/#page=3$/);
  });

  it("POST /query returns a QueryResult with consistent sources, tools and timings", async () => {
    const result = await api.query("What are the major risks mentioned in the report?", [documentId]);
    expect(keys(result)).toEqual(KEYS.result);
    expect(["answered", "insufficient_evidence"]).toContain(result.status);
    expect(result.answer.length).toBeGreaterThan(0);
    expect(result.request_id).toMatch(/^[0-9a-f]{32}$|^[\w.-]{8,64}$/);
    for (const source of result.sources) {
      expect(keys(source)).toEqual(KEYS.source);
      expect(source.page_number === null || (source.page_number >= 1 && source.page_number <= 4)).toBe(true);
      expect(source.document_id).toBe(documentId);
    }
    for (const call of result.tool_calls) expect(keys(call)).toEqual(KEYS.toolCall);
    for (const step of result.steps) expect(keys(step)).toEqual(KEYS.step);
    expect(keys(result.timings)).toEqual(KEYS.timings);
    expect(result.steps.map((s) => s.node)[0]).toBe("analyze_query");
    expect([...new Set(result.tool_calls.map((c) => c.tool))]).toEqual(result.tools_used);
    expect(result.timings.total_ms).toBeGreaterThanOrEqual(result.timings.retrieval_ms);
  });

  it("a multi-step question exposes the calculation in the shape the UI renders", async () => {
    const result = await api.query("What was the revenue growth percentage from 2024 to 2025?", [documentId]);
    if (process.env.LIVE_REQUIRE_CALCULATION) expect(result.calculation).not.toBeNull();
    if (result.calculation) {
      expect(keys(result.calculation)).toEqual(KEYS.calculation);
      for (const input of result.calculation.inputs) expect(keys(input)).toEqual(KEYS.calcInput);
      expect(result.tools_used).toContain("calculate");
    }
  });

  it("errors arrive as ApiError with the documented codes", async () => {
    const duplicate = await api.uploadDocument(new File([pdf], "again.pdf", { type: "application/pdf" })).catch((e) => e);
    expect(duplicate).toBeInstanceOf(ApiError);
    expect(duplicate).toMatchObject({ status: 409, code: "duplicate_document", details: { existing_document_id: documentId } });
    expect(duplicate.requestId).toBeTruthy();

    const missing = await api.getDocument("00000000-0000-0000-0000-000000000000").catch((e) => e);
    expect(missing).toMatchObject({ status: 404, code: "document_not_found" });

    const notPdf = await api.uploadDocument(new File(["hello"], "notes.txt", { type: "text/plain" })).catch((e) => e);
    expect(notPdf).toMatchObject({ status: 415, code: "unsupported_file_type" });

    const empty = await api.query("").catch((e) => e);
    expect(empty).toMatchObject({ status: 422, code: "validation_error" });
  });

  it("GET /metrics and /queries match their types after the questions above", async () => {
    const metrics = await api.metrics();
    expect(keys(metrics)).toEqual(KEYS.metrics);
    expect(keys(metrics.queries)).toEqual(KEYS.queryMetrics);
    expect(keys(metrics.tools)).toEqual(KEYS.toolMetrics);
    for (const tool of metrics.tools.per_tool) expect(keys(tool)).toEqual(KEYS.perTool);
    expect(metrics.queries.total).toBeGreaterThanOrEqual(2);
    expect(metrics.storage.documents).toBeGreaterThanOrEqual(1);

    const { items } = await api.recentQueries(5);
    expect(items.length).toBeGreaterThanOrEqual(2);
    for (const item of items) expect(keys(item)).toEqual(KEYS.history);
  });

  it("DELETE removes the document", async () => {
    await expect(api.deleteDocument(documentId)).resolves.toBeUndefined();
    await expect(api.getDocument(documentId)).rejects.toMatchObject({ status: 404 });
  });
});
