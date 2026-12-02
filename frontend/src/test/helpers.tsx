import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { ApiContext } from "../api/ApiContext";
import { createApiClient } from "../api/client";
import type { DocumentSummary, Health, Metrics, QueryResult } from "../api/types";

export interface Reply {
  status?: number;
  body?: unknown;
  headers?: Record<string, string>;
}
export type Handler = (request: { method: string; path: string; body: unknown; init: RequestInit }) => Reply | undefined | Promise<Reply | undefined>;

/** A fake `fetch` standing in for the backend: handlers return the same JSON shapes the real API does. */
export function fakeFetch(handler: Handler) {
  const calls: { method: string; path: string; body: unknown }[] = [];
  const impl = (async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const path = String(input).replace("/api/v1", "");
    const method = init.method ?? "GET";
    let body: unknown = init.body;
    if (typeof body === "string") body = JSON.parse(body);
    calls.push({ method, path, body });
    const reply = await new Promise<Reply | undefined>((resolve, reject) => {
      init.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      Promise.resolve(handler({ method, path, body, init })).then(resolve, reject);
    });
    if (!reply) return new Response(JSON.stringify({ error: { code: "not_found", message: `unhandled ${method} ${path}` } }), { status: 404 });
    const status = reply.status ?? 200;
    return new Response(status === 204 ? null : JSON.stringify(reply.body ?? {}), { status, headers: { "Content-Type": "application/json", ...reply.headers } });
  }) as typeof fetch;
  return { fetch: impl, calls };
}

export function renderWithApi(ui: ReactElement, handler: Handler) {
  const server = fakeFetch(handler);
  const api = createApiClient({ baseUrl: "/api/v1", fetch: server.fetch, timeoutMs: 5000 });
  return { ...render(<ApiContext.Provider value={api}>{ui}</ApiContext.Provider>), calls: server.calls, api };
}

export const apiError = (status: number, code: string, message: string, headers?: Record<string, string>): Reply => ({
  status, body: { error: { code, message, request_id: "req-test" } }, headers,
});

export const makeDoc = (overrides: Partial<DocumentSummary> = {}): DocumentSummary => ({
  id: "doc-1", filename: "ACME Annual Report 2025.pdf", title: "ACME Annual Report 2025", author: "ACME IR", page_count: 4, chunk_count: 5,
  size_bytes: 20480, created_at: "2026-01-02T10:00:00Z", ...overrides,
});

export const makeResult = (overrides: Partial<QueryResult> = {}): QueryResult => ({
  request_id: "req-123", query: "What is the main risk?", answer: "Supply chain disruption is the main risk [1].", status: "answered", intent: "document_qa",
  route: "rag", tools_used: ["search_documents"],
  tool_calls: [{ tool: "search_documents", arguments: { query: "main risk" }, ok: true, summary: "…", latency_ms: 12.5, error_code: null }],
  sources: [{ index: 1, document_id: "doc-1", document_name: "ACME Annual Report 2025.pdf", page_number: 3, section_title: "Risk Factors",
              snippet: "Supply chain disruption is the most significant risk facing the company.", score: 0.62, cited: true }],
  calculation: null,
  steps: [{ node: "analyze_query", status: "ok", duration_ms: 400, detail: "intent=document_qa" }, { node: "execute_tools", status: "ok", duration_ms: 40, detail: "1/1 tool calls ok" },
          { node: "generate_answer", status: "ok", duration_ms: 900, detail: "1 citation(s)" }],
  timings: { retrieval_ms: 40, llm_ms: 1300, total_ms: 1400 }, llm_calls: 2, retrieval_count: 4, warnings: [], error_code: null, ...overrides,
});

export const makeHealth = (overrides: Partial<Health> = {}): Health => ({
  status: "ok", version: "0.1.0", ...overrides,
  checks: { database: { status: "ok", detail: null }, pgvector: { status: "ok", detail: "v0.6.0" }, llm: { status: "ok", detail: "groq:model" },
            embeddings: { status: "ok", detail: "sentence_transformers:all-MiniLM (384d)" }, mcp_server: { status: "ok", detail: "4 tools" }, ...overrides.checks },
});

export const makeMetrics = (): Metrics => ({
  window_hours: null, storage: { documents: 2, chunks: 40 },
  queries: { total: 10, by_status: { answered: 8, insufficient_evidence: 1, error: 1 }, by_route: { rag: 6, "rag+calculator": 3, error: 1 },
             insufficient_evidence_rate: 0.1, error_rate: 0.1, total_latency_ms: { avg: 2100, p50: 1800, p95: 4200 }, avg_retrieval_ms: 45, avg_llm_ms: 1900 },
  tools: { total_calls: 14, success_rate: 0.9286, per_tool: [{ tool: "search_documents", calls: 10, success_rate: 1, avg_latency_ms: 38 }, { tool: "calculate", calls: 4, success_rate: 0.75, avg_latency_ms: 3 }] },
  process: { uptime_seconds: 100, requests_total: 30, routes: [] },
});
