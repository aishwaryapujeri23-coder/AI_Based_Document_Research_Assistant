import { describe, expect, it, vi } from "vitest";
import { ApiError, createApiClient } from "./client";

const json = (body: unknown, init: ResponseInit = {}) =>
  new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" }, ...init });

function setup(handler: (url: string, init: RequestInit) => Response | Promise<Response>, options = {}) {
  const fetchMock = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => handler(String(url), init ?? {}));
  return { fetchMock, api: createApiClient({ baseUrl: "/api/v1/", fetch: fetchMock as unknown as typeof fetch, ...options }) };
}

describe("requests", () => {
  it("sends the question and scope as JSON, with null scope when nothing is selected", async () => {
    const { api, fetchMock } = setup(() => json({ answer: "x" }));
    await api.query("What is revenue?", []);
    await api.query("What is revenue?", ["d1", "d2"]);
    const bodies = fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
    expect(bodies).toEqual([{ question: "What is revenue?", document_ids: null }, { question: "What is revenue?", document_ids: ["d1", "d2"] }]);
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/v1/query");
  });

  it("uploads as multipart FormData without forcing a Content-Type (the browser adds the boundary)", async () => {
    const { api, fetchMock } = setup(() => json({ id: "d1" }, { status: 201 }));
    await api.uploadDocument(new File(["%PDF-1.4"], "report.pdf", { type: "application/pdf" }));
    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    const form = init.body as FormData;
    expect((form.get("file") as File).name).toBe("report.pdf");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).has("Content-Type")).toBe(false);
  });

  it("returns undefined for 204 deletes and encodes ids in paths", async () => {
    const { api, fetchMock } = setup(() => new Response(null, { status: 204 }));
    await expect(api.deleteDocument("a/b")).resolves.toBeUndefined();
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/v1/documents/a%2Fb");
  });

  it("builds PDF links that open at a page", () => {
    const { api } = setup(() => json({}));
    expect(api.fileUrl("d1", 42)).toBe("/api/v1/documents/d1/file#page=42");
    expect(api.fileUrl("d1", null)).toBe("/api/v1/documents/d1/file");
  });
});

describe("errors", () => {
  it("maps the backend error envelope", async () => {
    const { api } = setup(() => json({ error: { code: "duplicate_document", message: "Already uploaded.", request_id: "r-1", details: { existing_document_id: "d9" } } }, { status: 409 }));
    const error = await api.listDocuments().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 409, code: "duplicate_document", message: "Already uploaded.", requestId: "r-1", details: { existing_document_id: "d9" } });
  });

  it("reads Retry-After on 429", async () => {
    const { api } = setup(() => json({ error: { code: "rate_limited", message: "Slow down." } }, { status: 429, headers: { "Retry-After": "17", "X-Request-ID": "hdr-id" } }));
    const error = (await api.query("q").catch((e) => e)) as ApiError;
    expect(error.retryAfterSeconds).toBe(17);
    expect(error.requestId).toBe("hdr-id");
  });

  it("survives non-JSON gateway errors without leaking HTML", async () => {
    const { api } = setup(() => new Response("<html>502 Bad Gateway nginx</html>", { status: 502 }));
    const error = (await api.metrics().catch((e) => e)) as ApiError;
    expect(error.status).toBe(502);
    expect(error.code).toBe("server_error");
    expect(error.message).not.toContain("nginx");
  });

  it("reports network failures as status 0", async () => {
    const { api } = setup(() => {
      throw new TypeError("Failed to fetch");
    });
    expect(await api.listDocuments().catch((e) => e)).toMatchObject({ status: 0, code: "network_error" });
  });

  it("reports caller cancellation distinctly from timeouts", async () => {
    const { api } = setup((_url, init) => new Promise((_resolve, reject) => init.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))));
    const controller = new AbortController();
    const pending = api.query("q", [], controller.signal).catch((e) => e);
    controller.abort();
    expect(await pending).toMatchObject({ status: 0, code: "cancelled" });
  });

  it("times out slow requests", async () => {
    vi.useFakeTimers();
    try {
      const { api } = setup((_url, init) => new Promise((_resolve, reject) => init.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))), { timeoutMs: 5000 });
      const pending = api.query("q").catch((e) => e);
      await vi.advanceTimersByTimeAsync(5001);
      expect(await pending).toMatchObject({ status: 0, code: "timeout" });
    } finally {
      vi.useRealTimers();
    }
  });

  it("returns the health body when the API reports 503 unhealthy", async () => {
    const body = { status: "unhealthy", version: "1", checks: { database: { status: "unavailable", detail: "connection failed" } } };
    const { api } = setup(() => json(body, { status: 503 }));
    expect(await api.health()).toEqual(body);
  });

  it("still throws for 503s that are not health reports", async () => {
    const { api } = setup(() => json({ error: { code: "not_configured", message: "no key" } }, { status: 503 }));
    await expect(api.health()).rejects.toMatchObject({ code: "not_configured" });
  });
});
