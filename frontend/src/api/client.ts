import type { DocumentDetail, DocumentList, DocumentSummary, Health, Metrics, QueryHistoryItem, QueryResult } from "./types";

export class ApiError extends Error {
  constructor(
    public readonly status: number, // 0 = no HTTP response (network failure, timeout, cancelled)
    public readonly code: string,
    message: string,
    public readonly requestId: string | null = null,
    public readonly retryAfterSeconds: number | null = null,
    public readonly details: unknown = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export interface ApiClientOptions {
  baseUrl?: string;
  fetch?: typeof fetch;
  timeoutMs?: number;
}

const DEFAULT_BASE = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? "/api/v1";

export function createApiClient({ baseUrl = DEFAULT_BASE, fetch: fetchImpl, timeoutMs = 120_000 }: ApiClientOptions = {}) {
  const base = baseUrl.replace(/\/$/, "");
  const doFetch: typeof fetch = (...args) => (fetchImpl ?? fetch)(...args);

  async function request<T>(path: string, init: RequestInit = {}, signal?: AbortSignal): Promise<T> {
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(new DOMException("timeout", "TimeoutError")), timeoutMs);
    const onAbort = () => timeout.abort(signal?.reason);
    signal?.addEventListener("abort", onAbort, { once: true });
    let response: Response;
    try {
      response = await doFetch(`${base}${path}`, { ...init, signal: timeout.signal, headers: { Accept: "application/json", ...init.headers } });
    } catch {
      if (signal?.aborted) throw new ApiError(0, "cancelled", "The request was cancelled.");
      if (timeout.signal.aborted) throw new ApiError(0, "timeout", "The server took too long to respond.");
      throw new ApiError(0, "network_error", "Cannot reach the server. Check that the API is running.");
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    }

    if (!response.ok) throw await toApiError(response);
    if (response.status === 204) return undefined as T;
    try {
      return (await response.json()) as T;
    } catch {
      throw new ApiError(response.status, "bad_response", "The server returned an unreadable response.");
    }
  }

  return {
    baseUrl: base,
    listDocuments: (signal?: AbortSignal) => request<DocumentList>("/documents?limit=500", {}, signal),
    getDocument: (id: string, signal?: AbortSignal) => request<DocumentDetail>(`/documents/${encodeURIComponent(id)}`, {}, signal),
    deleteDocument: (id: string) => request<void>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
    uploadDocument: (file: File, signal?: AbortSignal) => {
      const form = new FormData();
      form.append("file", file, file.name);
      return request<DocumentSummary>("/documents/upload", { method: "POST", body: form }, signal); // no Content-Type: the browser adds the boundary
    },
    query: (question: string, documentIds: string[] = [], signal?: AbortSignal) =>
      request<QueryResult>(
        "/query",
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, document_ids: documentIds.length ? documentIds : null }) },
        signal,
      ),
    recentQueries: (limit = 10, signal?: AbortSignal) => request<{ items: QueryHistoryItem[] }>(`/queries?limit=${limit}`, {}, signal),
    health: (deep = true, signal?: AbortSignal) => request<Health>(`/health?deep=${deep}`, {}, signal).catch(recoverUnhealthy),
    metrics: (signal?: AbortSignal) => request<Metrics>("/metrics", {}, signal),
    /** URL of the original PDF, optionally opened at a page (PDF viewers honour #page=N). */
    fileUrl: (documentId: string, page?: number | null) =>
      `${base}/documents/${encodeURIComponent(documentId)}/file${page ? `#page=${page}` : ""}`,
  };
}

// /health answers 503 with a valid body when unhealthy; the dashboard wants to show that body, not an error.
function recoverUnhealthy(error: unknown): Health {
  if (error instanceof ApiError && error.status === 503 && error.details && typeof error.details === "object" && "checks" in error.details) {
    return error.details as Health;
  }
  throw error;
}

async function toApiError(response: Response): Promise<ApiError> {
  const retryAfter = Number.parseInt(response.headers.get("Retry-After") ?? "", 10);
  const requestId = response.headers.get("X-Request-ID");
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    /* proxies and gateways may answer with HTML or nothing */
  }
  const envelope = (body as { error?: { code?: string; message?: string; request_id?: string; details?: unknown } } | null)?.error;
  return new ApiError(
    response.status,
    envelope?.code ?? (response.status >= 500 ? "server_error" : "http_error"),
    envelope?.message ?? (response.status >= 500 ? "The server had a problem. Please try again." : `Request failed (HTTP ${response.status}).`),
    envelope?.request_id ?? requestId,
    Number.isFinite(retryAfter) ? retryAfter : null,
    envelope?.details ?? (envelope ? null : body),
  );
}

export type ApiClient = ReturnType<typeof createApiClient>;
export const api: ApiClient = createApiClient();
