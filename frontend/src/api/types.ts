// Mirrors the backend Pydantic schemas (backend/app/schemas, backend/app/agents/result.py).
// A live contract test (client.live.test.ts) checks these against the running API.

export interface DocumentSummary {
  id: string;
  filename: string;
  title: string | null;
  author: string | null;
  page_count: number;
  chunk_count: number;
  size_bytes: number;
  created_at: string;
}

export interface Section {
  title: string;
  first_page: number;
  last_page: number;
}

export interface DocumentDetail extends DocumentSummary {
  pdf_metadata: Record<string, unknown>;
  sections: Section[];
}

export interface DocumentList {
  items: DocumentSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface Source {
  index: number;
  document_id: string | null;
  document_name: string;
  page_number: number | null;
  section_title: string | null;
  snippet: string;
  score: number | null; // cosine similarity; null for exact-match and metadata evidence
  cited: boolean;
}

export interface ToolCall {
  tool: string;
  arguments: Record<string, unknown>;
  ok: boolean;
  summary: string;
  latency_ms: number;
  error_code: string | null;
}

export interface WorkflowStep {
  node: string;
  status: "ok" | "skipped" | "error";
  duration_ms: number;
  detail: string;
}

export interface CalculationInput {
  name: string;
  value: number;
  source: number;
  quote: string;
  label: string;
}

export interface Calculation {
  expression: string;
  inputs: CalculationInput[];
  result: number | null;
  formatted: string | null;
}

export type AnswerStatus = "answered" | "insufficient_evidence" | "error";

export interface QueryResult {
  request_id: string;
  query: string;
  answer: string;
  status: AnswerStatus;
  intent: string | null;
  route: string;
  tools_used: string[];
  tool_calls: ToolCall[];
  sources: Source[];
  calculation: Calculation | null;
  steps: WorkflowStep[];
  timings: { retrieval_ms: number; llm_ms: number; total_ms: number };
  llm_calls: number;
  retrieval_count: number;
  warnings: string[];
  error_code: string | null;
}

export type CheckStatus = "ok" | "unavailable" | "not_configured" | "skipped";

export interface Health {
  status: "ok" | "degraded" | "unhealthy";
  version: string;
  checks: Record<string, { status: CheckStatus; detail: string | null }>;
}

export interface LatencyStats {
  avg: number | null;
  p50: number | null;
  p95: number | null;
}

export interface Metrics {
  window_hours: number | null;
  storage: { documents: number; chunks: number };
  queries: {
    total: number;
    by_status: Record<string, number>;
    by_route: Record<string, number>;
    insufficient_evidence_rate: number | null;
    error_rate: number | null;
    total_latency_ms: LatencyStats;
    avg_retrieval_ms: number | null;
    avg_llm_ms: number | null;
  };
  tools: {
    total_calls: number;
    success_rate: number | null;
    per_tool: { tool: string; calls: number; success_rate: number; avg_latency_ms: number | null }[];
  };
  process: {
    uptime_seconds: number;
    requests_total: number;
    routes: { method: string; route: string; requests: number; avg_ms: number; status_classes: Record<string, number> }[];
  };
}

export interface QueryHistoryItem {
  id: string;
  request_id: string | null;
  query: string;
  status: string | null;
  intent: string | null;
  route: string | null;
  tools_used: string[];
  retrieval_count: number;
  total_latency_ms: number | null;
  created_at: string;
}
