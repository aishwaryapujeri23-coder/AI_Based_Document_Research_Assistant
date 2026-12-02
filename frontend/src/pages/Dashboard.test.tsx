import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { apiError, makeHealth, makeMetrics, renderWithApi, type Handler } from "../test/helpers";
import { BarList, Dashboard } from "./Dashboard";
import { render } from "@testing-library/react";

const recent = { items: [
  { id: "q1", request_id: "r1", query: "What are the risks?", status: "answered", intent: "document_qa", route: "rag", tools_used: ["search_documents"], retrieval_count: 4, total_latency_ms: 1400, created_at: "2026-01-02T10:00:00Z" },
  { id: "q2", request_id: "r2", query: "Unrelated question", status: "insufficient_evidence", intent: "document_qa", route: "rag", tools_used: [], retrieval_count: 0, total_latency_ms: 300, created_at: "2026-01-02T11:00:00Z" },
] };
const ok = (overrides: Partial<Record<string, unknown>> = {}): Handler => ({ path }) => {
  const bodies: Record<string, unknown> = { "/health?deep=true": makeHealth(), "/metrics": makeMetrics(), "/queries?limit=10": recent, ...overrides };
  return path in bodies ? { body: bodies[path] } : undefined;
};

describe("Dashboard", () => {
  it("shows health, key numbers, breakdowns, tool success and recent questions", async () => {
    renderWithApi(<Dashboard />, ok());
    const health = await screen.findByRole("region", { name: "System health" });
    expect(within(health).getByText("pgvector").closest("li")).toHaveTextContent("ok");
    expect(within(health).getByText("v0.6.0")).toBeInTheDocument();
    expect(within(health).getByText("mcp server").closest("li")).toHaveTextContent("4 tools");

    const tiles = await screen.findByRole("region", { name: "Key numbers" });
    expect(within(tiles).getByText("Questions asked").previousElementSibling).toHaveTextContent("10");
    expect(within(tiles).getByText("Median latency").previousElementSibling).toHaveTextContent("1.80 s");
    expect(within(tiles).getByText("Tool success rate").previousElementSibling).toHaveTextContent("92.9%");
    expect(within(tiles).getByText("Documents").nextElementSibling).toHaveTextContent("40 passages indexed");

    const outcomes = screen.getByRole("heading", { name: "Outcomes" }).parentElement!;
    expect(within(outcomes).getByText("insufficient evidence")).toBeInTheDocument();
    expect(within(screen.getByRole("heading", { name: "Routes taken" }).parentElement!).getByText("rag+calculator")).toBeInTheDocument();
    const toolRow = screen.getByText("calculate").closest("tr")!;
    expect(toolRow).toHaveTextContent("75.0%");

    const history = await screen.findByRole("region", { name: "Recent questions" });
    expect(within(history).getByText("What are the risks?")).toBeInTheDocument();
    expect(within(history).getByText("insufficient evidence")).toBeInTheDocument();
  });

  it("flags a degraded system and an unconfigured LLM instead of hiding it", async () => {
    const degraded = makeHealth({ status: "degraded", checks: { llm: { status: "not_configured", detail: "GROQ_API_KEY is not set." }, mcp_server: { status: "unavailable", detail: "could not connect" } } });
    renderWithApi(<Dashboard />, ok({ "/health?deep=true": degraded }));
    const health = await screen.findByRole("region", { name: "System health" });
    expect(within(health).getByText("degraded")).toBeInTheDocument();
    expect(within(health).getByText("not configured")).toBeInTheDocument();
    expect(within(health).getByText("unavailable")).toBeInTheDocument();
    expect(within(health).getByText("GROQ_API_KEY is not set.")).toBeInTheDocument();
  });

  it("still renders the health report when the API answers 503 unhealthy", async () => {
    const unhealthy = makeHealth({ status: "unhealthy", checks: { database: { status: "unavailable", detail: "connection failed" } } });
    renderWithApi(<Dashboard />, ({ path }) => (path.startsWith("/health") ? { status: 503, body: unhealthy } : ok()({ method: "GET", path, body: undefined, init: {} })));
    const health = await screen.findByRole("region", { name: "System health" });
    expect(within(health).getByText("unhealthy")).toBeInTheDocument();
    expect(within(health).getByText("connection failed")).toBeInTheDocument();
  });

  it("isolates failures: metrics down does not blank the rest, and retry recovers", async () => {
    let metricsCalls = 0;
    renderWithApi(<Dashboard />, (request) => {
      if (request.path === "/metrics" && ++metricsCalls === 1) return apiError(500, "internal_error", "An unexpected error occurred.");
      return ok()(request);
    });
    expect(await screen.findByRole("region", { name: "System health" })).toBeInTheDocument();
    expect(await screen.findByRole("region", { name: "Recent questions" })).toBeInTheDocument();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not load metrics");
    await userEvent.click(within(alert).getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("region", { name: "Key numbers" })).toBeInTheDocument();
  });

  it("handles a brand-new system with no data and null rates", async () => {
    const empty = { ...makeMetrics(), storage: { documents: 0, chunks: 0 }, tools: { total_calls: 0, success_rate: null, per_tool: [] },
      queries: { total: 0, by_status: {}, by_route: {}, insufficient_evidence_rate: null, error_rate: null, total_latency_ms: { avg: null, p50: null, p95: null }, avg_retrieval_ms: null, avg_llm_ms: null } };
    renderWithApi(<Dashboard />, ok({ "/metrics": empty, "/queries?limit=10": { items: [] } }));
    expect(await screen.findByText("No tool calls yet.")).toBeInTheDocument();
    expect(await screen.findByText("No questions yet")).toBeInTheDocument();
    expect(screen.getAllByText("No data yet.")).toHaveLength(2);
    expect(screen.getByText("Error rate").previousElementSibling).toHaveTextContent("–");
  });
});

describe("BarList", () => {
  it("sorts by count and scales bars to the maximum", () => {
    const { container } = render(<BarList title="Outcomes" counts={{ error: 1, answered: 4 }} />);
    const rows = container.querySelectorAll("li");
    expect(rows[0]).toHaveTextContent("answered");
    expect((rows[0]!.querySelector(".bar > span") as HTMLElement).style.width).toBe("100%");
    expect((rows[1]!.querySelector(".bar > span") as HTMLElement).style.width).toBe("25%");
  });
});
