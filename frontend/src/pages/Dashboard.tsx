import { useCallback } from "react";
import { useApi } from "../api/ApiContext";
import type { CheckStatus, Health, Metrics, QueryHistoryItem } from "../api/types";
import { Badge, EmptyState, ErrorBanner, Spinner } from "../components/Feedback";
import { useResource, type Resource } from "../hooks/useResource";
import { formatDate, formatMs, formatPercent } from "../lib/format";

const CHECK_TONE: Record<CheckStatus, "ok" | "bad" | "warn" | "neutral"> = { ok: "ok", unavailable: "bad", not_configured: "warn", skipped: "neutral" };

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="tile">
      <div className="tile-value">{value}</div>
      <div className="tile-label">{label}</div>
      {hint && <div className="muted small">{hint}</div>}
    </div>
  );
}

export function BarList({ title, counts }: { title: string; counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map(([, n]) => n));
  return (
    <div>
      <h3>{title}</h3>
      {entries.length === 0 ? <p className="muted small">No data yet.</p> : (
        <ul className="bars">
          {entries.map(([label, n]) => (
            <li key={label}>
              <span className="bar-label">{label.replace(/_/g, " ")}</span>
              <span className="bar" aria-hidden="true"><span style={{ width: `${(n / max) * 100}%` }} /></span>
              <span className="bar-n">{n}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function HealthPanel({ health }: { health: Resource<Health> }) {
  if (health.status === "error") return <ErrorBanner error={health.error} onRetry={health.reload} title="Could not read system health" />;
  if (!health.data) return <Spinner label="Checking services…" />;
  const overall = health.data.status;
  return (
    <section className="card" aria-labelledby="health-title">
      <div className="row">
        <h2 id="health-title" className="grow">System health</h2>
        <Badge tone={overall === "ok" ? "ok" : overall === "degraded" ? "warn" : "bad"}>{overall}</Badge>
        <span className="muted small">v{health.data.version}</span>
      </div>
      <ul className="checks">
        {Object.entries(health.data.checks).map(([name, check]) => (
          <li key={name}>
            <Badge tone={CHECK_TONE[check.status]}>{check.status.replace("_", " ")}</Badge>
            <strong>{name.replace("_", " ")}</strong>
            {check.detail && <span className="muted small">{check.detail}</span>}
          </li>
        ))}
      </ul>
    </section>
  );
}

function MetricsPanel({ metrics }: { metrics: Resource<Metrics> }) {
  if (metrics.status === "error") return <ErrorBanner error={metrics.error} onRetry={metrics.reload} title="Could not load metrics" />;
  if (!metrics.data) return <Spinner label="Loading metrics…" />;
  const { queries: q, tools: t, storage } = metrics.data;
  return (
    <>
      <section className="tiles" aria-label="Key numbers">
        <Tile label="Documents" value={String(storage.documents)} hint={`${storage.chunks} passages indexed`} />
        <Tile label="Questions asked" value={String(q.total)} />
        <Tile label="Median latency" value={formatMs(q.total_latency_ms.p50)} hint={`p95 ${formatMs(q.total_latency_ms.p95)}`} />
        <Tile label="Tool success rate" value={formatPercent(t.success_rate)} hint={`${t.total_calls} calls`} />
        <Tile label="Not enough evidence" value={formatPercent(q.insufficient_evidence_rate)} />
        <Tile label="Error rate" value={formatPercent(q.error_rate)} />
      </section>
      <section className="card grid-2">
        <BarList title="Outcomes" counts={q.by_status} />
        <BarList title="Routes taken" counts={q.by_route} />
      </section>
      <section className="card">
        <h3>Where the time goes (average per question)</h3>
        <p className="muted">Retrieval {formatMs(q.avg_retrieval_ms)} · LLM {formatMs(q.avg_llm_ms)} · End to end {formatMs(q.total_latency_ms.avg)}</p>
        <h3>Tools</h3>
        {t.per_tool.length === 0 ? <p className="muted small">No tool calls yet.</p> : (
          <table>
            <thead><tr><th>Tool</th><th>Calls</th><th>Success</th><th>Avg latency</th></tr></thead>
            <tbody>
              {t.per_tool.map((tool) => (
                <tr key={tool.tool}><td><code>{tool.tool}</code></td><td>{tool.calls}</td><td>{formatPercent(tool.success_rate)}</td><td>{formatMs(tool.avg_latency_ms)}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  );
}

function RecentQueries({ recent }: { recent: Resource<{ items: QueryHistoryItem[] }> }) {
  if (recent.status === "error") return <ErrorBanner error={recent.error} onRetry={recent.reload} title="Could not load recent questions" />;
  const items = recent.data?.items ?? [];
  return (
    <section className="card" aria-labelledby="recent-title">
      <h2 id="recent-title">Recent questions</h2>
      {!recent.data ? <Spinner label="Loading…" /> : items.length === 0 ? <EmptyState title="No questions yet" /> : (
        <table>
          <thead><tr><th>When</th><th>Question</th><th>Outcome</th><th>Route</th><th>Latency</th></tr></thead>
          <tbody>
            {items.map((item) => (
              <tr key={item.id}>
                <td className="nowrap">{formatDate(item.created_at)}</td>
                <td className="question-cell">{item.query}</td>
                <td><Badge tone={item.status === "answered" ? "ok" : item.status === "error" ? "bad" : "warn"}>{(item.status ?? "unknown").replace("_", " ")}</Badge></td>
                <td><code>{item.route ?? "–"}</code></td>
                <td className="nowrap">{formatMs(item.total_latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

export function Dashboard() {
  const api = useApi();
  const health = useResource(useCallback((s: AbortSignal) => api.health(true, s), [api]));
  const metrics = useResource(useCallback((s: AbortSignal) => api.metrics(s), [api]));
  const recent = useResource(useCallback((s: AbortSignal) => api.recentQueries(10, s), [api]));
  const reloadAll = () => { health.reload(); metrics.reload(); recent.reload(); };
  return (
    <div className="stack">
      <div className="row">
        <h1 className="grow">Dashboard</h1>
        <button type="button" className="btn btn-small" onClick={reloadAll}>Refresh</button>
      </div>
      <HealthPanel health={health} />
      <MetricsPanel metrics={metrics} />
      <RecentQueries recent={recent} />
    </div>
  );
}
