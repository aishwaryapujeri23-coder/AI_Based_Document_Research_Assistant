import type { Calculation, QueryResult, Source } from "../api/types";
import { splitCitations } from "../lib/citations";
import { formatMs, pageLabel } from "../lib/format";
import { Badge } from "./Feedback";

const STATUS: Record<QueryResult["status"], { tone: "ok" | "warn" | "bad"; label: string }> = {
  answered: { tone: "ok", label: "Answered" },
  insufficient_evidence: { tone: "warn", label: "Not enough evidence" },
  error: { tone: "bad", label: "Error" },
};

function AnswerText({ result, onOpen }: { result: QueryResult; onOpen: (source: Source) => void }) {
  const byIndex = new Map(result.sources.map((s) => [s.index, s]));
  return (
    <p className="answer-text">
      {splitCitations(result.answer).map((part, i) => {
        if (part.kind === "text") return <span key={i}>{part.text}</span>;
        const source = byIndex.get(part.index);
        if (!source) return <span key={i}>[{part.index}]</span>;
        return (
          <button key={i} type="button" className="cite" onClick={() => onOpen(source)}
            aria-label={`Source ${part.index}: ${source.document_name}, ${pageLabel(source.page_number)}`}
            title={`${source.document_name} · ${pageLabel(source.page_number)}`}>
            {part.index}
          </button>
        );
      })}
    </p>
  );
}

function CalculationCard({ calculation }: { calculation: Calculation }) {
  return (
    <section className="calc" aria-label="Calculation">
      <h4>Calculation</h4>
      <code>{calculation.expression} = <strong>{calculation.formatted}</strong></code>
      <table>
        <thead><tr><th>Value</th><th>Number</th><th>Quoted from the source</th></tr></thead>
        <tbody>
          {calculation.inputs.map((input) => (
            <tr key={input.name}>
              <td>{input.label || input.name}</td>
              <td>{input.value}</td>
              <td className="muted">“{input.quote}”{input.source === 0 ? " (from your question)" : ` [${input.source}]`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Every number above was checked to appear verbatim in its quoted source before the calculator ran.</p>
    </section>
  );
}

function SourceList({ result, onOpen }: { result: QueryResult; onOpen: (source: Source) => void }) {
  if (result.sources.length === 0) return null;
  const closest = result.status === "insufficient_evidence";
  return (
    <section aria-label="Sources">
      <h4>{closest ? "Closest passages (not strong enough to answer)" : "Sources"}</h4>
      <ol className="sources">
        {result.sources.map((source) => (
          <li key={`${source.index}-${source.page_number}-${source.document_name}`}>
            <div className="source-head">
              <strong>{source.document_name}</strong>
              <span>{pageLabel(source.page_number)}</span>
              {source.section_title && <span className="muted"><span aria-hidden="true">· </span>{source.section_title}</span>}
              {!closest && <Badge tone={source.cited ? "ok" : "neutral"}>{source.cited ? `cited [${source.index}]` : "consulted"}</Badge>}
              <Badge tone="neutral">{source.score === null ? "exact match" : `similarity ${source.score.toFixed(2)}`}</Badge>
              <button type="button" className="btn btn-small" onClick={() => onOpen(source)}>View in document</button>
            </div>
            <p className="snippet-text">{source.snippet}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

const humanize = (node: string) => node.replace(/_/g, " ");
const brief = (args: Record<string, unknown>) => {
  const text = JSON.stringify(args);
  return text.length > 140 ? `${text.slice(0, 139)}…` : text;
};

function WorkflowTrace({ result }: { result: QueryResult }) {
  const longest = Math.max(1, ...result.steps.map((s) => s.duration_ms));
  return (
    <details className="trace">
      <summary>How this was answered · {result.tool_calls.length} tool call{result.tool_calls.length === 1 ? "" : "s"} · {formatMs(result.timings.total_ms)}</summary>
      <h4>Agent workflow</h4>
      <ol className="steps">
        {result.steps.map((step, i) => (
          <li key={`${step.node}-${i}`} className={`step step-${step.status}`}>
            <span className="step-icon" aria-label={step.status}>{step.status === "ok" ? "✓" : step.status === "error" ? "✗" : "–"}</span>
            <span className="step-name">{humanize(step.node)}</span>
            <span className="bar" aria-hidden="true"><span style={{ width: `${Math.max(2, (step.duration_ms / longest) * 100)}%` }} /></span>
            <span className="muted small">{formatMs(step.duration_ms)}</span>
            {step.detail && <span className="muted small step-detail">{step.detail}</span>}
          </li>
        ))}
      </ol>
      {result.tool_calls.length > 0 && (
        <>
          <h4>Tools</h4>
          <ul className="tools">
            {result.tool_calls.map((call, i) => (
              <li key={`${call.tool}-${i}`}>
                <Badge tone={call.ok ? "ok" : "bad"}>{call.ok ? "ok" : call.error_code ?? "failed"}</Badge>
                <code>{call.tool}</code>
                <span className="muted small">{brief(call.arguments)} · {formatMs(call.latency_ms)}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      <p className="muted small">
        Route <code>{result.route}</code> · intent <code>{result.intent ?? "–"}</code> · retrieval {formatMs(result.timings.retrieval_ms)} · LLM {formatMs(result.timings.llm_ms)} ({result.llm_calls} calls) · {result.retrieval_count} passages retrieved · request <code>{result.request_id}</code>
      </p>
    </details>
  );
}

export function AnswerCard({ result, onOpenSource }: { result: QueryResult; onOpenSource: (source: Source) => void }) {
  const status = STATUS[result.status];
  return (
    <article className={`answer answer-${result.status}`} aria-label="Answer">
      <div className="answer-head">
        <Badge tone={status.tone}>{status.label}</Badge>
        <Badge tone="neutral">{result.route}</Badge>
      </div>
      <AnswerText result={result} onOpen={onOpenSource} />
      {result.warnings.length > 0 && (
        <ul className="warnings" role="note" aria-label="Warnings">
          {result.warnings.map((w) => <li key={w}>⚠ {w}</li>)}
        </ul>
      )}
      {result.calculation && <CalculationCard calculation={result.calculation} />}
      <SourceList result={result} onOpen={onOpenSource} />
      <WorkflowTrace result={result} />
    </article>
  );
}
