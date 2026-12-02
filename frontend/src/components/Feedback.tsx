import type { ReactNode } from "react";
import { describeError } from "../lib/errors";

export function ErrorBanner({ error, onRetry, title }: { error: unknown; onRetry?: () => void; title?: string }) {
  const view = describeError(error);
  const requestId = (error as { requestId?: string | null } | null)?.requestId;
  return (
    <div className="banner banner-error" role="alert">
      <div>
        <strong>{title ?? view.title}</strong>
        <p>{view.hint}</p>
        {requestId && <p className="muted small">Reference: {requestId}</p>}
      </div>
      {onRetry && <button type="button" className="btn btn-small" onClick={onRetry}>Retry</button>}
    </div>
  );
}

/** `announce={false}` when already inside a live region, to avoid nested announcements. */
export function Spinner({ label, announce = true }: { label: string; announce?: boolean }) {
  return (
    <span className="spinner-wrap" role={announce ? "status" : undefined}>
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function Badge({ tone, children }: { tone: "ok" | "warn" | "bad" | "neutral"; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <h3>{title}</h3>
      {children}
    </div>
  );
}
