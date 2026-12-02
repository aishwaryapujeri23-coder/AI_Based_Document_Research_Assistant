import type { DocumentList } from "../api/types";
import { DocumentList as List } from "../components/DocumentList";
import { ErrorBanner, Spinner } from "../components/Feedback";
import { UploadZone } from "../components/UploadZone";
import type { Resource } from "../hooks/useResource";

export function DocumentsPage({ documents }: { documents: Resource<DocumentList> }) {
  return (
    <div className="stack">
      <UploadZone onUploaded={documents.reload} />
      <section className="card" aria-labelledby="docs-title">
        <div className="row">
          <h2 id="docs-title" className="grow">Your documents{documents.data ? ` (${documents.data.total})` : ""}</h2>
          <button type="button" className="btn btn-small" onClick={documents.reload}>Refresh</button>
        </div>
        {documents.status === "error" && <ErrorBanner error={documents.error} onRetry={documents.reload} />}
        {documents.status === "loading" && !documents.data && <Spinner label="Loading documents…" />}
        {documents.data && <List documents={documents.data.items} onChanged={documents.reload} />}
      </section>
    </div>
  );
}
