import { useState } from "react";
import { useApi } from "../api/ApiContext";
import type { ApiError } from "../api/client";
import type { DocumentDetail, DocumentSummary } from "../api/types";
import { describeError } from "../lib/errors";
import { formatBytes, formatDate } from "../lib/format";
import { EmptyState, Spinner } from "./Feedback";

function DocumentRow({ doc, onDeleted }: { doc: DocumentSummary; onDeleted: () => void }) {
  const api = useApi();
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);

  async function toggleSections() {
    setOpen(!open);
    if (!open && !detail) {
      setLoading(true);
      try {
        setDetail(await api.getDocument(doc.id));
        setError(null);
      } catch (e) {
        setError(e as ApiError);
      } finally {
        setLoading(false);
      }
    }
  }

  async function remove() {
    setBusy(true);
    try {
      await api.deleteDocument(doc.id);
      onDeleted();
    } catch (e) {
      setError(e as ApiError);
      setBusy(false);
      setConfirming(false);
    }
  }

  return (
    <li className="doc">
      <div className="doc-main">
        <div className="grow">
          <strong>{doc.title || doc.filename}</strong>
          {doc.title && <span className="muted small"> · {doc.filename}</span>}
          <div className="muted small">
            {doc.page_count} pages · {doc.chunk_count} passages · {formatBytes(doc.size_bytes)} · added {formatDate(doc.created_at)}
          </div>
        </div>
        <div className="actions">
          <button type="button" className="btn btn-small" aria-expanded={open} onClick={() => void toggleSections()}>Sections</button>
          <a className="btn btn-small" href={api.fileUrl(doc.id)} target="_blank" rel="noopener noreferrer">View PDF</a>
          {confirming ? (
            <>
              <button type="button" className="btn btn-small btn-danger" disabled={busy} onClick={() => void remove()}>{busy ? "Deleting…" : "Confirm delete"}</button>
              <button type="button" className="btn btn-small" disabled={busy} onClick={() => setConfirming(false)}>Cancel</button>
            </>
          ) : (
            <button type="button" className="btn btn-small" aria-label={`Delete ${doc.filename}`} onClick={() => setConfirming(true)}>Delete</button>
          )}
        </div>
      </div>
      {error && <p className="error-text" role="alert">{describeError(error).title}: {describeError(error).hint}</p>}
      {open && (
        <div className="doc-sections">
          {loading && <Spinner label="Loading sections…" />}
          {detail && (detail.sections.length === 0 ? <p className="muted small">No section headings were detected.</p> : (
            <ul>
              {detail.sections.map((s) => (
                <li key={`${s.title}-${s.first_page}`}>
                  <a href={api.fileUrl(doc.id, s.first_page)} target="_blank" rel="noopener noreferrer">{s.title}</a>
                  <span className="muted small"> · {s.first_page === s.last_page ? `page ${s.first_page}` : `pages ${s.first_page}–${s.last_page}`}</span>
                </li>
              ))}
            </ul>
          ))}
        </div>
      )}
    </li>
  );
}

export function DocumentList({ documents, onChanged }: { documents: DocumentSummary[]; onChanged: () => void }) {
  if (documents.length === 0) {
    return <EmptyState title="No documents yet">Upload a PDF above to start asking questions.</EmptyState>;
  }
  return (
    <ul className="doc-list">
      {documents.map((doc) => <DocumentRow key={doc.id} doc={doc} onDeleted={onChanged} />)}
    </ul>
  );
}
