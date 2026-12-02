import { useEffect } from "react";
import { useApi } from "../api/ApiContext";
import type { Source } from "../api/types";
import { pageLabel } from "../lib/format";

/** Side panel showing the cited passage and the original PDF opened at the cited page. */
export function SourceViewer({ source, onClose }: { source: Source; onClose: () => void }) {
  const api = useApi();
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const url = source.document_id ? api.fileUrl(source.document_id, source.page_number) : null;
  return (
    <aside className="viewer" aria-label="Source viewer">
      <header className="viewer-head">
        <div className="grow">
          <strong>{source.document_name}</strong>
          <div className="muted small">
            {pageLabel(source.page_number)}{source.section_title ? ` · ${source.section_title}` : ""}
          </div>
        </div>
        {url && <a className="btn btn-small" href={url} target="_blank" rel="noopener noreferrer">Open in new tab</a>}
        <button type="button" className="btn btn-small" onClick={onClose} aria-label="Close source viewer">Close</button>
      </header>
      <blockquote className="snippet">{source.snippet}</blockquote>
      {url ? (
        <iframe key={url} className="pdf-frame" src={url} title={`${source.document_name}, ${pageLabel(source.page_number)}`} />
      ) : (
        <p className="muted small">The original file is not available for this source.</p>
      )}
    </aside>
  );
}
