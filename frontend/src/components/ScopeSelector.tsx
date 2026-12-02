import type { DocumentSummary } from "../api/types";

export function ScopeSelector({ documents, selected, onChange }: { documents: DocumentSummary[]; selected: string[]; onChange: (ids: string[]) => void }) {
  if (documents.length === 0) return null;
  const toggle = (id: string) => onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
  return (
    <details className="scope">
      <summary>{selected.length === 0 ? "Searching all documents" : `Searching ${selected.length} of ${documents.length} documents`}</summary>
      <div className="scope-body">
        <div className="actions">
          <button type="button" className="btn btn-small" onClick={() => onChange(documents.map((d) => d.id))}>Select all</button>
          <button type="button" className="btn btn-small" onClick={() => onChange([])}>Search everything</button>
        </div>
        {documents.map((doc) => (
          <label key={doc.id} className="check">
            <input type="checkbox" checked={selected.includes(doc.id)} onChange={() => toggle(doc.id)} />
            <span>{doc.title || doc.filename}</span>
          </label>
        ))}
      </div>
    </details>
  );
}
