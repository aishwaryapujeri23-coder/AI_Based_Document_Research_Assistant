import { useRef, useState, type DragEvent } from "react";
import { ApiError } from "../api/client";
import { useApi } from "../api/ApiContext";
import { describeError } from "../lib/errors";
import { validateFile } from "../lib/validation";
import { Badge, Spinner } from "./Feedback";

const MAX_MB = Number(import.meta.env?.VITE_MAX_UPLOAD_MB ?? 25);

interface UploadItem {
  id: number;
  name: string;
  state: "uploading" | "done" | "skipped" | "error";
  message: string;
}

export function UploadZone({ onUploaded, maxMb = MAX_MB }: { onUploaded: () => void; maxMb?: number }) {
  const api = useApi();
  const inputRef = useRef<HTMLInputElement>(null);
  const nextId = useRef(1);
  const [items, setItems] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);

  const patch = (id: number, update: Partial<UploadItem>) => setItems((list) => list.map((item) => (item.id === id ? { ...item, ...update } : item)));

  async function upload(files: File[]) {
    const entries = files.map((file) => ({ file, id: nextId.current++ }));
    setItems((list) => [...entries.map(({ file, id }): UploadItem => ({ id, name: file.name, state: "uploading", message: "Uploading and indexing…" })), ...list]);
    for (const { file, id } of entries) {
      const problem = validateFile(file, maxMb);
      if (problem) {
        patch(id, { state: "error", message: problem });
        continue;
      }
      try {
        const doc = await api.uploadDocument(file);
        patch(id, { state: "done", message: `${doc.page_count} pages, ${doc.chunk_count} passages indexed` });
        onUploaded();
      } catch (error) {
        if (error instanceof ApiError && error.code === "duplicate_document") patch(id, { state: "skipped", message: "Already uploaded: nothing to do." });
        else patch(id, { state: "error", message: `${describeError(error).title}: ${describeError(error).hint}` });
      }
    }
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const files = Array.from(event.dataTransfer.files);
    if (files.length) void upload(files);
  }

  return (
    <section className="card" aria-labelledby="upload-title">
      <h2 id="upload-title">Upload documents</h2>
      <div
        className={`dropzone${dragging ? " dragging" : ""}`}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <p>Drag PDF files here, or</p>
        <button type="button" className="btn btn-primary" onClick={() => inputRef.current?.click()}>Choose PDF files</button>
        <input
          ref={inputRef} type="file" accept="application/pdf,.pdf" multiple hidden aria-label="PDF files"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = ""; // allow re-selecting the same file
            if (files.length) void upload(files);
          }}
        />
        <p className="muted small">Text-based PDFs up to {maxMb} MB. Scanned images are not supported (no OCR).</p>
      </div>
      {items.length > 0 && (
        <ul className="upload-list" aria-live="polite">
          {items.map((item) => (
            <li key={item.id}>
              <span className="grow">{item.name}</span>
              {item.state === "uploading" ? <Spinner label={item.message} /> : (
                <>
                  <Badge tone={item.state === "done" ? "ok" : item.state === "skipped" ? "neutral" : "bad"}>{item.state === "done" ? "Added" : item.state === "skipped" ? "Skipped" : "Failed"}</Badge>
                  <span className="muted small">{item.message}</span>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
