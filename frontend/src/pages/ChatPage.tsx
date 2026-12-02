import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { useApi } from "../api/ApiContext";
import type { DocumentSummary, QueryResult, Source } from "../api/types";
import { AnswerCard } from "../components/AnswerCard";
import { ErrorBanner, Spinner } from "../components/Feedback";
import { ScopeSelector } from "../components/ScopeSelector";
import { SourceViewer } from "../components/SourceViewer";
import { useElapsedSeconds } from "../hooks/useElapsed";

const MAX_QUESTION = 2000;
/** Wall-clock time, read only from event handlers (never during render). */
const currentTime = () => Date.now();
const EXAMPLES = [
  "What are the major risks mentioned?",
  "Compare revenue between the two most recent years.",
  "What was the revenue growth, as a percentage?",
  "Which section covers the outlook?",
];

type TurnState = { kind: "pending"; startedAt: number } | { kind: "done"; result: QueryResult } | { kind: "error"; error: unknown };
interface Turn {
  id: number;
  question: string;
  scope: string[];
  state: TurnState;
}

function Pending({ startedAt, onCancel }: { startedAt: number; onCancel: () => void }) {
  const seconds = useElapsedSeconds(startedAt);
  return (
    <div className="pending" role="status" aria-live="polite">
      <Spinner announce={false} label={`The agent is working… ${seconds}s`} />
      <span className="muted small">Planning, searching the documents, verifying figures and writing the answer.</span>
      <button type="button" className="btn btn-small" onClick={onCancel}>Cancel</button>
    </div>
  );
}

export function ChatPage({ documents }: { documents: DocumentSummary[] }) {
  const api = useApi();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [scope, setScope] = useState<string[]>([]);
  const [viewing, setViewing] = useState<Source | null>(null);
  const controllers = useRef(new Map<number, AbortController>());
  const nextId = useRef(1);
  const bottom = useRef<HTMLDivElement>(null);
  const busy = turns.some((t) => t.state.kind === "pending");

  useEffect(() => {
    bottom.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [turns.length]);

  const update = (id: number, state: TurnState) => setTurns((list) => list.map((t) => (t.id === id ? { ...t, state } : t)));

  async function run(id: number, text: string, ids: string[]) {
    const controller = new AbortController();
    controllers.current.set(id, controller);
    try {
      update(id, { kind: "done", result: await api.query(text, ids, controller.signal) });
    } catch (error) {
      update(id, { kind: "error", error });
    } finally {
      controllers.current.delete(id);
    }
  }

  function ask(text: string, ids: string[]) {
    const trimmed = text.trim();
    if (!trimmed || trimmed.length > MAX_QUESTION || busy) return;
    const known = ids.filter((id) => documents.some((d) => d.id === id)); // ignore documents deleted since they were selected
    const id = nextId.current++;
    setTurns((list) => [...list, { id, question: trimmed, scope: known, state: { kind: "pending", startedAt: currentTime() } }]);
    setQuestion("");
    void run(id, trimmed, known);
  }

  function retry(turn: Turn) {
    if (busy) return;
    update(turn.id, { kind: "pending", startedAt: currentTime() });
    void run(turn.id, turn.question, turn.scope);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      ask(question, scope);
    }
  }

  return (
    <div className={`chat${viewing ? " with-viewer" : ""}`}>
      <div className="chat-main">
        {documents.length === 0 && (
          <div className="banner banner-info" role="note">
            No documents uploaded yet. <a href="#/documents">Upload a PDF</a> so the assistant has something to read.
          </div>
        )}
        <div className="turns" aria-live="polite">
          {turns.length === 0 && (
            <section className="card intro">
              <h2>Ask about your documents</h2>
              <p className="muted">Answers are built only from retrieved passages, with page citations you can open. Try:</p>
              <div className="examples">
                {EXAMPLES.map((example) => <button key={example} type="button" className="chip" onClick={() => setQuestion(example)}>{example}</button>)}
              </div>
            </section>
          )}
          {turns.map((turn) => (
            <div key={turn.id} className="turn">
              <p className="question"><span className="visually-hidden">You asked: </span>{turn.question}</p>
              {turn.state.kind === "pending" && <Pending startedAt={turn.state.startedAt} onCancel={() => controllers.current.get(turn.id)?.abort()} />}
              {turn.state.kind === "error" && <ErrorBanner error={turn.state.error} onRetry={busy ? undefined : () => retry(turn)} />}
              {turn.state.kind === "done" && <AnswerCard result={turn.state.result} onOpenSource={setViewing} />}
            </div>
          ))}
          <div ref={bottom} />
        </div>
        <form className="composer" onSubmit={(event) => { event.preventDefault(); ask(question, scope); }}>
          <ScopeSelector documents={documents} selected={scope} onChange={setScope} />
          <label htmlFor="question" className="visually-hidden">Your question</label>
          <textarea id="question" rows={2} value={question} maxLength={MAX_QUESTION} placeholder="Ask a question about your documents…"
            onChange={(event) => setQuestion(event.target.value)} onKeyDown={onKeyDown} />
          <div className="composer-bar">
            <span className="muted small">Enter to send · Shift+Enter for a new line{question.length > MAX_QUESTION - 200 ? ` · ${MAX_QUESTION - question.length} characters left` : ""}</span>
            <button type="submit" className="btn btn-primary" disabled={busy || !question.trim()}>{busy ? "Working…" : "Ask"}</button>
          </div>
        </form>
      </div>
      {viewing && <SourceViewer source={viewing} onClose={() => setViewing(null)} />}
    </div>
  );
}
