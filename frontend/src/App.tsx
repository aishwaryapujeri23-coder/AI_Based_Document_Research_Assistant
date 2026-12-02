import { useCallback } from "react";
import { useApi } from "./api/ApiContext";
import { ROUTES, useHashRoute } from "./hooks/useHashRoute";
import { useResource } from "./hooks/useResource";
import { ChatPage } from "./pages/ChatPage";
import { Dashboard } from "./pages/Dashboard";
import { DocumentsPage } from "./pages/DocumentsPage";

export default function App() {
  const api = useApi();
  const route = useHashRoute();
  const documents = useResource(useCallback((signal: AbortSignal) => api.listDocuments(signal), [api]));

  return (
    <>
      <a className="skip-link" href="#main">Skip to content</a>
      <header className="topbar">
        <div className="brand">📑 Research Assistant</div>
        <nav aria-label="Main">
          {ROUTES.map(({ route: r, label }) => (
            <a key={r} href={`#/${r}`} className={r === route ? "active" : undefined} aria-current={r === route ? "page" : undefined}>
              {label}{r === "documents" && documents.data ? ` (${documents.data.total})` : ""}
            </a>
          ))}
        </nav>
      </header>
      <main id="main" className="container">
        {route === "chat" && <ChatPage documents={documents.data?.items ?? []} />}
        {route === "documents" && <DocumentsPage documents={documents} />}
        {route === "dashboard" && <Dashboard />}
      </main>
    </>
  );
}
