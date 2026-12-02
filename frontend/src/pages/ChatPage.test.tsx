import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { apiError, makeDoc, makeResult, renderWithApi, type Handler } from "../test/helpers";
import { ChatPage } from "./ChatPage";

const DOCS = [makeDoc(), makeDoc({ id: "doc-2", filename: "Other.pdf", title: null })];
const answering = (result = makeResult()): Handler => ({ path }) => (path === "/query" ? { body: result } : undefined);

async function ask(question: string) {
  await userEvent.type(screen.getByLabelText("Your question"), question);
  await userEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("empty state", () => {
  it("offers example questions that fill the box", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, () => undefined);
    await userEvent.click(screen.getByRole("button", { name: /major risks/ }));
    expect(screen.getByLabelText("Your question")).toHaveValue("What are the major risks mentioned?");
  });
  it("points to the upload page when there are no documents", () => {
    renderWithApi(<ChatPage documents={[]} />, () => undefined);
    expect(screen.getByRole("link", { name: "Upload a PDF" })).toHaveAttribute("href", "#/documents");
  });
  it("disables Ask for blank input", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, () => undefined);
    const button = screen.getByRole("button", { name: "Ask" });
    expect(button).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Your question"), "   ");
    expect(button).toBeDisabled();
  });
});

describe("asking a question", () => {
  it("shows progress while waiting, then the answer, sources and workflow", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const { calls } = renderWithApi(<ChatPage documents={DOCS} />, async ({ path }) => { if (path === "/query") { await gate; return { body: makeResult() }; } });
    await ask("What is the main risk?");

    expect(screen.getByText("What is the main risk?")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(/The agent is working/);
    expect(screen.getByRole("button", { name: "Working…" })).toBeDisabled();
    expect(screen.getByLabelText("Your question")).toHaveValue("");

    release();
    const answer = await screen.findByRole("article", { name: "Answer" });
    expect(within(answer).getByText("Answered")).toBeInTheDocument();
    expect(within(answer).getByText(/Supply chain disruption is the main risk/)).toBeInTheDocument();
    expect(within(answer).getByText("ACME Annual Report 2025.pdf")).toBeInTheDocument();
    expect(within(answer).getByText("p. 3")).toBeInTheDocument();
    expect(within(answer).getByText("Risk Factors")).toBeInTheDocument();
    expect(within(answer).getByText("similarity 0.62")).toBeInTheDocument();
    expect(within(answer).getByText("cited [1]")).toBeInTheDocument();
    expect(calls[0]).toEqual({ method: "POST", path: "/query", body: { question: "What is the main risk?", document_ids: null } });
  });

  it("exposes the agent workflow: steps, tools, timings and request id", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering());
    await ask("q");
    const summary = await screen.findByText(/How this was answered/);
    expect(summary).toHaveTextContent("1 tool call · 1.40 s");
    await userEvent.click(summary);
    expect(screen.getByText("analyze query")).toBeInTheDocument();
    expect(screen.getByText("generate answer")).toBeInTheDocument();
    expect(screen.getByText("search_documents")).toBeInTheDocument();
    expect(screen.getByText(/Route/)).toHaveTextContent("req-123");
  });

  it("sends the selected documents as the search scope", async () => {
    const { calls } = renderWithApi(<ChatPage documents={DOCS} />, answering());
    expect(screen.getByText("Searching all documents")).toBeInTheDocument();
    await userEvent.click(screen.getByText("Searching all documents"));
    await userEvent.click(screen.getByLabelText("Other.pdf"));
    expect(screen.getByText("Searching 1 of 2 documents")).toBeInTheDocument();
    await ask("q");
    await screen.findByRole("article");
    expect(calls[0]?.body).toEqual({ question: "q", document_ids: ["doc-2"] });
  });

  it("submits with Enter but not Shift+Enter", async () => {
    const { calls } = renderWithApi(<ChatPage documents={DOCS} />, answering());
    const box = screen.getByLabelText("Your question");
    await userEvent.type(box, "line one{Shift>}{Enter}{/Shift}line two");
    expect(calls).toHaveLength(0);
    expect(box).toHaveValue("line one\nline two");
    await userEvent.type(box, "{Enter}");
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]?.body).toMatchObject({ question: "line one\nline two" });
  });

  it("keeps the conversation: later questions appear below earlier answers", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering());
    await ask("first");
    await screen.findByRole("article");
    await ask("second");
    await waitFor(() => expect(screen.getAllByRole("article")).toHaveLength(2));
    const text = document.body.textContent ?? "";
    expect(text.indexOf("first")).toBeLessThan(text.indexOf("second"));
  });
});

describe("citations and the source viewer", () => {
  it("turns [n] markers into buttons that open the PDF at the cited page", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering());
    await ask("q");
    await userEvent.click(await screen.findByRole("button", { name: /Source 1: ACME Annual Report 2025.pdf, p. 3/ }));
    const viewer = screen.getByRole("complementary", { name: "Source viewer" });
    expect(within(viewer).getByText(/most significant risk/)).toBeInTheDocument();
    expect(within(viewer).getByTitle(/ACME Annual Report 2025.pdf, p. 3/)).toHaveAttribute("src", "/api/v1/documents/doc-1/file#page=3");
    expect(within(viewer).getByRole("link", { name: "Open in new tab" })).toHaveAttribute("rel", expect.stringContaining("noopener"));
  });

  it("closes the viewer with the button and with Escape", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering());
    await ask("q");
    await userEvent.click(await screen.findByRole("button", { name: "View in document" }));
    await userEvent.click(screen.getByRole("button", { name: "Close source viewer" }));
    expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "View in document" }));
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
  });

  it("leaves a citation to an unknown source as plain text", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ answer: "Claim [1] and another [4]." })));
    await ask("q");
    await screen.findByRole("article");
    expect(screen.getAllByRole("button", { name: /^Source/ })).toHaveLength(1);
    expect(screen.getByText("[4]")).toBeInTheDocument();
  });

  it("renders answer text as text, never as HTML", async () => {
    const hostile = '<img src=x onerror="window.__pwned=1"> <script>window.__pwned=1</script> **bold**';
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ answer: hostile, sources: [] })));
    await ask("q");
    await screen.findByRole("article");
    expect(document.querySelector("article img, article script")).toBeNull();
    expect(screen.getByText(/<img src=x/)).toBeInTheDocument();
    expect((window as unknown as { __pwned?: number }).__pwned).toBeUndefined();
  });
});

describe("answer variants", () => {
  it("shows the calculation with the quotes that were verified", async () => {
    const calculation = { expression: "(4210 - 3650) / 3650 * 100", formatted: "15.3425", result: 15.3425,
      inputs: [{ name: "r25", value: 4210, source: 1, quote: "Revenue 4,210 3,650", label: "Revenue 2025" }, { name: "r24", value: 3650, source: 1, quote: "Revenue 4,210 3,650", label: "Revenue 2024" }] };
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ calculation, route: "rag+calculator", answer: "Revenue grew 15.34% [1]." })));
    await ask("growth?");
    const calc = await screen.findByRole("region", { name: "Calculation" });
    expect(calc).toHaveTextContent("(4210 - 3650) / 3650 * 100 = 15.3425");
    expect(within(calc).getByText("Revenue 2025")).toBeInTheDocument();
    expect(within(calc).getAllByText(/“Revenue 4,210 3,650”/)).toHaveLength(2);
    expect(within(calc).getByText(/checked to appear verbatim/)).toBeInTheDocument();
  });

  it("distinguishes 'not enough evidence' from an answer and labels the closest passages", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ status: "insufficient_evidence", answer: "I couldn't find sufficient evidence in the uploaded documents.",
      sources: [{ ...makeResult().sources[0]!, cited: false, score: 0.12 }] })));
    await ask("something unrelated");
    const answer = await screen.findByRole("article");
    expect(within(answer).getByText("Not enough evidence")).toBeInTheDocument();
    expect(answer).toHaveClass("answer-insufficient_evidence");
    expect(within(answer).getByText("Closest passages (not strong enough to answer)")).toBeInTheDocument();
    expect(within(answer).queryByText(/consulted|cited/)).not.toBeInTheDocument();
  });

  it("surfaces warnings such as numbers not found in the sources", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ warnings: ["Numbers in the answer not found in the sources: 9,999."] })));
    await ask("q");
    expect(await screen.findByRole("note", { name: "Warnings" })).toHaveTextContent("9,999");
  });

  it("marks uncited sources as consulted", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ answer: "No markers here.", sources: [{ ...makeResult().sources[0]!, cited: false }] })));
    await ask("q");
    expect(await screen.findByText("consulted")).toBeInTheDocument();
  });

  it("labels exact-match evidence instead of showing a fake score", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, answering(makeResult({ sources: [{ ...makeResult().sources[0]!, score: null }] })));
    await ask("q");
    expect(await screen.findByText("exact match")).toBeInTheDocument();
  });
});

describe("failures", () => {
  it("explains rate limiting with the wait time, and retry succeeds afterwards", async () => {
    let attempts = 0;
    const { calls } = renderWithApi(<ChatPage documents={DOCS} />, ({ path }) => {
      if (path !== "/query") return undefined;
      return ++attempts === 1 ? apiError(429, "rate_limited", "Too many requests.", { "Retry-After": "12" }) : { body: makeResult() };
    });
    await ask("q");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Too many requests");
    expect(alert).toHaveTextContent("Please wait 12 seconds");
    expect(alert).toHaveTextContent("Reference: req-test");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("article")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(calls).toHaveLength(2);
    expect(screen.getAllByText("q")).toHaveLength(1); // retry reuses the same turn
  });

  it("tells the operator what to configure when the LLM is not set up", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, () => apiError(503, "not_configured", "GROQ_API_KEY is not set. Add your Groq API key to .env."));
    await ask("q");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The language model is not configured");
    expect(alert).toHaveTextContent("GROQ_API_KEY");
  });

  it.each([
    [apiError(503, "tools_unavailable", "x"), "The document tools are unavailable"],
    [apiError(502, "rate_limit", "The LLM provider rate limit was hit."), "The language model provider had a problem"],
    [apiError(422, "invalid_query", "The question must not be empty."), "Request failed"],
  ])("maps server failure %# to a clear message", async (reply, title) => {
    renderWithApi(<ChatPage documents={DOCS} />, () => reply);
    await ask("q");
    expect(await screen.findByRole("alert")).toHaveTextContent(title);
  });

  it("reports an unreachable server", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, () => { throw new TypeError("Failed to fetch"); });
    await ask("q");
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the server");
  });

  it("lets the user cancel a running question", async () => {
    renderWithApi(<ChatPage documents={DOCS} />, ({ path }) => (path === "/query" ? new Promise(() => undefined) : undefined)); // never answers
    await ask("slow question");
    await userEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Cancelled");
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled(); // empty box, but no longer "Working…"
  });
});
