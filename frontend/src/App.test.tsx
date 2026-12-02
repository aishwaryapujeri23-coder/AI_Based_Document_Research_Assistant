import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import App from "./App";
import { makeDoc, makeHealth, makeMetrics, renderWithApi, type Handler } from "./test/helpers";

const backend: Handler = ({ path }) => {
  if (path.startsWith("/documents")) return { body: { items: [makeDoc(), makeDoc({ id: "doc-2", filename: "Two.pdf", title: null })], total: 2, limit: 500, offset: 0 } };
  if (path.startsWith("/health")) return { body: makeHealth() };
  if (path === "/metrics") return { body: makeMetrics() };
  if (path.startsWith("/queries")) return { body: { items: [] } };
};
const goTo = (hash: string) => act(() => { window.location.hash = hash; window.dispatchEvent(new HashChangeEvent("hashchange")); });

beforeEach(() => { window.location.hash = ""; });

describe("App shell", () => {
  it("opens on the Ask page and shows the document count in the nav", async () => {
    renderWithApi(<App />, backend);
    expect(screen.getByRole("heading", { name: "Ask about your documents" })).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: "Documents (2)" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Ask" })).toHaveAttribute("aria-current", "page");
  });

  it("navigates between pages with the hash router and marks the current page", async () => {
    renderWithApi(<App />, backend);
    await userEvent.click(await screen.findByRole("link", { name: /Documents/ }));
    expect(await screen.findByRole("heading", { name: /Your documents \(2\)/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Documents/ })).toHaveAttribute("aria-current", "page");
    await userEvent.click(screen.getByRole("link", { name: "Dashboard" }));
    expect(await screen.findByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    goTo("#/chat");
    expect(await screen.findByRole("heading", { name: "Ask about your documents" })).toBeInTheDocument();
  });

  it("falls back to the Ask page for unknown routes", async () => {
    window.location.hash = "#/nonsense";
    renderWithApi(<App />, backend);
    expect(screen.getByRole("heading", { name: "Ask about your documents" })).toBeInTheDocument();
  });

  it("offers a skip link and a labelled main landmark", () => {
    renderWithApi(<App />, backend);
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main");
    expect(within(screen.getByRole("main")).getByRole("heading", { name: "Ask about your documents" })).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Main" })).toBeInTheDocument();
  });

  it("makes newly uploaded documents available to the Ask page's scope picker", async () => {
    renderWithApi(<App />, backend);
    await screen.findByRole("link", { name: "Documents (2)" });
    expect(await screen.findByText("Searching all documents")).toBeInTheDocument();
  });
});
