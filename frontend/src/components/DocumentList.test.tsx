import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { apiError, makeDoc, renderWithApi } from "../test/helpers";
import { DocumentList } from "./DocumentList";

const detail = { ...makeDoc(), pdf_metadata: {}, sections: [{ title: "Risk Factors", first_page: 3, last_page: 3 }, { title: "Financial Results", first_page: 2, last_page: 4 }] };

describe("DocumentList", () => {
  it("shows an empty state", () => {
    renderWithApi(<DocumentList documents={[]} onChanged={vi.fn()} />, () => undefined);
    expect(screen.getByText("No documents yet")).toBeInTheDocument();
  });

  it("describes each document and links to the original PDF safely", () => {
    renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={vi.fn()} />, () => undefined);
    expect(screen.getByText("ACME Annual Report 2025")).toBeInTheDocument();
    expect(screen.getByText(/4 pages · 5 passages · 20.0 KB/)).toBeInTheDocument();
    const link = screen.getByRole("link", { name: "View PDF" });
    expect(link).toHaveAttribute("href", "/api/v1/documents/doc-1/file");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", expect.stringContaining("noopener"));
  });

  it("lazily loads the section map with page-specific links", async () => {
    const { calls } = renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={vi.fn()} />, ({ path }) => (path === "/documents/doc-1" ? { body: detail } : undefined));
    expect(calls).toHaveLength(0);
    await userEvent.click(screen.getByRole("button", { name: "Sections" }));
    const risk = await screen.findByRole("link", { name: "Risk Factors" });
    expect(risk).toHaveAttribute("href", "/api/v1/documents/doc-1/file#page=3");
    expect(screen.getByText(/pages 2–4/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Sections" })); // collapse then re-open: no second request
    await userEvent.click(screen.getByRole("button", { name: "Sections" }));
    expect(calls).toHaveLength(1);
  });

  it("reports a failed section load", async () => {
    renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={vi.fn()} />, () => apiError(404, "document_not_found", "Document doc-1 not found."));
    await userEvent.click(screen.getByRole("button", { name: "Sections" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Document doc-1 not found.");
  });

  it("requires confirmation before deleting, and cancel backs out", async () => {
    const { calls } = renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={vi.fn()} />, () => ({ status: 204 }));
    await userEvent.click(screen.getByRole("button", { name: /Delete ACME/ }));
    expect(calls).toHaveLength(0);
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: /Delete ACME/ })).toBeInTheDocument();
    expect(calls).toHaveLength(0);
  });

  it("deletes after confirmation and tells the parent to refresh", async () => {
    const onChanged = vi.fn();
    const { calls } = renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={onChanged} />, () => ({ status: 204 }));
    await userEvent.click(screen.getByRole("button", { name: /Delete ACME/ }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(calls).toEqual([{ method: "DELETE", path: "/documents/doc-1", body: undefined }]);
  });

  it("keeps the document and shows an error if deletion fails", async () => {
    const onChanged = vi.fn();
    renderWithApi(<DocumentList documents={[makeDoc()]} onChanged={onChanged} />, () => apiError(500, "internal_error", "An unexpected error occurred."));
    await userEvent.click(screen.getByRole("button", { name: /Delete ACME/ }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText(/Request failed/)).toBeInTheDocument();
    expect(onChanged).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Delete ACME/ })).toBeEnabled();
  });
});
