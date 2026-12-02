import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { apiError, makeDoc, renderWithApi } from "../test/helpers";
import { validateFile } from "../lib/validation";
import { UploadZone } from "./UploadZone";

const pdf = (name = "report.pdf", size = 2048) => new File([new Uint8Array(size)], name, { type: "application/pdf" });
const created = { status: 201, body: makeDoc() };

describe("validateFile", () => {
  it.each([
    [new File(["x"], "notes.txt"), /Only PDF/],
    [new File([], "empty.pdf"), /empty/],
    [new File([new Uint8Array(3 * 1024 * 1024)], "big.pdf"), /limit is 2 MB/],
  ])("rejects %#", (file, message) => expect(validateFile(file, 2)).toMatch(message));
  it("accepts a PDF regardless of extension case", () => expect(validateFile(new File(["x"], "A.PDF"), 2)).toBeNull());
});

describe("UploadZone", () => {
  it("uploads a PDF as multipart and reports what was indexed", async () => {
    const onUploaded = vi.fn();
    const { calls } = renderWithApi(<UploadZone onUploaded={onUploaded} />, ({ method, path }) => (method === "POST" && path === "/documents/upload" ? created : undefined));
    await userEvent.upload(screen.getByLabelText("PDF files"), pdf());
    expect(await screen.findByText("Added")).toBeInTheDocument();
    expect(screen.getByText("4 pages, 5 passages indexed")).toBeInTheDocument();
    expect(onUploaded).toHaveBeenCalledTimes(1);
    expect(calls).toHaveLength(1);
  });

  it("rejects non-PDF, empty and oversized files without touching the network", async () => {
    const { calls } = renderWithApi(<UploadZone onUploaded={vi.fn()} maxMb={1} />, () => created);
    const input = screen.getByLabelText("PDF files");
    await userEvent.upload(input, [new File(["x"], "notes.txt", { type: "text/plain" })], { applyAccept: false });
    await userEvent.upload(input, pdf("big.pdf", 2 * 1024 * 1024));
    expect(await screen.findByText("Only PDF files are supported.")).toBeInTheDocument();
    expect(screen.getByText(/the limit is 1 MB/)).toBeInTheDocument();
    expect(screen.getAllByText("Failed")).toHaveLength(2);
    expect(calls).toHaveLength(0);
  });

  it("treats a duplicate as skipped, not as a failure", async () => {
    renderWithApi(<UploadZone onUploaded={vi.fn()} />, () => apiError(409, "duplicate_document", "This file was already uploaded as 'r.pdf'."));
    await userEvent.upload(screen.getByLabelText("PDF files"), pdf());
    expect(await screen.findByText("Skipped")).toBeInTheDocument();
    expect(screen.getByText(/Already uploaded/)).toBeInTheDocument();
  });

  it("shows the server's reason when ingestion fails and does not refresh the list", async () => {
    const onUploaded = vi.fn();
    renderWithApi(<UploadZone onUploaded={onUploaded} />, () => apiError(422, "document_unprocessable", "No extractable text found. Scanned/image-only PDFs need OCR."));
    await userEvent.upload(screen.getByLabelText("PDF files"), pdf("scan.pdf"));
    expect(await screen.findByText(/No extractable text found/)).toBeInTheDocument();
    expect(onUploaded).not.toHaveBeenCalled();
  });

  it("handles several files independently, one failing", async () => {
    let n = 0;
    renderWithApi(<UploadZone onUploaded={vi.fn()} />, () => (++n === 1 ? apiError(413, "file_too_large", "File exceeds the 25 MB limit.") : created));
    await userEvent.upload(screen.getByLabelText("PDF files"), [pdf("a.pdf"), pdf("b.pdf")]);
    await waitFor(() => expect(screen.getByText("Added")).toBeInTheDocument());
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText(/File too large/)).toBeInTheDocument();
  });

  it("accepts drag and drop and highlights the drop zone", async () => {
    renderWithApi(<UploadZone onUploaded={vi.fn()} />, () => created);
    const zone = screen.getByText(/Drag PDF files here/).closest(".dropzone") as HTMLElement;
    fireEvent.dragOver(zone);
    expect(zone).toHaveClass("dragging");
    fireEvent.drop(zone, { dataTransfer: { files: [pdf()] } });
    expect(await screen.findByText("Added")).toBeInTheDocument();
    expect(zone).not.toHaveClass("dragging");
  });
});
