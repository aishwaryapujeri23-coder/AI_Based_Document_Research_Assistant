import { describe, expect, it } from "vitest";
import { ApiError } from "../api/client";
import { describeError } from "./errors";
import { formatBytes, formatMs, formatPercent } from "./format";
import { splitCitations } from "./citations";

describe("splitCitations", () => {
  it("splits text and [n] markers, including adjacent ones", () => {
    expect(splitCitations("Revenue grew [2][3]. Risks [1].")).toEqual([
      { kind: "text", text: "Revenue grew " }, { kind: "cite", index: 2 }, { kind: "cite", index: 3 },
      { kind: "text", text: ". Risks " }, { kind: "cite", index: 1 }, { kind: "text", text: "." },
    ]);
  });
  it("leaves other brackets alone and never produces markup", () => {
    expect(splitCitations("See [note] and [1a] and <b>[x]</b>")).toEqual([{ kind: "text", text: "See [note] and [1a] and <b>[x]</b>" }]);
  });
  it("handles empty and citation-only strings", () => {
    expect(splitCitations("")).toEqual([]);
    expect(splitCitations("[7]")).toEqual([{ kind: "cite", index: 7 }]);
  });
});

describe("format", () => {
  it.each([[512, "512 B"], [2048, "2.0 KB"], [5 * 1024 * 1024, "5.0 MB"]])("formatBytes(%i)", (n, out) => expect(formatBytes(n)).toBe(out));
  it("formats durations and rates, tolerating nulls", () => {
    expect(formatMs(12.4)).toBe("12 ms");
    expect(formatMs(2500)).toBe("2.50 s");
    expect(formatMs(null)).toBe("–");
    expect(formatPercent(0.1534)).toBe("15.3%");
    expect(formatPercent(null)).toBe("–");
  });
});

describe("describeError", () => {
  const err = (status: number, code: string, message = "m", retry: number | null = null) => new ApiError(status, code, message, null, retry);
  it("tells the user how long to wait when rate limited", () => {
    expect(describeError(err(429, "rate_limited", "x", 17))).toEqual({ title: "Too many requests", hint: "Please wait 17 seconds and try again." });
  });
  it("explains the unconfigured-LLM case with the fix", () => {
    const view = describeError(err(503, "not_configured", "GROQ_API_KEY is not set."));
    expect(view.title).toMatch(/not configured/i);
    expect(view.hint).toContain("GROQ_API_KEY");
  });
  it.each([
    [err(0, "network_error"), "Cannot reach the server"], [err(0, "timeout"), "The request timed out"], [err(0, "cancelled"), "Cancelled"],
    [err(413, "file_too_large"), "File too large"], [err(415, "unsupported_file_type"), "Unsupported file"], [err(409, "duplicate_document"), "Already uploaded"],
    [err(503, "tools_unavailable"), "The document tools are unavailable"], [err(502, "rate_limit"), "The language model provider had a problem"],
  ])("titles %#", (error, title) => expect(describeError(error).title).toBe(title));
  it("handles non-API errors", () => expect(describeError(new Error("boom")).title).toBe("Something went wrong"));
});
