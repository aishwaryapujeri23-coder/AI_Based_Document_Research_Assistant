import { ApiError } from "../api/client";

export interface ErrorView {
  title: string;
  hint: string;
}

/** Turns an API failure into something a user can act on. */
export function describeError(error: unknown): ErrorView {
  if (!(error instanceof ApiError)) return { title: "Something went wrong", hint: "Please try again." };
  switch (true) {
    case error.code === "cancelled":
      return { title: "Cancelled", hint: "The request was stopped." };
    case error.status === 429:
      return { title: "Too many requests", hint: error.retryAfterSeconds ? `Please wait ${error.retryAfterSeconds} seconds and try again.` : "Please wait a moment and try again." };
    case error.code === "not_configured":
      return { title: "The language model is not configured", hint: `${error.message} (Set GROQ_API_KEY and GROQ_MODEL on the server.)` };
    case error.code === "tools_unavailable":
      return { title: "The document tools are unavailable", hint: "The MCP tool server could not be reached. Try again shortly." };
    case error.status === 502 || error.status === 503:
      return { title: "The language model provider had a problem", hint: error.message };
    case error.status === 0:
      return { title: error.code === "timeout" ? "The request timed out" : "Cannot reach the server", hint: error.message };
    case error.status === 413:
      return { title: "File too large", hint: error.message };
    case error.status === 415:
      return { title: "Unsupported file", hint: error.message };
    case error.status === 409:
      return { title: "Already uploaded", hint: error.message };
    default:
      return { title: "Request failed", hint: error.message };
  }
}
