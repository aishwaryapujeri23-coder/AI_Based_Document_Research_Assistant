# REST API

Base path `/api/v1`. Interactive docs at `/docs` (disabled when `APP_ENV=production`). All bodies are JSON except uploads (multipart).

| Method | Path | Purpose | Success | Errors |
|---|---|---|---|---|
| POST | `/documents/upload` | Upload + ingest a PDF (`file` field) | 201 + `Location` | 400, 409, 413, 415, 422, 429 |
| GET | `/documents?limit&offset` | List documents, newest first | 200 | 422 |
| GET | `/documents/{id}` | Details + section-to-page map | 200 | 404 |
| GET | `/documents/{id}/file` | Original PDF, inline (for the source viewer; `#page=N`) | 200 | 404 |
| DELETE | `/documents/{id}` | Remove document, chunks and stored file | 204 | 404 |
| POST | `/query` | Ask a question (runs the agent) | 200 | 422, 429, 502, 503 |
| GET | `/queries?limit` | Recent questions with status/route/latency | 200 | |
| GET | `/health[?deep=true]` | Readiness: DB, pgvector, LLM config, (MCP server) | 200 / 503 | |
| GET | `/metrics[?hours=N]` | Query, latency, tool-success and request statistics | 200 | 422 |

## Query
```bash
curl -X POST localhost:8000/api/v1/query -H 'content-type: application/json' \
  -d '{"question": "What was revenue growth from 2024 to 2025?", "document_ids": ["<uuid>"]}'
```
`document_ids` is optional (omit to search everything). Response (abridged):
```json
{"request_id": "...", "status": "answered", "intent": "multi_step", "route": "rag+calculator",
 "answer": "Revenue grew 15.34% ... [1].",
 "sources": [{"index": 1, "document_name": "report.pdf", "page_number": 42, "section_title": "Financial Results",
              "snippet": "...", "score": null, "cited": true}],
 "calculation": {"expression": "(4210 - 3650) / 3650 * 100", "formatted": "15.3425", "inputs": [...]},
 "tool_calls": [...], "steps": [{"node": "analyze_query", "status": "ok", "duration_ms": 412.5, "detail": "intent=multi_step"}],
 "timings": {"retrieval_ms": 38.1, "llm_ms": 1900.2, "total_ms": 2011.7}, "warnings": []}
```
`status` is `answered` or `insufficient_evidence` (both HTTP 200: the second means the documents did not contain enough
to answer). `warnings` lists soft problems (e.g. a number in the answer that appears in no source).

## Errors
Every error has the same shape and never contains stack traces or echoed input:
```json
{"error": {"code": "duplicate_document", "message": "...", "request_id": "…", "details": {"existing_document_id": "…"}}}
```
| HTTP | codes |
|---|---|
| 400 | `invalid_document` (empty, encrypted, too many pages) |
| 404 | `document_not_found`, `not_found` |
| 409 | `duplicate_document` (same bytes already uploaded) |
| 413 | `file_too_large`, `payload_too_large` (rejected from `Content-Length` or while streaming) |
| 415 | `unsupported_file_type` (extension or content is not a PDF) |
| 422 | `validation_error` (with `details[].field`), `invalid_query`, `document_unprocessable` (corrupt / no text layer) |
| 429 | `rate_limited` (+ `Retry-After`) |
| 502 | `rate_limit`, `timeout`, `auth`, ... (the LLM provider failed) |
| 503 | `not_configured` (no LLM key/model), `tools_unavailable`, `unavailable` |
| 500 | `internal_error` (generic; details only in server logs, keyed by `request_id`) |

## Cross-cutting behaviour
- **Request IDs:** send `X-Request-ID` (8-64 chars `[A-Za-z0-9._-]`) or one is generated; it is returned in the header, in every
  error body, in logs, and stored in `query_history`.
- **Rate limits (per client, per minute):** query 20, upload 10 (`RATE_LIMIT_*`). In-memory and per process; behind a reverse
  proxy set `TRUST_PROXY_HEADERS=true` or all users share one bucket. Do **not** enable it when the API is directly reachable
  (clients could spoof `X-Forwarded-For`).
- **Upload limits:** `MAX_UPLOAD_MB` (default 25), PDF magic bytes verified, `MAX_PDF_PAGES`, safe stored filenames.
- **CORS:** only `CORS_ORIGINS`; no credentials.
- **Headers:** `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` on API responses.
- **Startup:** the API starts without an LLM key; only `/query` returns 503 until `GROQ_API_KEY` and `GROQ_MODEL` are set.

## Known limitations
- **No authentication or per-user data isolation.** Anyone who can reach the API can upload, query and delete. Put it behind an
  authenticating gateway or add auth before exposing it beyond a trusted network.
- Deduplication is by exact file bytes: re-saving the same PDF produces a new document.
- `/metrics` is unauthenticated and aggregate-only (no query text).
