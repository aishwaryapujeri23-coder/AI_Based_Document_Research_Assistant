# MCP integration

## Why MCP instead of plain Python functions?

The agent could call `search(query)` and `calculate(expr)` directly as functions. We use the
Model Context Protocol because it gives real engineering benefits, not because it is fashionable:

| Concern | Plain functions | MCP |
|---|---|---|
| **Discovery** | Tool list is hard-coded in the agent | Agent asks the server `tools/list` and gets names, descriptions and JSON Schemas at runtime |
| **Contract** | Implicit (Python signature) | Explicit JSON Schema, validated by the server before any code runs |
| **Isolation** | Tools run inside the API process with its credentials | Tools run in their own process/container with their own least-privilege config (the tool server never sees the LLM API key) |
| **Reuse** | Only this app can call them | Any MCP client (another agent, an IDE, Claude Desktop) can use the same tools |
| **Extension** | Edit agent code | Add one module to `mcp_server/tools/`; the agent discovers it |
| **Scaling** | Tied to the API | The tool server can be scaled, restarted or replaced independently |

Trade-off: an extra network hop and a process to run. For a three-line helper that is overkill; for
tools that touch the database, run models, or may be shared, the isolation and contract are worth it.

## Components

```
backend/app/mcp/client.py     MCPToolClient: connects, lists tools, calls them, normalises results
mcp_server/server.py          MCPServer: registers tools, runs over stdio or streamable HTTP
mcp_server/context.py         ToolContext: DB sessions (READ ONLY), embedder, settings
mcp_server/tools/             one module per tool, each exposing build(ctx) -> ToolDefinition
    search_documents.py       semantic search (pgvector) with page/section citations
    calculator.py             safe arithmetic (AST allow-list; no eval)
    document_metadata.py      document details + section -> page map
    database_query.py         allow-listed, parameterised, read-only queries
    base.py                   result envelope, error boundary, ToolDefinition
```

### Adding a tool
1. Create `mcp_server/tools/my_tool.py` with `build(ctx) -> ToolDefinition`. Annotate parameters with
   `Annotated[..., Field(...)]`; the SDK turns them into the JSON Schema and enforces them.
2. Decorate the function with `@tool_boundary("my_tool")` and return `ok({...})` / raise `ToolError(code, msg)`.
3. Add the module to `_MODULES` in `mcp_server/tools/__init__.py`. Done: the agent sees it on next connect.

## Result contract

```json
{"ok": true,  "data": { ... }}
{"ok": false, "error": {"code": "math_error", "message": "Division by zero."}}
```

Three layers of failure, all surfaced to the agent as a `ToolResult` (never an uncaught exception):

1. **Schema violation** (wrong type, out of range, value not in an enum): rejected by the SDK before the
   tool runs; the client reports `invalid_arguments`.
2. **Domain error** (division by zero, unknown document, missing parameter): the tool returns `ok: false`
   with a stable `code` the agent can reason about.
3. **Infrastructure error** (timeout, dropped connection, unexpected exception): `timeout` / `transport_error`
   / `internal_error`. Internals such as stack traces and SQL are logged server-side, never returned.

## Transports

| | stdio | streamable HTTP |
|---|---|---|
| Used for | tests, local one-off runs | Docker Compose (separate `mcp-server` service) |
| Server lifecycle | spawned per client session | long-running |
| Config | `MCP_TRANSPORT=stdio` | `MCP_TRANSPORT=streamable-http`, `MCP_SERVER_URL=...` |

With stdio the client spawns the server subprocess and forwards only an allow-listed set of environment
variables (database URL, embedding settings...), **never** `GROQ_API_KEY`.

## Security properties (each one has a test, and each test was verified by breaking the code)

- **No code execution in `calculate`**: expressions are parsed with `ast` and walked against an allow-list.
  Names, attributes, calls to anything but `abs/round/min/max/sqrt`, comprehensions, lambdas, strings and
  complex numbers are rejected; exponent, magnitude, length and nesting depth are capped.
- **Database tool cannot write**: every tool session runs `SET LOCAL transaction_read_only = on`.
  The model also never writes SQL; it chooses one of five named queries with typed parameters.
- **No SQL injection**: ORM statements with bound parameters; `LIKE` wildcards in user text are escaped.
- **Controlled execution**: the client only calls tools the server advertised.
- **DNS-rebinding protection** on the HTTP transport with an explicit `MCP_ALLOWED_HOSTS` allow-list.

## Known limitations
- A new MCP connection is opened per agent run (simple and robust; costs one HTTP handshake).
- The streamable-HTTP server has no authentication. It is meant to be reachable only on the Docker
  network, not published to the host. Add OAuth/API-key auth before exposing it elsewhere.
- Search quality depends on the embedding model; see `docs/rag.md` and the evaluation results.
