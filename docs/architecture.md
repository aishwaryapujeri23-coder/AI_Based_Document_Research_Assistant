# Architecture

## System overview

```mermaid
flowchart LR
    U([User]) --> FE["Frontend<br/>React + nginx :8080"]
    FE -- "/api (same origin)" --> API["Backend<br/>FastAPI :8000"]
    API --> AG["Agent<br/>LangGraph"]
    AG -- "LLM calls (4 nodes only)" --> LLM[("LLM provider<br/>Groq, OpenAI-compatible")]
    AG -- "MCP over HTTP" --> MCP["MCP tool server :8001"]
    MCP --> DB[("PostgreSQL + pgvector")]
    API --> DB
    API -- "embed + store" --> EMB["Sentence Transformers<br/>(in-process)"]
    MCP -- "embed query" --> EMB
```

Four containers: `frontend` (nginx serving the React build and proxying `/api`), `backend` (FastAPI + the agent), `mcp-server`
(the tools) and `db` (PostgreSQL with the pgvector extension).

## Request flows

### Upload
`POST /documents/upload` -> size/type/magic-byte validation -> SHA-256 duplicate check -> pypdf text extraction per page ->
cleaning -> structure-aware chunking -> embeddings -> one transaction writes the `documents` row, all `document_chunks`
(text + page + section + vector) and the stored file. Any failure rolls back and removes the file.

### Question
```mermaid
sequenceDiagram
    participant UI
    participant API as FastAPI
    participant G as LangGraph agent
    participant L as LLM
    participant T as MCP tools
    UI->>API: POST /query {question, document_ids?}
    API->>G: run (request id, scope)
    G->>L: analyze_query (JSON plan)
    G->>G: plan_tools (validate: allow-list, JSON Schema, scope)
    G->>T: search_documents / query_document_database / ...
    T-->>G: passages with document, page, section, score
    G->>G: assess_evidence (relevance threshold)
    alt not enough evidence
        G-->>API: templated "insufficient evidence" (no LLM call)
    else needs arithmetic
        G->>L: plan_calculation (values + verbatim quotes + formula)
        G->>G: verify_values (quotes must exist in the sources)
        G->>T: calculate (sandboxed)
    end
    G->>L: generate_answer (numbered passages, [n] citations)
    G->>G: validate citations, flag ungrounded numbers, attach sources
    G-->>API: AgentResult
    API-->>UI: answer + sources + steps + timings
```
The model fills in content at four nodes; everything that enforces safety is ordinary code (see `agent_workflow.md`).

## Data model

```mermaid
erDiagram
    documents ||--o{ document_chunks : "has (ON DELETE CASCADE)"
    query_history ||--o{ tool_execution_logs : "has (ON DELETE CASCADE)"
    documents {
        uuid id PK
        string filename "sanitised display name"
        string storage_name "server-generated, never user input"
        string content_hash UK "sha256, duplicate detection"
        int page_count
        int chunk_count
        jsonb pdf_metadata
    }
    document_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index "unique per document"
        int page_number "1-based, exact citation"
        string section_title
        text text
        vector_384 embedding "HNSW index, cosine"
    }
    query_history {
        uuid id PK
        string request_id
        text query
        string status "answered | insufficient_evidence | error"
        string route "rag, rag+calculator, metadata, direct"
        jsonb tools_used
        jsonb sources
        float retrieval_latency_ms
        float llm_latency_ms
        float total_latency_ms
    }
    tool_execution_logs {
        uuid id PK
        uuid query_id FK
        string tool_name
        jsonb arguments "bounded in size"
        bool success
        float latency_ms
    }
```
The embedding dimension is fixed in the schema (384, matching `all-MiniLM-L6-v2`). Changing the model to a different size needs a new
migration and re-ingestion. Migrations: Alembic (`0001` schema, `0002` adds `status`/`intent` to `query_history`); `alembic check`
reports no drift between models and database.

## Trust boundaries and isolation

| Boundary | Control |
|---|---|
| Browser -> API | one origin through nginx; CORS only for `CORS_ORIGINS`; rate limits; size limits at nginx and in the API |
| User input -> database | ORM + bound parameters; `LIKE` wildcards escaped; the model never writes SQL |
| User input -> filesystem | server-generated storage names; sanitised display names; PDF magic bytes verified |
| Document text -> LLM | passages are delimited and the closing tag escaped; the model is told never to follow instructions inside them |
| LLM -> tools | allow-list + JSON Schema validation + forced document scope; `calculate` only receives verified numbers |
| Tools -> database | each tool call runs in a `READ ONLY` transaction |
| Containers | `db` and `mcp-server` are on an `internal` network (no internet, not published); only the frontend is published on all interfaces; the backend port is bound to localhost; `cap_drop: ALL`, `no-new-privileges`, non-root users |
| Secrets | `.env` only; redacted from logs; never stored in the database |

**There is no user authentication or per-user data isolation.** See Limitations.

## What happens when something is down

| Failure | Behaviour |
|---|---|
| Database | `/health` returns 503 `unhealthy`; the container healthcheck fails |
| No LLM key / model configured | the app starts; documents work; `/query` returns 503 `not_configured` |
| LLM provider error or timeout | `/query` returns 502 with the provider error class (never the raw provider message) |
| MCP tool server | `/query` returns 503 `tools_unavailable`; `/health?deep=true` reports it |
| A tool call fails | recorded in the trace; if every retrieval tool fails the run ends as an error; a failed calculation becomes "could not be completed" |
| Embedding model unavailable | startup logs `embedder_warmup_failed`; uploads fail with a generic 500 until fixed |

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Structure-aware chunking, never across pages | exact page citations; headings travel with the text | a section spanning pages is split at the page boundary |
| Insufficient evidence is a graph branch with a templated reply | the model cannot invent an answer it never gets to write | depends on a relevance threshold that must be calibrated per embedder |
| Calculations use verified values + a formula template | LLMs misread tables and mis-multiply | verification proves a number exists in its quote, not that it is the right column |
| One MCP connection per agent run | no cross-task lifecycle bugs; simple | one HTTP handshake per question |
| In-memory rate limiter | no extra infrastructure | per process: use a gateway or Redis for multiple replicas |
| pgvector in the same PostgreSQL | one store, transactional deletes, no sync problem | not a specialised vector DB; fine for thousands of documents, not billions |

## Limitations
- No authentication, no multi-tenancy, no per-user documents.
- Text PDFs only: scanned/image PDFs are rejected (no OCR). Tables are read as text lines; layout-heavy tables can lose structure.
- No conversation memory: each question stands alone.
- Duplicate detection is by exact bytes: a re-saved copy of the same PDF is a new document.
- The relevance threshold (`EVIDENCE_MIN_SCORE`) is an untuned default until you run the evaluation with your embedder.
- Answer quality with Groq has not been measured by this project's author (no API access during the build).
