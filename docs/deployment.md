# Deployment

## Quick start (Docker Compose)
```bash
cp .env.example .env
#   set POSTGRES_PASSWORD (required), GROQ_API_KEY and GROQ_MODEL (needed for /query)
docker compose up --build
```
- UI: http://localhost:8080 (nginx; proxies `/api` to the backend)
- API docs (only when `APP_ENV` is not `production`): http://localhost:8000/docs
- The first build downloads CPU-only PyTorch and bakes the embedding model into the image (several hundred MB); later builds use the cache.

Without `GROQ_API_KEY`/`GROQ_MODEL` the stack still starts and you can upload and browse documents; `/query` answers
`503 not_configured` and the UI says what to set.

## Services
| Service | Image | Port | Notes |
|---|---|---|---|
| `db` | `pgvector/pgvector:pg16` | not published | volume `pgdata`; internal network |
| `mcp-server` | built from `mcp_server/Dockerfile` (context = repo root) | not published | internal network; **no authentication, so never publish it** |
| `backend` | built from `backend/Dockerfile` | `127.0.0.1:8000` | runs `alembic upgrade head` on start; volume `uploads` |
| `frontend` | built from `frontend/Dockerfile` (nginx-unprivileged) | `8080` | the only service published on all interfaces |

Start order (health-gated): `db` healthy -> `mcp-server` and `backend` -> `frontend` (waits for `backend` healthy).
Backend health = database + pgvector reachable (it does not depend on the LLM or tool server).

## Configuration
Everything is environment variables (see `.env.example`). The ones you will touch (defaults shown are the **docker compose** defaults; the complete reference below lists the code defaults):

| Variable | Compose default | Meaning |
|---|---|---|
| `POSTGRES_PASSWORD` | none (**required**) | database password; avoid `@ : / ? #` (it is embedded in a URL) |
| `GROQ_API_KEY`, `GROQ_MODEL` | empty | LLM credentials (`LLM_PROVIDER=groq`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`) |
| `EVIDENCE_MIN_SCORE` | `0.20` | evidence relevance threshold; **calibrate** with `eval_retrieval.py` |
| `MAX_UPLOAD_MB` | `25` | upload limit (nginx allows `30m`; keep nginx above it) |
| `APP_ENV` | `production` in compose | `production` disables `/docs` and forbids the test embedder |
| `FRONTEND_PORT`, `BACKEND_PORT` | `8080`, `8000` | host ports |
| `CORS_ORIGINS` | `http://localhost:8080` | only matters if the UI is served from another origin |

### Complete reference
Every variable in `.env.example` (defaults come from `backend/app/core/config.py`; a test fails if this list and the code drift apart).

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `development` | `development`, `test` or `production`. `production` hides `/docs` and forbids the test-only embedder |
| `LOG_LEVEL` | `INFO` | logging level |
| `LOG_FORMAT` | `json` | `json` (structured, default) or `text` |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | comma-separated origins allowed by CORS (only needed if the UI is served from another origin) |
| `DATABASE_URL` | *(from `POSTGRES_*` in compose)* | SQLAlchemy URL; compose builds it from the `POSTGRES_*` variables |
| `EMBEDDING_PROVIDER` | `sentence_transformers` | `sentence_transformers` (production) or `hashing` (tests only) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model id |
| `EMBEDDING_DIM` | `384` | vector size; **fixed in the database schema** (must match the model) |
| `MAX_UPLOAD_MB` | `25` | upload size limit (keep nginx's `client_max_body_size` slightly above it) |
| `MAX_PDF_PAGES` | `600` | reject PDFs with more pages |
| `UPLOAD_DIR` | `./uploads` (`/data/uploads` in the image) | where original PDFs are stored (a volume in compose) |
| `CHUNK_TARGET_WORDS` | `200` | chunking: target size |
| `CHUNK_MAX_WORDS` | `300` | chunking: hard maximum |
| `CHUNK_OVERLAP_WORDS` | `40` | chunking: sentence-level overlap |
| `CHUNK_MIN_WORDS` | `25` | chunking: smaller trailing fragments are folded into the previous chunk |
| `APP_VERSION` | `0.1.0` | reported by `/health` |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `20` | per client, `/query` |
| `RATE_LIMIT_UPLOAD_PER_MINUTE` | `10` | per client, `/documents/upload` |
| `TRUST_PROXY_HEADERS` | `False` | use `X-Forwarded-For` for rate limiting. Enable **only** behind a proxy that overwrites it |
| `WARMUP_EMBEDDER` | `True` | load the embedding model at start-up |
| `MCP_TRANSPORT` | `streamable-http` | `streamable-http` (how the backend reaches the tool server; `stdio` spawns it as a subprocess) |
| `MCP_SERVER_URL` | `http://localhost:8001/mcp` | tool server URL for `streamable-http` |
| `MCP_SERVER_HOST` | `127.0.0.1` | bind address of the tool server process |
| `MCP_SERVER_PORT` | `8001` | port of the tool server process |
| `MCP_ALLOWED_HOSTS` | `localhost:*,127.0.0.1:*,mcp-server:*` | Host headers the tool server accepts (DNS-rebinding protection) |
| `MCP_CALL_TIMEOUT_SECONDS` | `30.0` | timeout per tool call |
| `AGENT_MAX_STEPS` | `4` | max retrieval tool calls per question |
| `AGENT_TOP_K` | `6` | default passages per search |
| `AGENT_TOP_K_MAX` | `12` | upper bound on the `top_k` the model may request |
| `AGENT_MAX_EVIDENCE` | `8` | passages given to the answer prompt |
| `EVIDENCE_MIN_SCORE` | `0.2` | similarity below this is treated as irrelevant. **Untuned default: calibrate with `eval_retrieval.py`** |
| `MAX_QUERY_CHARS` | `2000` | maximum question length |
| `LLM_TIMEOUT_SECONDS` | `60.0` | per LLM request |
| `LLM_MAX_RETRIES` | `2` | retries on 429/5xx/timeouts (exponential backoff) |
| `LLM_MAX_TOKENS` | `1024` | max tokens per completion |
| `LLM_TEMPERATURE` | `0.0` | sampling temperature (0 = most deterministic) |
| `LLM_JSON_MODE` | `False` | send `response_format=json_object` (enable only if your model supports it; the agent does not depend on it) |
| `LLM_PROVIDER` | `groq` | `groq` (see `app/llm/factory.py` to add one) |
| `GROQ_API_KEY` | *(empty)* | **secret**: your Groq API key (never logged or stored) |
| `GROQ_MODEL` | *(empty)* | Groq model id (no default on purpose) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | `research`, **required**, `research` | database credentials (compose only; avoid `@ : / ? #` in the password) |
| `FRONTEND_PORT`, `BACKEND_PORT` | `8080`, `8000` | host ports published by compose (the backend binds to `127.0.0.1`) |

Changing the embedding model: set `EMBEDDING_MODEL` and `EMBEDDING_DIM`, rebuild with `--build-arg EMBEDDING_MODEL=...`
(the image bakes the model), add an Alembic migration for the new vector size and re-ingest. The dimension is fixed in the schema.

## Verify it works (run these on your machine; I could not run Docker while building)
```bash
docker compose ps                                  # every service should reach "healthy"
python scripts/smoke_test.py                       # end to end through nginx; add --require-llm to fail if no key
docker compose exec backend python -m app.mcp.check   # the MCP tool server, from inside (it is not published)
```
Expected `smoke_test.py` result with a configured LLM: every check `PASS` (the page-citation check requires that retrieval puts
pages 4-5 in the top results for "major risks", which is a genuine retrieval-quality check). Without a key the LLM checks are `SKIP`
and the exit code is 0.

## Operations
- **Logs:** JSON on stdout (`docker compose logs -f backend`), one `agent_run` line per question (request id, route, tools, retrieval/LLM/total ms); secrets are redacted.
- **Metrics:** `GET /api/v1/metrics` (queries, outcomes, p50/p95 latency, tool success rates).
- **Backups:** `docker compose exec db pg_dump -U $POSTGRES_USER $POSTGRES_DB > backup.sql` and back up the `uploads` volume (needed by the PDF viewer).
- **Upgrades:** `docker compose up --build -d`; migrations run automatically at backend start. One backend replica is assumed (concurrent migrations are not coordinated).
- **Reset everything:** `docker compose down -v` (deletes the database and uploaded files).

## Production checklist
- [ ] Put an authenticating reverse proxy in front (the app has **no authentication**).
- [ ] Terminate TLS at that proxy; keep `TRUST_PROXY_HEADERS=true` only while the backend is reachable solely through a proxy that overwrites `X-Forwarded-For`.
- [ ] Do not publish `mcp-server` or `db`.
- [ ] Use a long random `POSTGRES_PASSWORD`; keep `.env` out of version control (already in `.gitignore`).
- [ ] Calibrate `EVIDENCE_MIN_SCORE`; run `evaluation/scripts/eval_agent.py` against your model.
- [ ] Turn the nginx `Content-Security-Policy-Report-Only` header into an enforcing policy after checking the browser console.
- [ ] Multiple replicas: replace the in-memory rate limiter and run migrations as a separate one-off step.

## Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| `POSTGRES_PASSWORD` error on `up` | set it in `.env` (compose refuses to start without it) |
| Backend unhealthy, logs say "database not reachable" | `db` not healthy yet or wrong credentials; check `docker compose logs db` |
| `/query` -> 503 `not_configured` | set `GROQ_API_KEY` and `GROQ_MODEL` in `.env`, then `docker compose up -d` |
| `/query` -> 503 `tools_unavailable` | `docker compose logs mcp-server`; run `python -m app.mcp.check` inside `backend` |
| `/query` -> 502 | the LLM provider rejected or timed out; check the key/model; logs show the error class |
| Upload -> 422 "No extractable text" | scanned PDF; OCR is not supported |
| Upload -> 413 | over `MAX_UPLOAD_MB` (nginx stops at 30 MB) |
| "Cannot reach the server" in the UI | backend not healthy; `docker compose ps` |
| PDF viewer pane stays blank | the viewer needs the UI and API on one origin (use port 8080, not a separate dev server on another host) |
| Everyone gets `429` at once | a proxy is hiding client IPs: ensure it overwrites `X-Forwarded-For` and `TRUST_PROXY_HEADERS=true` |
| Build fails fetching `download.pytorch.org` | the build needs internet access to that host and to Hugging Face (model download) |

## Local development without Docker for the app itself
```bash
# 1. a PostgreSQL with pgvector (the compose db is intentionally not published, so start a separate one)
docker run -d --name pgv -p 5432:5432 -e POSTGRES_USER=research -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=research pgvector/pgvector:pg16

# 2. Python environment
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt

# 3. configuration and database schema
cp .env.example .env     # set DATABASE_URL=postgresql+psycopg2://research:devpass@localhost:5432/research, GROQ_API_KEY, GROQ_MODEL
(cd backend && alembic upgrade head)

# 4. run (three terminals)
PYTHONPATH=backend:. python -m mcp_server.server --transport streamable-http --port 8001
(cd backend && uvicorn app.main:app --reload)          # http://localhost:8000/docs
(cd frontend && npm ci && npm run dev)                  # http://localhost:5173 (proxies /api to :8000)
```
Run the tests with `pytest` from the repository root. They need a PostgreSQL with pgvector and a superuser able to create
databases: the defaults point at `postgresql+psycopg2://app:app_dev_pw@localhost:5432/research_test`; override with
`TEST_DATABASE_URL`. Frontend: `cd frontend && npm test`.
