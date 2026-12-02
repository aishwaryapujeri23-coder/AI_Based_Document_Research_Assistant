# Interview preparation notes

Written for an entry-level AI Engineer. Each answer says what was built, why, and what its limits are. Being able to state the
limits is more convincing than claiming there are none.

## The 30-second pitch
"It's a document question-answering platform. You upload PDFs; an agent decides which tools it needs, retrieves evidence with RAG over
PostgreSQL/pgvector, does arithmetic through a sandboxed calculator tool exposed over MCP, and answers with page citations. The part
I'm proudest of is the guardrails: the model proposes, but ordinary code validates tool calls, verifies every number against a quote
from the source, and refuses when the evidence is weak. I tested those guardrails by deliberately breaking them."

## Why ...?

**Why RAG?** An LLM does not know your documents and cannot be retrained for each upload. RAG retrieves the relevant passages at
question time and puts them in the prompt, so answers come from the documents and can cite pages. Alternatives: fine-tuning (expensive,
hard to update, no citations) and stuffing the whole document in the context (cost, context limits, "lost in the middle").

**Why LangGraph?** The workflow branches and loops: not enough evidence -> stop; arithmetic needed -> extract, verify, maybe retry,
then calculate. A plain chain cannot branch; a free-running "agent loop" lets the model decide everything, including skipping checks.
LangGraph is an explicit state machine: the model writes content at four nodes, while routing and validation are code it cannot bypass.
It is also easy to test: every router is a pure function.

**Why MCP instead of plain functions?** MCP gives runtime discovery (the agent asks the server which tools exist and gets JSON
Schemas), a validated contract, process isolation (the tool server never sees the LLM key, runs read-only, sits on an internal
network) and reuse (any MCP client can use the tools). The cost is an extra process and network hop, which is not worth it for a
three-line helper but is for tools that touch the database. See `mcp.md`.

**Why FastAPI?** Type-driven validation with Pydantic, automatic OpenAPI docs, dependency injection (which made tests easy: swap the
database session, embedder, LLM and tool client), and async support for waiting on the LLM.

**Why PostgreSQL + pgvector?** One database for relational data and vectors, so deleting a document removes its chunks in the same
transaction and there is no second system to keep in sync. HNSW gives fast approximate nearest-neighbour search. A dedicated vector
database wins at very large scale; for thousands of documents this is simpler and enough.

**Why Docker / Compose?** One command reproduces the whole stack with health-gated start-up, and the isolation I wanted
(internal network, non-root users, dropped capabilities) is expressed in the compose file. Caveat: I could not run Docker while
building, so I validated the files with tests and ran the entrypoint and nginx config natively; the first real `docker compose up` is yours.

**Why Sentence Transformers?** Free, local, no data leaves the machine, and small models such as `all-MiniLM-L6-v2` (384 dimensions)
run on CPU. The embedder sits behind an interface so a stronger model is a config change plus a migration.

## How does the agent select tools?
1. The model sees the real tool names, parameters and descriptions advertised by the MCP server and returns a JSON plan.
2. Code treats that plan as a **proposal** and filters it: tool must be on the retrieval allow-list, arguments must pass the tool's JSON
   Schema, `top_k` is clamped, steps are capped, and the document scope comes from the request, never from the model.
3. If nothing valid is left for a document question, a default search on the user's question runs.
4. `calculate` is never in the model's plan: it runs later and only receives numbers that passed verification.

## How does retrieval work?
Chunks are embedded when a document is uploaded. At question time the (rewritten) query is embedded with the same model, pgvector
returns the nearest chunks by cosine similarity (HNSW index), and anything below `EVIDENCE_MIN_SCORE` is dropped. Exact figures are
better found with a text search tool, so the agent can choose between semantic search and exact-phrase search.

## How are hallucinations reduced?
Layered, because no single layer is enough:
1. **Retrieval threshold:** refuse (without calling the LLM) when the evidence is weak.
2. **Prompt:** answer only from numbered passages, cite `[n]`, say what is missing.
3. **Prompt-injection hygiene:** passages are delimited and escaped; the model is told they are data.
4. **Numbers:** the model must quote the source verbatim; code checks the quote exists and contains the number; arithmetic is done by a tool.
5. **Citations:** invented `[n]` markers are stripped; sources are built from what was actually cited.
6. **Tripwire:** numbers in the answer that appear in no source are reported as warnings.
7. **Visibility:** the UI shows sources, the calculation with its quotes and the full tool trace.
Honest limit: verification proves a number appears in the quoted text, not that it is the right column or year.

## How is the system evaluated?
A 37-question dataset over two fictional annual reports (factual, table-column traps, summarisation, comparison, multi-step
calculations, metadata, unanswerable and out-of-scope questions), with expected values, source pages and evidence phrases. A validator
checks the ground truth against the actual PDFs. **Retrieval** is measured without an LLM (hit@k, MRR, page recall, and an
evidence-threshold sweep that shows how to set `EVIDENCE_MIN_SCORE`). **Agent** evaluation measures answer correctness, citation hit rate,
false refusals, correct refusals, ungrounded numbers, tool success rate and latency, with an optional (noisy) LLM-as-judge. The metrics
code is unit-tested and I mutation-tested the scoring logic. See `evaluation/README.md`.

## Bugs I found by testing (good stories, and true)
- **Table headers read as headings.** Building a realistic corpus showed that `Metric FY2025 FY2024` was treated as a section heading,
  detaching the column labels from the figures: exactly the context needed to avoid mixing up years. Fixed, with regression tests.
- **A weak test.** My DNS-rebinding test passed even with the protection disabled (it sent an empty body and accepted three status codes).
  I found it by deliberately disabling the feature, then rewrote the test to require 200 for an allowed host and exactly 421 otherwise.
- **An outage scored as success.** The server's error text contains "can't answer", which my refusal detector matched, so an LLM outage
  would have counted as correct refusals on every unanswerable question. A mutation test exposed the missing test.
- **Metrics labels.** FastAPI reports route paths relative to the sub-router, so request metrics were mislabelled; unmatched paths could also
  have grown the metrics map without bound. Fixed using path parameters and a single `unmatched` label.
- **A Host-header bug in my nginx config** (`$host` drops the port, which breaks the backend's absolute redirects), found by running the config
  in a real nginx.

## Limitations to state up front
No authentication or multi-tenancy; no OCR; no conversation memory; the relevance threshold needs calibrating for your embedder;
verification checks existence not semantics of a number; answer quality with Groq was not measured by me (no API access in my build
environment); Docker was not run by me; the UI was never rendered in a real browser.

## Future improvements
- **Security and tenancy:** authentication, per-user collections, audit logging.
- **Ingestion:** OCR for scanned PDFs, layout-aware table extraction, asynchronous ingestion with a job queue and progress.
- **Retrieval:** hybrid keyword + vector search, a cross-encoder reranker, query expansion, per-document-type chunking.
- **Agent:** conversation memory, answer streaming, parallel tool calls, a verification step that checks the *column/year* of an extracted figure, not just its presence.
- **Evaluation:** a larger human-reviewed set that includes real, messy reports; CI that runs the suite, the smoke test and a small evaluation on every change.
- **Operations:** shared rate limiting (Redis), migrations as a separate job, tracing (OpenTelemetry), an enforcing Content-Security-Policy.

## Likely questions, short answers
- *What happens if the model returns invalid JSON?* One corrective retry, then a heuristic default plan and a warning on the result.
- *What stops a prompt injected in a PDF from calling tools?* The plan is made before retrieval and then validated against an allow-list;
  passages are escaped data; the calculator only receives verified numbers.
- *How would you scale it?* Multiple backend replicas behind a gateway (shared rate limiting, migrations as a one-off job), async ingestion
  with a queue, a GPU or hosted embedding service, and pgvector partitioning or a dedicated vector store.
- *Why not stream the answer?* The agent needs the whole retrieved set and verified numbers before writing; streaming the final step is a
  reasonable next feature, but I would not fake progress.
- *What would you do next?* OCR, authentication and per-user collections, hybrid (keyword + vector) retrieval, a reranker, answer streaming,
  and a bigger, human-reviewed evaluation set.
