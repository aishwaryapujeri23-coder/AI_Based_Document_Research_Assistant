# Agent workflow (LangGraph)

## Why LangGraph?
The question "what was revenue growth?" is not one LLM call. It is *plan, retrieve, check, extract, verify,
calculate, answer*, with branches (not enough evidence, retry, tool failure). A plain chain can't branch or
loop; a free-roaming "agent loop" lets the model decide everything, including skipping safety checks.
LangGraph gives a **explicit state machine**: the model fills in content at four nodes, while routing and every
safeguard are ordinary code that the model cannot bypass. It is also easy to test (each router is a pure
function) and to draw.

## The graph

```mermaid
flowchart TD
    S([START]) --> A[analyze_query<br/>LLM: intent + proposed tools]
    A --> P[plan_tools<br/>code: validate the plan]
    P -->|retrieval steps| E[execute_tools<br/>MCP calls]
    P -->|calculation only| PC
    P -->|not about documents| D[direct_answer<br/>LLM]
    E --> AS[assess_evidence<br/>code: relevance threshold]
    AS -->|not enough evidence| I[insufficient_answer<br/>code, no LLM]
    AS -->|needs arithmetic| PC[plan_calculation<br/>LLM: values + formula]
    AS -->|otherwise| G[generate_answer<br/>LLM]
    PC --> V[verify_values<br/>code]
    V -->|verified| EC[execute_calculation<br/>MCP calculate]
    V -->|rejected, attempt 1| PC
    V -->|rejected, attempt 2| I
    EC -->|ok| G
    EC -->|math error| I
    G --> AT[attach_sources<br/>code]
    AT --> Z([END])
    D --> Z
    I --> Z
    F[fail_answer] --> Z
    A -.error.-> F
    E -.all tools failed.-> F
    G -.error.-> F
```

LLM nodes: `analyze_query`, `plan_calculation`, `generate_answer`, `direct_answer`. Everything else is deterministic.
Any provider error sets `state.error`; every router sends errors to `fail_answer`, which returns a safe message
(never an exception text).

## How the agent selects tools
1. `analyze_query` shows the model the *real* tool names, parameters and descriptions advertised by the MCP
   server and asks for JSON: `{intent, steps:[{tool, arguments}], needs_calculation}`.
2. `plan_tools` treats that as a **proposal** and filters it (`agents/planning.py`):
   - tool must be in the retrieval allow-list (`search_documents`, `get_document_metadata`, `query_document_database`)
     and exist on the server. `calculate` is deliberately not plannable.
   - arguments must validate against the tool's JSON Schema; `top_k` is clamped; steps are capped and de-duplicated.
   - the document scope comes from the request, never from the model (it can't invent or switch document ids).
   - if nothing valid remains for a document question, a default search on the user's question runs.
3. If the model's plan is not valid JSON, it gets one corrective retry, then a heuristic fallback plan is used and a
   warning is attached to the result.

## How retrieval is judged
`assess_evidence` keeps passages whose cosine similarity is >= `EVIDENCE_MIN_SCORE`. Exact-match and metadata hits
carry no score and count as strong. No strong evidence means the graph goes to `insufficient_answer`, which builds the
reply from a template (what was searched, closest pages) **without calling the LLM**, so nothing can be invented.

## How calculations stay honest
LLMs misread tables and mis-multiply. So:
1. `plan_calculation` must return named **values**, each with the passage index and a **verbatim quote**, plus a
   **formula template** using `{name}` placeholders.
2. `verify_values` checks, in code: the quote exists verbatim in that passage (or the question), the number is inside
   the quote, names are unique, placeholders resolve, and no document figure is typed directly into the formula.
3. Only then is the template filled with the verified numbers and sent to the sandboxed `calculate` tool.
4. A rejected plan is retried once with the exact problems as feedback; a second failure ends in "I could not verify
   the figures" instead of a guess.

## How hallucinations are reduced (layered)
| Layer | Mechanism |
|---|---|
| Retrieval | relevance threshold; refuse instead of answering from weak matches |
| Prompt | answer only from numbered passages; cite `[n]`; say what's missing |
| Untrusted text | passages are delimited and the closing tag is escaped; model told never to follow instructions in them |
| Numbers | verbatim-quote verification; arithmetic delegated to a tool |
| Citations | invalid `[n]` markers stripped; sources built from what was actually cited |
| Tripwire | numbers in the answer found in no source, question or calculation are reported in `warnings` |
| Visibility | every result has sources with pages, the tool trace and per-step timings |

## Result, logging and persistence
`AgentResult` carries answer, status (`answered | insufficient_evidence | error`), intent, route (`rag`,
`rag+calculator`, `metadata`, `direct`...), sources, calculation, tool calls, per-node steps and timings.
Each run writes one `query_history` row and one `tool_execution_logs` row per tool call, and one structured log line
(request id, route, tools, retrieval count, retrieval/LLM/total latency, error). Persistence failures are logged and
never break the answer. Secrets never reach logs (tested).

## Limitations (honest list)
- **Verification proves a number exists in the quoted text, not that it is the right column/year.** A model could
  quote the row correctly but pick the wrong column. Evaluation questions with multi-column tables target this.
- The relevance threshold is embedder-specific. `0.20` is an *untuned starting point* for MiniLM; calibrate it with
  the evaluation harness. (The lexical test embedder needs ~0.05.)
- No conversation memory: each question is independent.
- Scanned PDFs (no text layer) are rejected; there is no OCR.
- The numeric-grounding tripwire ignores integers < 10 and is advisory, not a faithfulness proof.
- Answer quality with Groq has **not** been measured here (no API key in the build sandbox). Agent tests use a
  scripted LLM to verify control flow and guardrails against real tools and a real database.
