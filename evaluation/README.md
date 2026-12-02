# Evaluation

Reproducible, scriptable evaluation of retrieval and of the whole agent. **Nothing here is invented: results files are written by
the scripts, and the agent evaluation refuses to run (exit code 2, no file written) without a configured LLM.**

## Contents
```
datasets/qa.jsonl        37 questions with ground truth (fictional Helios Dynamics annual reports, FY2025 and FY2024)
sample_corpus.py         generates the two reports as real PDFs (byte-reproducible); data/sample/ holds the committed copies
metrics.py               pure, unit-tested metric functions
retrieval_eval.py        retrieval evaluation (no LLM)
agent_eval.py            end-to-end agent evaluation (needs an LLM)
report.py                Markdown tables + SVG chart
scripts/validate_dataset.py   checks every expected page / phrase / number against the PDFs
scripts/eval_retrieval.py     CLI
scripts/eval_agent.py         CLI
results/                 outputs (.json full detail, .md report, .svg chart)
```

## The dataset
Each line: `id`, `category`, `question`, `expected_behavior` (`answer` | `refuse` | `direct`), `expected_answer`, `sources`
(`document` + `pages`), `evidence_phrases`, `expected_values`, `expected_keywords`, optional `forbidden_keywords`.

| Category | n | What it tests |
|---|---|---|
| factual | 10 | single figures and facts |
| table_column | 3 | the answer is in the *other* column (e.g. FY2024 net income from the FY2025 report) |
| summarization | 3 | multi-passage synthesis |
| comparison | 3 | across years and across both documents |
| multi_step | 9 | retrieval + arithmetic (growth, margins, shares, net debt) |
| calculation | 1 | arithmetic with no documents |
| metadata | 3 | sections, page numbers, page counts |
| unanswerable | 3 | not in the documents: must refuse |
| out_of_scope | 2 | not about documents: answer briefly, no tools, no outside facts (`forbidden_keywords` catches "Argentina") |

**Why synthetic documents?** The build environment could not download public reports, and a corpus we control gives exact ground truth.
`validate_dataset.py` proves the ground truth matches the PDFs, and a test recomputes every calculated answer from the corpus figures.
You can ingest any real report into the app; only this dataset refers to the sample files.

## Metrics
**Retrieval** (the raw question is the query, so this is a baseline for the retrieval layer, not for the agent, which rewrites queries):
a chunk is *relevant* if it is from an expected document and page and contains an evidence phrase.
`hit@k` any relevant chunk in the top k; `MRR` mean reciprocal rank of the first relevant chunk; `page recall@k` share of expected
(document, page) pairs covered; `precision@k` share of top-k that are relevant. The **threshold sweep** shows, per candidate
`EVIDENCE_MIN_SCORE`, how many answerable questions still pass and how many unanswerable ones are refused: pick the balanced value.

**Agent:** `answer correctness` (all expected numbers present, integers exactly, decimals within 0.01; all keywords; no forbidden words),
`citation hit rate` (a *cited* source is an expected page), `false refusal rate` (answerable but refused), `refusal accuracy`
(unanswerable correctly refused), `out-of-scope handling` (no tools, no sources, no outside facts), `ungrounded-number rate`
(answers with a "number not found in sources" warning), `calculator use` on multi-step questions, `tool execution success rate`,
latency (avg / p50 / p95 total, retrieval and LLM) and error rate. An outage never counts as a correct refusal.
`--judge` adds LLM-as-judge relevance and faithfulness (1-5). Treat it as a trend indicator: it is noisy, and judging with the same
model that answered favours that model's style.

## Running
```bash
# validate the ground truth (no database, no LLM)
python evaluation/scripts/validate_dataset.py

# retrieval: needs PostgreSQL+pgvector (see docs/deployment.md "Local development") and your embedder
EMBEDDING_PROVIDER=sentence_transformers python evaluation/scripts/eval_retrieval.py --label minilm

# agent: needs a configured LLM in .env (GROQ_API_KEY, GROQ_MODEL); real API calls
python evaluation/scripts/eval_agent.py                 # in-process tools
python evaluation/scripts/eval_agent.py --tools mcp     # use the running MCP server
python evaluation/scripts/eval_agent.py --judge --limit 10
```
The scripts ingest the sample reports (reusing them if present), evaluate **scoped to those documents only**, then delete what
they added. The agent evaluation does not write to `query_history`. Each result file records the configuration (embedder, chunking,
threshold, LLM, dataset hash, timestamp). Retrieval results are deterministic for a given embedder; LLM results vary run to run.

## Results in this repository
| File | What it is |
|---|---|
| `results/retrieval_hashing-test-embedder.*` | A real run of the retrieval evaluation with the **lexical test embedder** (feature hashing). It demonstrates the harness and is **not representative** of the production embedder: hit@1 33.3%, hit@5 66.7%, MRR 0.455 over 30 questions. |

**No agent-evaluation results are included**: they require an LLM API key, which was not available while building this project. Run
`eval_agent.py` with your key to produce them; the numbers will appear in `results/` and are yours to cite.

## Limitations
- Small (37 questions) and synthetic: good for regression testing and for finding failure modes, not for claiming general accuracy.
- The documents are clean generated PDFs; real reports have messier layout (columns, scanned pages, footnotes).
- Retrieval scoring uses evidence phrases, so it rewards finding the right text, not the best possible chunking.
- Keyword/number checks can mark a correct but differently phrased answer wrong (and, rarely, a wrong answer right if it mentions the right number). Read the failure list in the report.
- LLM-as-judge is optional and biased; the deterministic metrics are the primary signal.
