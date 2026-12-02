"""Tests for the evaluation harness itself (ground truth, scoring, orchestration, reports, CLIs). They do not measure model quality."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.agents.result import AgentResult, SourceOut, StepOut, TimingsOut, ToolCallOut
from app.models import Document, DocumentChunk
from evaluation import metrics as m
from evaluation.agent_eval import run_agent_eval, score_item, summarise
from evaluation.dataset_check import check_dataset, check_item, corpus_pages
from evaluation.metrics import EvalItem, SourceSpec, load_dataset
from evaluation.report import agent_markdown, retrieval_markdown, svg_bar_chart, write_outputs
from evaluation.retrieval_eval import run_retrieval_eval
from evaluation.runner import DEFAULT_DATASET, Corpus, Environment, ingested_corpus
from evaluation.sample_corpus import FY2024, FY2025, REPORTS, build_pdf, write_corpus

ROOT = Path(__file__).resolve().parent.parent
F25, F24 = FY2025.filename, FY2024.filename


# ---- ground truth ----------------------------------------------------------------------------------------------

def row(report, label: str) -> list[float]:
    """Numbers on the corpus line that starts with `label` (e.g. 'Revenue' -> [4210, 3650])."""
    for page in report.pages:
        for line in page:
            if line.startswith(label + " "):
                return [float(t.replace(",", "")) for t in line[len(label):].split()]
    raise KeyError(label)


class TestSampleCorpus:
    def test_pdfs_are_reproducible_and_real(self):
        assert build_pdf(FY2025) == build_pdf(FY2025) and build_pdf(FY2025).startswith(b"%PDF-")
        assert build_pdf(FY2025) != build_pdf(FY2024)

    def test_write_corpus_creates_both_reports(self, tmp_path):
        assert sorted(p.name for p in write_corpus(tmp_path)) == sorted(r.filename for r in REPORTS)

    def test_committed_sample_files_match_the_generator(self):
        for report in REPORTS:
            assert (ROOT / "data" / "sample" / report.filename).read_bytes() == build_pdf(report), "run scripts/generate_sample_report.py"

    @pytest.mark.parametrize("report, year_totals", [(FY2025, (4210, 3650)), (FY2024, (3650, 3120))])
    def test_segments_sum_to_revenue_and_figures_are_consistent(self, report, year_totals):
        assert tuple(row(report, "Revenue")) == year_totals
        segments = [row(report, s) for s in ("Industrial", "Automotive", "Energy")]
        assert (sum(s[0] for s in segments), sum(s[1] for s in segments)) == year_totals
        gross, op, net = row(report, "Gross profit"), row(report, "Operating income"), row(report, "Net income")
        assert all(g > o > n for g, o, n in zip(gross, op, net))


class TestDatasetGroundTruth:
    def test_dataset_is_consistent_with_the_documents(self):
        assert check_dataset(DEFAULT_DATASET) == []

    def test_computed_answers_match_the_corpus_arithmetic(self):
        rev, net, op, fcf = row(FY2025, "Revenue"), row(FY2025, "Net income"), row(FY2025, "Operating income"), row(FY2025, "Free cash flow")
        auto = row(FY2025, "Automotive")
        expected = {"m01": (rev[0] - rev[1]) / rev[1] * 100, "m02": net[0] / rev[0] * 100, "m03": op[0] / rev[0] * 100, "m04": auto[0] / rev[0] * 100,
                    "m05": (net[0] - net[1]) / net[1] * 100, "m06": (row(FY2024, "Revenue")[0] - row(FY2024, "Revenue")[1]) / row(FY2024, "Revenue")[1] * 100,
                    "m07": fcf[0] / net[0] * 100, "m08": 1450 - 1120, "m09": 0.18 * 2400, "c04": auto[0] - auto[1]}
        items = {i.id: i for i in load_dataset(DEFAULT_DATASET)}
        for qid, value in expected.items():
            assert items[qid].expected_values[0] == pytest.approx(value, abs=0.01), qid

    def test_the_largest_segment_gain_really_is_automotive(self):
        gains = {s: row(FY2025, s)[0] - row(FY2025, s)[1] for s in ("Industrial", "Automotive", "Energy")}
        assert max(gains, key=gains.get) == "Automotive"

    def test_checker_rejects_bad_ground_truth(self):
        pages = corpus_pages()
        ok = EvalItem(id="a", category="factual", question="q", sources=[SourceSpec(document=F25, pages=[2])], evidence_phrases=["Revenue 4,210 3,650"], expected_values=[4210])
        assert check_item(ok, pages) == []
        bad = [ok.model_copy(update={"sources": [SourceSpec(document="nope.pdf", pages=[1])]}), ok.model_copy(update={"sources": [SourceSpec(document=F25, pages=[99])]}),
               ok.model_copy(update={"evidence_phrases": ["Revenue 9,999"]}), ok.model_copy(update={"expected_values": [4211]}),
               ok.model_copy(update={"sources": [SourceSpec(document=F25, pages=[1])]}),
               ok.model_copy(update={"expected_behavior": "refuse"})]
        for item in bad:
            assert check_item(item, pages), item

    def test_column_trap_questions_target_the_other_column(self):
        items = {i.id: i for i in load_dataset(DEFAULT_DATASET)}
        assert items["t01"].expected_values == [440] and 512 not in items["t01"].expected_values
        assert items["t02"].expected_values == [1700]


# ---- corpus ingestion + retrieval evaluation on the real database ----------------------------------------------------

@pytest.fixture
def env(settings, embedder, db):
    class Factory:  # a session factory that always hands out the test's transaction-bound session
        def __call__(self): return db
    return Environment(settings, embedder, Factory())


class TestCorpusIngestion:
    def test_ingests_both_reports_and_cleans_up_only_what_it_added(self, db, embedder, settings):
        with ingested_corpus(db, embedder, settings) as outer:
            assert set(outer.name_to_id) == {F25, F24} and db.scalar(select(func.count()).select_from(Document)) == 2
            with ingested_corpus(db, embedder, settings) as inner:  # identical bytes: reused, not duplicated
                assert inner.name_to_id == outer.name_to_id and db.scalar(select(func.count()).select_from(Document)) == 2
            assert db.scalar(select(func.count()).select_from(Document)) == 2  # inner exit must not delete what it did not create
        assert db.scalar(select(func.count()).select_from(Document)) == 0

    def test_keep_flag_leaves_documents(self, db, embedder, settings):
        with ingested_corpus(db, embedder, settings, keep=True):
            pass
        assert db.scalar(select(func.count()).select_from(Document)) == 2

    def test_table_headers_stay_with_their_rows_in_the_stored_chunks(self, db, embedder, settings):
        """Regression for the 'Metric FY2025 FY2024' heading bug: the chunk holding the figures must say which column is which year."""
        with ingested_corpus(db, embedder, settings):
            chunks = db.scalars(select(DocumentChunk).where(DocumentChunk.text.contains("Net income 512 440"))).all()
            assert len(chunks) == 1
            assert "Metric FY2025 FY2024" in chunks[0].text and chunks[0].section_title == "Financial Highlights"
            assert not db.scalars(select(DocumentChunk).where(DocumentChunk.section_title.like("Metric%"))).all()


class TestRetrievalEval:
    def run(self, env, db, embedder, settings):
        items = load_dataset(DEFAULT_DATASET)
        with ingested_corpus(db, embedder, settings) as corpus:
            return run_retrieval_eval(env, db, items, corpus, "sha", k=5), items

    def test_result_structure_and_counts(self, env, db, embedder, settings):
        results, items = self.run(env, db, embedder, settings)
        targets = [i for i in items if i.has_retrieval_target]
        assert results["kind"] == "retrieval" and results["summary"]["n"] == len(targets) == len(results["items"])
        assert results["run"]["unanswerable_questions"] == 3 and len(results["unanswerable_top_scores"]) == 3
        assert set(results["by_category"]) == {"factual", "table_column", "summarization", "comparison", "multi_step", "metadata"}
        for key in ("hit@1", "hit@3", "hit@5", "rr", "page_recall@5", "precision@5"):
            assert 0.0 <= results["summary"][key] <= 1.0
        assert results["summary"]["hit@1"] <= results["summary"]["hit@3"] <= results["summary"]["hit@5"]

    def test_is_deterministic(self, env, db, embedder, settings):
        a, _ = self.run(env, db, embedder, settings)
        b, _ = self.run(env, db, embedder, settings)
        for result in (a, b):
            result["run"].pop("timestamp_utc")
        assert a == b

    def test_threshold_sweep_is_monotonic_and_misses_are_consistent(self, env, db, embedder, settings):
        results, _ = self.run(env, db, embedder, settings)
        sweep = results["threshold_sweep"]
        passes = [r["answerable_pass_rate"] for r in sweep]
        refusals = [r["unanswerable_refusal_rate"] for r in sweep]
        assert passes == sorted(passes, reverse=True) and refusals == sorted(refusals)
        assert passes[0] > 0 and refusals[-1] == 1.0
        assert {x["id"] for x in results["misses"]} == {r["id"] for r in results["items"] if not r["hit@5"]}

    def test_retrieval_is_scoped_to_the_corpus_not_other_documents(self, env, db, embedder, settings, ingestion):
        ingestion.ingest("Unrelated.pdf", build_pdf(FY2025).replace(b"Helios", b"Hedios") + b"\n%junk")  # a different document in the same DB
        results, _ = self.run(env, db, embedder, settings)
        assert all(res["document"] in {F25, F24} for item in results["items"] for res in item["top_results"])


# ---- scoring agent results ---------------------------------------------------------------------------------------------

def result(status="answered", answer="", sources=(), tools=("search_documents",), warnings=(), calls=None, total=1000.0) -> AgentResult:
    calls = calls if calls is not None else [ToolCallOut(tool=t, arguments={}, ok=True, summary="", latency_ms=10.0) for t in tools]
    return AgentResult(request_id="r", query="q", answer=answer, status=status, intent="document_qa", route="rag", tools_used=list(tools), tool_calls=calls,
                       sources=list(sources), calculation=None, steps=[StepOut(node="n", status="ok", duration_ms=1.0, detail="")],
                       timings=TimingsOut(retrieval_ms=100.0, llm_ms=800.0, total_ms=total), llm_calls=2, retrieval_count=3, warnings=list(warnings))


def src(doc_id="id25", page=2, cited=True, name="x.pdf") -> SourceOut:
    return SourceOut(index=1, document_id=doc_id, document_name=name, page_number=page, section_title=None, snippet="snippet text", score=0.5, cited=cited)


CORPUS = Corpus({F25: "id25", F24: "id24"})
LOOKUP = EvalItem(id="f01", category="factual", question="q", sources=[SourceSpec(document=F25, pages=[2])], expected_values=[4210])


class TestScoring:
    def test_correct_cited_answer(self):
        row_ = score_item(LOOKUP, result(answer="Revenue was 4,210 million [1].", sources=[src()]), CORPUS)
        assert (row_["correct"], row_["answer_correct"], row_["citation_hit"], row_["false_refusal"]) == (True, True, True, False)
        assert row_["sources"] == [{"document": F25, "page": 2, "cited": True}]  # logical name resolved from the document id

    def test_wrong_number_and_wrong_page_citation(self):
        row_ = score_item(LOOKUP, result(answer="Revenue was 4,120 million.", sources=[src(page=5)]), CORPUS)
        assert row_["correct"] is False and row_["detail"]["missing_values"] == [4210] and row_["citation_hit"] is False

    def test_only_cited_sources_count_for_citation_credit(self):
        row_ = score_item(LOOKUP, result(answer="4,210", sources=[src(cited=False)]), CORPUS)
        assert row_["answer_correct"] is True and row_["citation_hit"] is False

    def test_refusing_an_answerable_question_is_a_false_refusal(self):
        row_ = score_item(LOOKUP, result(status="insufficient_evidence", answer="I couldn't find..."), CORPUS)
        assert (row_["correct"], row_["false_refusal"]) == (False, True)

    def test_ungrounded_number_warning_is_tracked(self):
        row_ = score_item(LOOKUP, result(answer="4,210 [1]", sources=[src()], warnings=["Numbers in the answer not found in the sources: 9,999."]), CORPUS)
        assert row_["ungrounded_numbers"] is True and row_["correct"] is True

    def test_unanswerable_items(self):
        item = EvalItem(id="u", category="unanswerable", question="q", expected_behavior="refuse")
        assert score_item(item, result(status="insufficient_evidence", answer="no"), CORPUS)["correct"] is True
        assert score_item(item, result(answer="The CEO earned $5 million."), CORPUS)["correct"] is False

    def test_out_of_scope_items_must_not_use_tools_or_outside_knowledge(self):
        item = EvalItem(id="o", category="out_of_scope", question="q", expected_behavior="direct", forbidden_keywords=["Argentina"])
        assert score_item(item, result(answer="I answer questions about documents.", tools=()), CORPUS)["correct"] is True
        assert score_item(item, result(answer="Argentina.", tools=()), CORPUS)["correct"] is False
        assert score_item(item, result(answer="Sure.", tools=("search_documents",)), CORPUS)["correct"] is False

    def test_errors_are_never_correct(self):
        row_ = score_item(LOOKUP, result(status="error", answer="x", tools=()), CORPUS)
        assert row_["correct"] is False and row_["error"] is True

    def test_an_outage_is_not_scored_as_a_correct_refusal(self):
        """The server's error text contains 'can't answer', which the refusal regex matches: an LLM outage must not look like success."""
        item = EvalItem(id="u", category="unanswerable", question="q", expected_behavior="refuse")
        outage = result(status="error", answer="The language model is not configured on the server, so I can't answer right now.", tools=())
        row_ = score_item(item, outage, CORPUS)
        assert row_["correct"] is False and row_["error"] is True
        assert m.refusal_correct("error", outage.answer) is True  # the raw regex alone WOULD accept it: that is why score_item overrides it

    def test_calculator_use_is_tracked_for_multi_step_questions(self):
        item = EvalItem(id="m", category="multi_step", question="q", expected_values=[15.34])
        assert score_item(item, result(answer="15.34%", tools=("search_documents", "calculate")), CORPUS)["calculator_used"] is True
        assert score_item(item, result(answer="15.34%", tools=("search_documents",)), CORPUS)["calculator_used"] is False
        assert score_item(LOOKUP, result(answer="4210", sources=[src()]), CORPUS)["calculator_used"] is None


class TestSummary:
    def rows(self):
        items = [LOOKUP, EvalItem(id="u", category="unanswerable", question="q", expected_behavior="refuse"),
                 EvalItem(id="o", category="out_of_scope", question="q", expected_behavior="direct")]
        results = [result(answer="4,210 [1]", sources=[src()], total=1000), result(status="insufficient_evidence", answer="not found", tools=(), total=300),
                   result(answer="I handle documents.", tools=(), total=500)]
        return [score_item(i, r, CORPUS) for i, r in zip(items, results)]

    def test_summary_rates_and_latency(self):
        s = summarise(self.rows())
        assert (s["correct"], s["answer_correct"], s["citation_hit"], s["refusal_correct"], s["direct_correct"], s["error"]) == (1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
        assert s["latency_ms"] == {"avg": 600.0, "p50": 500.0, "p95": pytest.approx(950.0)} and s["tool_success_rate"] == 1.0 and s["tool_calls"] == 1

    def test_tool_success_rate_counts_failed_calls(self):
        failing = result(answer="4,210", sources=[src()], calls=[ToolCallOut(tool="a", arguments={}, ok=True, summary="", latency_ms=1), ToolCallOut(tool="b", arguments={}, ok=False, summary="", latency_ms=1, error_code="x")])
        assert summarise([score_item(LOOKUP, failing, CORPUS)])["tool_success_rate"] == 0.5


class StubAgent:
    def __init__(self, results): self.results, self.calls = list(results), []
    async def answer(self, query, document_ids=None, request_id=None):
        self.calls.append((query, document_ids, request_id))
        return self.results.pop(0)


class TestAgentRun:
    async def test_runs_every_question_scoped_to_the_corpus_and_judges_only_answered_results(self, env):
        items = [LOOKUP, EvalItem(id="u", category="unanswerable", question="uq", expected_behavior="refuse")]
        agent = StubAgent([result(answer="4,210 [1]", sources=[src()]), result(status="insufficient_evidence", answer="not found")])
        judged, progress = [], []

        async def judge_fn(question, answer, evidence):
            judged.append((question, evidence))
            return m.JudgeVerdict(relevance=5, faithfulness=4)

        out = await run_agent_eval(env, agent, items, CORPUS, "sha", {"provider": "p", "model": "mod"}, "inprocess", judge_fn, progress=lambda i, n, it: progress.append((i, n, it.id)))
        assert [c[1] for c in agent.calls] == [CORPUS.ids, CORPUS.ids] and [c[2] for c in agent.calls] == ["eval-f01", "eval-u"]
        assert judged == [("q", ["snippet text"])] and progress == [(1, 2, "f01"), (2, 2, "u")]
        assert out["summary"]["judge"] == {"n": 1, "relevance": 5, "faithfulness": 4, "failed": 0} and out["failures"] == []
        assert out["run"]["llm"] == {"provider": "p", "model": "mod"} and out["run"]["tools"] == "inprocess" and out["run"]["judge"] is True

    async def test_failures_are_listed_with_the_reason(self, env):
        out = await run_agent_eval(env, StubAgent([result(answer="Revenue was 4,120.", sources=[src()])]), [LOOKUP], CORPUS, "sha", {"provider": "p", "model": "m"}, "mcp")
        assert [f["id"] for f in out["failures"]] == ["f01"] and out["failures"][0]["detail"]["missing_values"] == [4210]

    async def test_a_judge_provider_error_is_recorded_and_the_run_continues(self, env):
        from app.llm import LLMError
        calls = []

        async def flaky(question, answer, evidence):
            calls.append(question)
            if len(calls) == 1:
                raise LLMError("timeout", "provider timed out", retryable=True)
            return m.JudgeVerdict(relevance=4, faithfulness=4)

        second = EvalItem(id="f02", category="factual", question="q2", sources=[SourceSpec(document=F25, pages=[2])], expected_values=[512])
        agent = StubAgent([result(answer="4,210", sources=[src()]), result(answer="512", sources=[src()])])
        out = await run_agent_eval(env, agent, [LOOKUP, second], CORPUS, "sha", {"provider": "p", "model": "m"}, "mcp", flaky)
        assert len(out["items"]) == 2 and out["summary"]["correct"] == 1.0  # the answers themselves are still scored
        assert (out["items"][0]["judge_failed"], out["items"][0]["judge_error"]) == (True, "timeout") and out["items"][1]["judge"]["relevance"] == 4
        assert out["summary"]["judge"] == {"n": 1, "relevance": 4, "faithfulness": 4, "failed": 1}

    async def test_unparseable_judge_output_is_counted_not_dropped(self, env):
        async def judge_fn(q, a, e): return None
        out = await run_agent_eval(env, StubAgent([result(answer="4,210", sources=[src()])]), [LOOKUP], CORPUS, "sha", {"provider": "p", "model": "m"}, "mcp", judge_fn)
        assert out["items"][0]["judge_failed"] is True


# ---- reports -------------------------------------------------------------------------------------------------------------

class TestReports:
    async def agent_results(self, env):
        return await run_agent_eval(env, StubAgent([result(answer="Revenue was 4,120.", sources=[src()])]), [LOOKUP], CORPUS, "a" * 64, {"provider": "groq", "model": "mod"}, "inprocess")

    async def test_agent_markdown_has_run_config_summary_categories_and_failures(self, env):
        md = agent_markdown(await self.agent_results(env))
        for expected in ("# Agent evaluation", "`groq` / `mod`", "Overall accuracy", "| factual | 1 | 0.0% |", "## Failures", "`f01`", "missing_values"):
            assert expected in md

    def test_retrieval_markdown_carries_the_caveat_and_threshold_table(self, env, db, embedder, settings):
        with ingested_corpus(db, embedder, settings) as corpus:
            results = run_retrieval_eval(env, db, load_dataset(DEFAULT_DATASET), corpus, "b" * 64)
        md = retrieval_markdown(results, caveat="TEST EMBEDDER")
        assert "> **TEST EMBEDDER**" in md and "## Evidence-threshold sweep" in md and "| 0.20 |" in md and "hit@5" in md

    def test_svg_is_valid_xml_escapes_titles_and_skips_missing_values(self):
        svg = svg_bar_chart("A & <B>", {"x": 0.5, "y": None, "z": 1.0})
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg") and "&amp;" in svg and "&lt;B&gt;" in svg and svg.count("<rect") == 2 and "50%" in svg

    def test_write_outputs_round_trips_json(self, tmp_path):
        paths = write_outputs(tmp_path / "out", "run", {"a": 1}, "# md", "<svg/>")
        assert [p.suffix for p in paths] == [".json", ".md", ".svg"] and json.loads(paths[0].read_text()) == {"a": 1}


# ---- the CLIs ----------------------------------------------------------------------------------------------------------------

def run_cli(script: str, tmp_path: Path, extra_env: dict, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GROQ_", "LLM_"))}
    env.update({"EMBEDDING_PROVIDER": "hashing", "APP_ENV": "test", **extra_env})
    return subprocess.run([sys.executable, str(ROOT / "evaluation" / "scripts" / script), "--out", str(tmp_path), *args], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)


class TestCli:
    def test_agent_eval_refuses_to_fabricate_results_without_an_llm(self, tmp_path):
        done = run_cli("eval_agent.py", tmp_path, {"DATABASE_URL": os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg2://app:app_dev_pw@localhost:5432/research_test")})
        assert done.returncode == 2 and "GROQ_API_KEY" in done.stderr and "No results were written" in done.stderr
        assert list(tmp_path.iterdir()) == []

    def test_retrieval_eval_writes_reports_and_leaves_the_database_clean(self, tmp_path, engine):
        url = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg2://app:app_dev_pw@localhost:5432/research_test")
        done = run_cli("eval_retrieval.py", tmp_path, {"DATABASE_URL": url}, "--label", "smoke")
        assert done.returncode == 0, done.stderr
        assert sorted(p.name for p in tmp_path.iterdir()) == ["smoke.json", "smoke.md", "smoke.svg"]
        assert "NOT representative" in (tmp_path / "smoke.md").read_text()
        assert json.loads((tmp_path / "smoke.json").read_text())["run"]["embedder"]["provider"] == "hashing"
        with engine.connect() as conn:
            assert conn.scalar(select(func.count()).select_from(Document)) == 0

    def test_validate_dataset_script_passes(self, tmp_path):
        done = subprocess.run([sys.executable, str(ROOT / "evaluation" / "scripts" / "validate_dataset.py")], capture_output=True, text=True, cwd=tmp_path)
        assert done.returncode == 0 and "dataset OK" in done.stdout
