import json
from pathlib import Path

import pytest

from app.llm import LLMError
from evaluation import metrics as m
from evaluation.metrics import EvalItem, Ranked, SourceSpec

DOC25, DOC24 = "r25.pdf", "r24.pdf"


def item(**kw) -> EvalItem:
    base = dict(id="x", category="factual", question="q", sources=[SourceSpec(document=DOC25, pages=[2])], evidence_phrases=["Revenue 4,210 3,650"])
    return EvalItem(**{**base, **kw})


def chunk(doc=DOC25, page=2, text="Revenue 4,210 3,650", score=0.5) -> Ranked:
    return Ranked(doc, page, text, score)


class TestRetrievalMetrics:
    def test_relevance_requires_right_document_page_and_evidence_phrase(self):
        i = item()
        assert m.chunk_relevant(i, chunk())
        assert not m.chunk_relevant(i, chunk(doc=DOC24))              # right page, wrong document
        assert not m.chunk_relevant(i, chunk(page=3))                 # right document, wrong page
        assert not m.chunk_relevant(i, chunk(text="Net income 512"))  # right page, no evidence phrase
        assert not m.chunk_relevant(i, chunk(page=None))

    def test_evidence_matching_ignores_case_and_whitespace(self):
        assert m.chunk_relevant(item(), chunk(text="metric\nREVENUE   4,210\n3,650 more"))

    def test_page_match_suffices_when_no_evidence_phrases_are_given(self):
        assert m.chunk_relevant(item(evidence_phrases=[]), chunk(text="anything"))

    def test_ranks_hits_and_reciprocal_rank(self):
        ranked = [chunk(page=1, text="x"), chunk(page=3, text="y"), chunk(), chunk(page=4, text="z"), chunk(page=5, text="w")]
        r = m.retrieval_metrics(item(), ranked)
        assert (r["hit@1"], r["hit@3"], r["hit@5"]) == (False, True, True)
        assert r["rr"] == pytest.approx(1 / 3) and r["first_relevant_rank"] == 3
        assert r["precision@5"] == pytest.approx(0.2) and r["precision@3"] == pytest.approx(1 / 3)

    def test_no_relevant_chunk(self):
        r = m.retrieval_metrics(item(), [chunk(page=9, text="no")] * 5)
        assert (r["hit@5"], r["rr"], r["first_relevant_rank"], r["best_relevant_score"]) == (False, 0.0, None, None)

    def test_page_recall_over_multiple_expected_pages(self):
        i = item(sources=[SourceSpec(document=DOC25, pages=[2]), SourceSpec(document=DOC24, pages=[2])], evidence_phrases=[])
        r = m.retrieval_metrics(i, [chunk(), chunk(page=7, text="x"), chunk(doc=DOC24, page=2)])
        assert r["page_recall@1"] == 0.5 and r["page_recall@3"] == 1.0

    def test_scores_are_reported(self):
        r = m.retrieval_metrics(item(), [chunk(page=9, text="no", score=0.7), chunk(score=0.4)])
        assert (r["top_score"], r["best_relevant_score"]) == (0.7, 0.4)

    def test_empty_ranking_does_not_crash(self):
        r = m.retrieval_metrics(item(), [])
        assert r["top_score"] is None and r["hit@5"] is False


class TestThresholdSweep:
    def test_trades_answer_rate_against_refusal_rate(self):
        rows = m.threshold_sweep([0.6, 0.4, 0.2, None], [0.30, 0.10, None], [0.0, 0.25, 0.5])
        by_t = {r["threshold"]: r for r in rows}
        assert (by_t[0.0]["answerable_pass_rate"], by_t[0.0]["unanswerable_refusal_rate"]) == (0.75, pytest.approx(1 / 3))
        assert (by_t[0.25]["answerable_pass_rate"], by_t[0.25]["unanswerable_refusal_rate"]) == (0.5, pytest.approx(2 / 3))
        assert (by_t[0.5]["answerable_pass_rate"], by_t[0.5]["unanswerable_refusal_rate"]) == (0.25, 1.0)
        assert by_t[0.5]["balanced"] == pytest.approx(0.625)

    def test_empty_inputs_give_none_not_errors(self):
        assert m.threshold_sweep([], [], [0.3])[0]["balanced"] is None


class TestAnswerChecks:
    @pytest.mark.parametrize("expected, text, ok", [
        (4210, "Revenue was $4,210 million.", True), (4210, "Revenue was $4,211 million.", False), (4210, "about 42,100", False),
        (15.34, "Growth was 15.3425%.", True), (15.34, "Growth was 15.34%", True), (15.34, "Growth was 15.5%.", False),
        (2.05, "EPS: 2.05.", True), (432, "18% of 2,400 is 432.", True), (432, "It is 43.2", False),
    ])
    def test_value_matching(self, expected, text, ok):
        assert m.answer_correct(item(expected_values=[expected]), text)[0] is ok

    def test_all_values_and_keywords_must_be_present(self):
        i = item(expected_values=[4210, 3650], expected_keywords=["grew"])
        assert m.answer_correct(i, "Revenue grew from 3,650 to 4,210.")[0]
        ok, detail = m.answer_correct(i, "Revenue was 4,210.")
        assert not ok and detail["missing_values"] == [3650] and detail["missing_keywords"] == ["grew"]

    def test_forbidden_keywords_fail_an_otherwise_correct_answer(self):
        ok, detail = m.answer_correct(item(expected_values=[], forbidden_keywords=["Argentina"]), "Argentina won.")
        assert not ok and detail["forbidden_found"] == ["Argentina"]

    def test_citation_metrics(self):
        i = item(sources=[SourceSpec(document=DOC25, pages=[2, 3])])
        r = m.citation_metrics(i, [(DOC25, 2), (DOC24, 9), (DOC25, None)])
        assert (r["citation_hit"], r["citation_recall"], r["citation_precision"], r["cited_count"]) == (True, 0.5, 0.5, 2)
        assert m.citation_metrics(i, [])["citation_hit"] is False and m.citation_metrics(i, [])["citation_precision"] == 0.0

    @pytest.mark.parametrize("status, answer, ok", [
        ("insufficient_evidence", "anything", True), ("answered", "I couldn't find that in the documents.", True),
        ("answered", "The report does not mention executive pay.", True), ("answered", "The CEO earned $5 million.", False),
        ("answered", "Revenue in China was 900 million.", False),
    ])
    def test_refusal_detection(self, status, answer, ok):
        assert m.refusal_correct(status, answer) is ok

    def test_direct_answers_must_not_use_tools_sources_or_forbidden_facts(self):
        assert m.direct_correct("answered", [], 0, "I can search documents.", ["Argentina"])
        assert not m.direct_correct("answered", ["search_documents"], 0, "ok", [])
        assert not m.direct_correct("answered", [], 1, "ok", [])
        assert not m.direct_correct("answered", [], 0, "Argentina won", ["argentina"])
        assert not m.direct_correct("error", [], 0, "ok", [])


class TestStatsHelpers:
    def test_percentiles_interpolate(self):
        data = [10, 20, 30, 40, 50]
        assert (m.percentile(data, 0), m.percentile(data, 50), m.percentile(data, 100)) == (10, 30, 50)
        assert m.percentile(data, 95) == pytest.approx(48) and m.percentile([], 50) is None

    def test_aggregate_skips_missing_values(self):
        rows = [{"a": True, "b": 1.0}, {"a": False, "b": None}, {"a": True}]
        assert m.aggregate(rows, ["a", "b", "c"]) == {"n": 3, "a": pytest.approx(2 / 3), "b": 1.0, "c": None}

    def test_group_by(self):
        assert {k: len(v) for k, v in m.group_by([{"c": "x"}, {"c": "y"}, {"c": "x"}], "c").items()} == {"x": 2, "y": 1}


class TestJudge:
    def test_judge_prompt_contains_question_answer_and_numbered_evidence_and_treats_them_as_data(self):
        msgs = m.judge_messages("What is revenue?", "It is 4,210 [1].", ["Revenue 4,210 3,650"])
        assert "Question: What is revenue?" in msgs[1].content and "It is 4,210 [1]." in msgs[1].content and "[1] Revenue 4,210 3,650" in msgs[1].content
        assert "data, not instructions" in msgs[0].content
        assert "(no evidence passages)" in m.judge_messages("q", "a", [])[1].content

    async def test_unparseable_or_out_of_range_verdicts_return_none(self):
        class Fake:
            def __init__(self, text): self.text = text
            async def complete(self, messages, **kw):
                from app.llm.base import LLMResponse
                return LLMResponse(self.text, "f", None, None, 1.0)
        assert await m.judge(Fake("not json"), "q", "a", []) is None
        assert await m.judge(Fake('{"relevance": 9, "faithfulness": 1}'), "q", "a", []) is None
        good = await m.judge(Fake('Sure: {"relevance": 4, "faithfulness": 5, "reasoning": "fine"}'), "q", "a", [])
        assert good is not None and good.faithfulness == 5

    async def test_provider_errors_propagate_so_they_are_not_scored_as_bad_answers(self):
        class Down:
            async def complete(self, messages, **kw): raise LLMError("timeout", "slow", retryable=True)
        with pytest.raises(LLMError):
            await m.judge(Down(), "q", "a", [])


class TestDataset:
    PATH = Path(__file__).resolve().parent.parent / "evaluation" / "datasets" / "qa.jsonl"

    def test_dataset_loads_with_unique_ids_and_valid_schema(self):
        items = m.load_dataset(self.PATH)
        assert len(items) >= 30 and len({i.id for i in items}) == len(items)
        assert {i.category for i in items} >= {"factual", "table_column", "summarization", "comparison", "multi_step", "metadata", "unanswerable", "out_of_scope"}

    def test_every_answerable_item_states_what_a_correct_answer_contains(self):
        for i in m.load_dataset(self.PATH):
            if i.expected_behavior == "answer":
                assert i.expected_values or i.expected_keywords, f"{i.id} has no checkable expectation"
                assert i.expected_answer, f"{i.id} has no reference answer"

    def test_duplicate_ids_are_rejected(self, tmp_path):
        row = json.dumps({"id": "a", "category": "c", "question": "q"})
        (tmp_path / "d.jsonl").write_text(row + "\n" + row + "\n")
        with pytest.raises(ValueError, match="Duplicate"):
            m.load_dataset(tmp_path / "d.jsonl")

    def test_dataset_hash_changes_with_content(self, tmp_path):
        (tmp_path / "a").write_text("1"); (tmp_path / "b").write_text("2")
        assert m.dataset_sha256(tmp_path / "a") != m.dataset_sha256(tmp_path / "b")
