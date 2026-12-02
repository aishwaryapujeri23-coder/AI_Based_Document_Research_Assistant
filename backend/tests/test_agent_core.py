import uuid

import pytest

from app.agents.evidence import assess_evidence, evidence_from_tool, merge_evidence
from app.agents.planning import validate_plan
from app.agents.schemas import CalculationPlan, Evidence, ExtractedValue, Intent, QueryAnalysis, ToolStep
from app.agents.verification import (build_expression, extract_citations, extract_numbers, ungrounded_numbers, verify_values)
from app.core.config import Settings

SETTINGS = Settings(agent_max_steps=3, agent_top_k=6, agent_top_k_max=10)
DOC_A, DOC_B = str(uuid.uuid4()), str(uuid.uuid4())

SCHEMAS = {
    "search_documents": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 500}, "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
        "document_ids": {"anyOf": [{"type": "array", "items": {"type": "string", "format": "uuid"}}, {"type": "null"}]}}},
    "get_document_metadata": {"type": "object", "properties": {"document_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}}},
    "query_document_database": {"type": "object", "required": ["query_name"], "properties": {
        "query_name": {"enum": ["list_documents", "document_stats", "find_sections", "chunks_on_page", "search_text"]},
        "document_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "keyword": {"anyOf": [{"type": "string"}, {"type": "null"}]}}},
    "calculate": {"type": "object", "required": ["expression"], "properties": {"expression": {"type": "string"}}},
}


def analysis(intent=Intent.document_qa, steps=(), calc=False):
    return QueryAnalysis(intent=intent, steps=list(steps), needs_calculation=calc)


def plan(steps, scope=(), intent=Intent.document_qa, query="What were the risks?", schemas=SCHEMAS):
    return validate_plan(analysis(intent, steps), query, schemas, list(scope), SETTINGS)


class TestPlanValidation:
    def test_valid_search_step_passes_through(self):
        result = plan([ToolStep(tool="search_documents", arguments={"query": "supply chain risk", "top_k": 4})])
        assert [(s.tool, s.arguments) for s in result.steps] == [("search_documents", {"query": "supply chain risk", "top_k": 4})]
        assert result.warnings == []

    @pytest.mark.parametrize("tool", ["calculate", "delete_documents", "os.system", "", "SEARCH_DOCUMENTS"])
    def test_disallowed_or_unknown_tools_are_dropped_and_default_search_used(self, tool):
        result = plan([ToolStep(tool=tool, arguments={"query": "x"})])
        assert [s.tool for s in result.steps] == ["search_documents"]
        assert any("not an allowed" in w for w in result.warnings) and any("default" in w for w in result.warnings)

    def test_allowed_tool_missing_from_server_is_dropped(self):
        schemas = {k: v for k, v in SCHEMAS.items() if k != "get_document_metadata"}
        result = plan([ToolStep(tool="get_document_metadata")], intent=Intent.out_of_scope, schemas=schemas)
        assert result.steps == [] and any("not available" in w for w in result.warnings)

    def test_top_k_is_clamped_and_bad_types_do_not_crash(self):
        assert plan([ToolStep(tool="search_documents", arguments={"query": "q", "top_k": 500})]).steps[0].arguments["top_k"] == 10
        assert plan([ToolStep(tool="search_documents", arguments={"query": "q", "top_k": 0})]).steps[0].arguments["top_k"] == 1
        assert plan([ToolStep(tool="search_documents", arguments={"query": "q", "top_k": "lots"})]).steps[0].arguments["top_k"] == 6

    def test_missing_query_falls_back_to_the_users_question(self):
        assert plan([ToolStep(tool="search_documents")], query="Original question?").steps[0].arguments["query"] == "Original question?"

    def test_model_supplied_document_ids_and_min_score_are_ignored(self):
        args = {"query": "q", "document_ids": [str(uuid.uuid4())], "min_score": 0.99}
        step = plan([ToolStep(tool="search_documents", arguments=args)]).steps[0]
        assert "document_ids" not in step.arguments and "min_score" not in step.arguments

    def test_request_scope_is_forced_onto_searches(self):
        step = plan([ToolStep(tool="search_documents", arguments={"query": "q", "document_ids": [DOC_B]})], scope=[DOC_A]).steps[0]
        assert step.arguments["document_ids"] == [DOC_A]

    def test_single_document_scope_is_injected_into_database_and_metadata_tools(self):
        steps = plan([ToolStep(tool="query_document_database", arguments={"query_name": "search_text", "keyword": "x", "document_id": DOC_B}),
                      ToolStep(tool="get_document_metadata")], scope=[DOC_A]).steps
        assert [s.arguments["document_id"] for s in steps] == [DOC_A, DOC_A]

    def test_hallucinated_document_id_is_removed_without_scope(self):
        step = plan([ToolStep(tool="get_document_metadata", arguments={"document_id": "the annual report"})], intent=Intent.metadata).steps[0]
        assert "document_id" not in step.arguments

    def test_schema_violations_are_dropped(self):
        result = plan([ToolStep(tool="query_document_database", arguments={"query_name": "DROP TABLE documents"})])
        assert any("failed validation" in w for w in result.warnings)
        assert [s.tool for s in result.steps] == ["search_documents"]  # default fallback

    def test_step_limit_and_deduplication(self):
        steps = [ToolStep(tool="search_documents", arguments={"query": f"q{i}"}) for i in range(6)]
        steps.insert(1, ToolStep(tool="search_documents", arguments={"query": "q0"}))
        result = plan(steps)
        assert [s.arguments["query"] for s in result.steps] == ["q0", "q1", "q2"]
        assert any("limit" in w for w in result.warnings)

    def test_out_of_scope_and_pure_calculation_get_no_default_retrieval(self):
        assert plan([], intent=Intent.out_of_scope).steps == []
        assert plan([], intent=Intent.calculation).steps == []

    def test_metadata_intent_defaults_to_metadata_tool(self):
        assert [s.tool for s in plan([], intent=Intent.metadata).steps] == ["get_document_metadata"]


class TestEvidenceNormalisation:
    def test_search_results_become_passages_with_scores(self):
        data = {"results": [{"chunk_id": "c1", "document_id": DOC_A, "document_name": "r.pdf", "page_number": 3, "section_title": "Risk Factors",
                             "chunk_index": 2, "text": "Supply chain risk.", "score": 0.61}]}
        (e,) = evidence_from_tool("search_documents", {}, data)
        assert (e.kind, e.document_name, e.page_number, e.section_title, e.score, e.chunk_id) == ("passage", "r.pdf", 3, "Risk Factors", 0.61, "c1")

    def test_exact_text_matches_have_no_score_and_count_as_strong(self):
        data = {"query_name": "search_text", "matches": [{"document": "r.pdf", "document_id": DOC_A, "page_number": 2, "section_title": "Financial Results", "snippet": "Revenue 4,210 3,650"}]}
        (e,) = evidence_from_tool("query_document_database", {}, data)
        assert e.score is None and e.page_number == 2
        report, kept = assess_evidence([e], min_score=0.9, max_items=5)
        assert report.sufficient and kept == [e]

    def test_find_sections_and_detail_metadata_become_metadata_evidence(self):
        (s,) = evidence_from_tool("query_document_database", {}, {"query_name": "find_sections", "sections": [
            {"document": "r.pdf", "section_title": "Risk Factors", "first_page": 3, "last_page": 4}]})
        assert s.kind == "metadata" and "pages 3-4" in s.text and s.page_number == 3
        (d,) = evidence_from_tool("get_document_metadata", {}, {"document_id": DOC_A, "filename": "r.pdf", "page_count": 9, "title": "T", "author": None,
                                                                "sections": [{"title": "Outlook", "first_page": 8, "last_page": 8}]})
        assert "Section 'Outlook' is on page 8." in d.text

    def test_unknown_tool_or_empty_result_yields_nothing(self):
        assert evidence_from_tool("mystery", {}, {"results": [1]}) == []
        assert evidence_from_tool("search_documents", {}, {"results": []}) == []

    def test_merge_dedupes_and_orders_best_first(self):
        a = Evidence("passage", "r.pdf", "same text", page_number=1, score=0.3)
        b = Evidence("passage", "r.pdf", "same text", page_number=1, score=0.5)
        c = Evidence("passage", "r.pdf", "other", page_number=2, score=0.4)
        assert [(e.text, e.score) for e in merge_evidence([a, c, b])] == [("same text", 0.5), ("other", 0.4)]


class TestAssessment:
    def ev(self, score, page=1):
        return Evidence("passage", "r.pdf", f"t{page}{score}", page_number=page, score=score)

    def test_strong_evidence_is_kept_indexed_and_capped(self):
        report, kept = assess_evidence([self.ev(0.9, 1), self.ev(0.5, 2), self.ev(0.1, 3), self.ev(0.4, 4)], min_score=0.3, max_items=2)
        assert report.sufficient and [e.index for e in kept] == [1, 2] and [e.page_number for e in kept] == [1, 2]
        assert report.dropped_count == 2 and report.best_score == 0.9

    def test_only_weak_matches_is_insufficient_but_reports_best_score(self):
        report, kept = assess_evidence([self.ev(0.1), self.ev(0.15, 2)], min_score=0.3, max_items=5)
        assert (report.sufficient, report.reason, report.best_score, kept) == (False, "low_relevance", 0.15, [])

    def test_nothing_retrieved_is_insufficient(self):
        report, _ = assess_evidence([], min_score=0.3, max_items=5)
        assert (report.sufficient, report.reason) == (False, "no_results")


def calc_plan(values, expression):
    return CalculationPlan(values=[ExtractedValue(**v) for v in values], expression=expression)


EVIDENCE = [Evidence("passage", "r.pdf", "Metric 2025 2024\nRevenue 4,210 3,650\nNet income 512 440", page_number=2, index=1)]
V25 = dict(name="revenue_2025", value=4210, source=1, quote="Revenue 4,210 3,650")
V24 = dict(name="revenue_2024", value=3650, source=1, quote="Revenue 4,210 3,650")


class TestNumberExtraction:
    @pytest.mark.parametrize("text, expected", [("Revenue 4,210 3,650", [4210, 3650]), ("(512) and 12.5%", [512, 12.5]), ("$1,234.56.", [1234.56]),
                                                ("in 2025, up 3.", [2025, 3]), ("none here", [])])
    def test_extract(self, text, expected):
        assert extract_numbers(text) == expected


class TestValueVerification:
    def test_correct_values_pass(self):
        assert verify_values(calc_plan([V25, V24], "({revenue_2025}-{revenue_2024})/{revenue_2024}*100"), EVIDENCE, "growth?") == []

    def test_quote_is_matched_ignoring_case_and_whitespace(self):
        v = dict(V25, quote="REVENUE   4,210\n3,650")
        assert verify_values(calc_plan([v], "{revenue_2025}"), EVIDENCE, "q") == []

    def test_hallucinated_number_with_real_quote_is_rejected(self):
        problems = verify_values(calc_plan([dict(V25, value=4120)], "{revenue_2025}"), EVIDENCE, "q")
        assert problems and "does not appear in its quote" in problems[0]

    def test_fabricated_quote_is_rejected(self):
        problems = verify_values(calc_plan([dict(V25, quote="Revenue 9,999")], "{revenue_2025}"), EVIDENCE, "q")
        assert problems and "not found verbatim" in problems[0]

    def test_nonexistent_source_and_duplicate_names_are_rejected(self):
        assert "source 7 does not exist" in verify_values(calc_plan([dict(V25, source=7)], "{revenue_2025}"), EVIDENCE, "q")[0]
        assert any("more than once" in p for p in verify_values(calc_plan([V25, dict(V24, name="revenue_2025")], "{revenue_2025}"), EVIDENCE, "q"))

    def test_values_may_come_from_the_question_itself(self):
        v = dict(name="base", value=2400, source=0, quote="15% of 2400")
        assert verify_values(calc_plan([v], "{base}*15/100"), [], "What is 15% of 2400?") == []
        assert verify_values(calc_plan([dict(v, value=2500)], "{base}"), [], "What is 15% of 2400?")

    def test_value_names_must_be_snake_case(self):
        with pytest.raises(ValueError):
            ExtractedValue(name="Revenue 2025", value=1, source=1, quote="x")


class TestExpressionBuilding:
    def build(self, expression, values=(V25, V24), query="q"):
        return build_expression(calc_plan(list(values), expression), query)

    def test_placeholders_are_replaced_with_verified_numbers(self):
        assert self.build("({revenue_2025}-{revenue_2024})/{revenue_2024}*100") == ("(4210-3650)/3650*100", [])

    def test_negative_and_decimal_values_are_formatted_safely(self):
        v = [dict(name="loss", value=-12.5, source=0, quote="-12.5"), dict(name="small", value=0.0000001, source=0, quote="0.0000001")]
        expr, problems = self.build("{loss}*{small}", v)
        assert problems == [] and expr == "(-12.5)*0.0000001"

    def test_unknown_placeholder_is_rejected(self):
        assert "no such value" in self.build("{revenue_2023}*2")[1][0]

    @pytest.mark.parametrize("expression", ["{revenue_2025", "{revenue_2025}}", "{ {revenue_2025} }"])
    def test_unbalanced_braces_rejected(self, expression):
        assert self.build(expression)[0] is None

    def test_raw_document_figures_in_the_template_are_rejected(self):
        expr, problems = self.build("{revenue_2025} - 3650")
        assert expr is None and "literal 3650" in problems[0]

    def test_small_constants_and_numbers_from_the_question_are_allowed(self):
        assert self.build("{revenue_2025}/{revenue_2024}*100")[1] == []
        assert self.build("{revenue_2025} * 1.15", query="assume 1.15 growth")[1] == []


class TestCitations:
    def test_valid_citations_are_collected_in_order(self):
        text, cited, invalid = extract_citations("Risk A [2]. Risk B [1][2].", 3)
        assert (text, cited, invalid) == ("Risk A [2]. Risk B [1][2].", [2, 1], [])

    def test_invented_citation_numbers_are_stripped(self):
        text, cited, invalid = extract_citations("Revenue grew [1] and shrank [9] [0].", 2)
        assert cited == [1] and invalid == [9, 0] and "[9]" not in text and "[0]" not in text

    def test_no_citations(self):
        assert extract_citations("Plain answer.", 2) == ("Plain answer.", [], [])


class TestNumericGrounding:
    SOURCES = ["Revenue 4,210 3,650", "Net income 512 440. Offices in 12 countries."]

    def test_supported_numbers_are_not_flagged(self):
        assert ungrounded_numbers("Revenue was 4,210 million in 2025 [1], up from 3,650.", self.SOURCES + ["2025"], []) == []

    def test_invented_number_is_flagged(self):
        assert ungrounded_numbers("Revenue was 4,500 million [1].", self.SOURCES, []) == ["4,500"]

    def test_calculation_results_match_at_any_rounding(self):
        for text in ("Growth was 15.34%.", "Growth was about 15.3%.", "Growth was 15%.", "Growth was 15.342466%."):
            assert ungrounded_numbers(text, self.SOURCES, [15.342465753424658]) == [], text

    def test_small_integers_citation_markers_and_list_numbers_are_ignored(self):
        assert ungrounded_numbers("1. First risk [1]\n2. Second risk [2] over 3 years.", [], []) == []

    def test_wrong_calculation_result_is_flagged(self):
        assert ungrounded_numbers("Growth was 25.3%.", self.SOURCES, [15.342465753424658]) == ["25.3"]
