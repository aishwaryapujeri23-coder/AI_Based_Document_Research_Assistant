"""The graph's conditional edges, tested as pure functions of state."""

import pytest

from app.agents import graph as g
from app.agents.schemas import AssessmentReport, CalculationRecord, Intent, QueryAnalysis, ToolStep


def state(**kw):
    analysis = QueryAnalysis(intent=kw.pop("intent", Intent.document_qa), needs_calculation=kw.pop("calc", False))
    return {"analysis": analysis, **kw}


STEP = [ToolStep(tool="search_documents")]


@pytest.mark.parametrize("router, st, expected", [
    # any error short-circuits to the failure node, from every stage
    (g.route_after_analysis, {"error": "timeout"}, "fail_answer"),
    (g.route_after_plan, state(plan=STEP, error="x"), "fail_answer"),
    (g.route_after_execute, {"error": "tool_failure"}, "fail_answer"),
    (g.route_after_assessment, state(error="x", assessment=AssessmentReport(True, "ok")), "fail_answer"),
    (g.route_after_calc_plan, {"error": "x"}, "fail_answer"),
    (g.route_after_verification, {"error": "x"}, "fail_answer"),
    (g.route_after_calculation, state(error="x"), "fail_answer"),
    (g.route_after_answer, {"error": "x"}, "fail_answer"),
    # happy paths
    (g.route_after_analysis, {}, "plan_tools"),
    (g.route_after_execute, {}, "assess_evidence"),
    (g.route_after_answer, {}, "attach_sources"),
    # planning decides between retrieval, calculation-only and direct answer
    (g.route_after_plan, state(plan=STEP), "execute_tools"),
    (g.route_after_plan, state(plan=STEP, calc=True), "execute_tools"),
    (g.route_after_plan, state(plan=[], calc=True), "plan_calculation"),
    (g.route_after_plan, state(plan=[], intent=Intent.out_of_scope), "direct_answer"),
    # evidence assessment: refuse, calculate, or answer
    (g.route_after_assessment, state(assessment=AssessmentReport(False, "low_relevance")), "insufficient_answer"),
    (g.route_after_assessment, state(assessment=AssessmentReport(False, "no_results"), calc=True), "insufficient_answer"),
    (g.route_after_assessment, state(assessment=AssessmentReport(True, "ok"), calc=True), "plan_calculation"),
    (g.route_after_assessment, state(assessment=AssessmentReport(True, "ok")), "generate_answer"),
    # calculation planning always gets verified
    (g.route_after_calc_plan, {}, "verify_values"),
    # verification: execute, retry once, then give up
    (g.route_after_verification, {"calc_ready": True, "calc_attempts": 1}, "execute_calculation"),
    (g.route_after_verification, {"calc_ready": False, "calc_attempts": 1}, "plan_calculation"),
    (g.route_after_verification, {"calc_ready": False, "calc_attempts": 2}, "insufficient_answer"),
    # calculation result: answer or explain
    (g.route_after_calculation, state(calculation=CalculationRecord("t", "1+1", [], ok=True)), "generate_answer"),
    (g.route_after_calculation, state(calculation=CalculationRecord("t", "1/0", [], ok=False)), "insufficient_answer"),
])
def test_route(router, st, expected):
    assert router(st) == expected


def test_every_router_target_is_a_real_node_and_graph_is_fully_connected():
    graph = g.build_graph().get_graph()
    nodes = set(graph.nodes)
    edges = {(e.source, e.target) for e in graph.edges}
    assert {"analyze_query", "plan_tools", "execute_tools", "assess_evidence", "plan_calculation", "verify_values", "execute_calculation",
            "generate_answer", "attach_sources", "direct_answer", "insufficient_answer", "fail_answer"} <= nodes
    assert ("__start__", "analyze_query") in edges
    terminals = {"attach_sources", "direct_answer", "insufficient_answer", "fail_answer"}
    assert {s for s, t in edges if t == "__end__"} == terminals
    reachable, queue = {"__start__"}, ["__start__"]
    while queue:
        current = queue.pop(0)
        for source, target in edges:
            if source == current and target not in reachable:
                reachable.add(target)
                queue.append(target)
    assert nodes - reachable == set(), f"unreachable nodes: {nodes - reachable}"
