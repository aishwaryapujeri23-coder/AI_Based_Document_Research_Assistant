"""The LangGraph workflow.

START -> analyze_query -> plan_tools -+-> execute_tools -> assess_evidence -+-> generate_answer -> attach_sources -> END
                                      |                                    +-> plan_calculation -> verify_values -+-> execute_calculation -> generate_answer ...
                                      |                                    |        ^__________(retry once)_______|
                                      |                                    +-> insufficient_answer -> END
                                      +-> plan_calculation (calculation-only question)
                                      +-> direct_answer -> END (not about documents)
Any node that sets state['error'] routes to fail_answer.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents import nodes
from app.agents.state import AgentState


def route_after_analysis(state: AgentState) -> str:
    return "fail_answer" if state.get("error") else "plan_tools"


def route_after_plan(state: AgentState) -> str:
    if state.get("error"):
        return "fail_answer"
    if state.get("plan"):
        return "execute_tools"
    return "plan_calculation" if state["analysis"].needs_calculation else "direct_answer"


def route_after_execute(state: AgentState) -> str:
    return "fail_answer" if state.get("error") else "assess_evidence"


def route_after_assessment(state: AgentState) -> str:
    if state.get("error"):
        return "fail_answer"
    if not state["assessment"].sufficient:
        return "insufficient_answer"
    return "plan_calculation" if state["analysis"].needs_calculation else "generate_answer"


def route_after_calc_plan(state: AgentState) -> str:
    return "fail_answer" if state.get("error") else "verify_values"


def route_after_verification(state: AgentState) -> str:
    if state.get("error"):
        return "fail_answer"
    if state.get("calc_ready"):
        return "execute_calculation"
    return "plan_calculation" if state.get("calc_attempts", 0) < nodes.MAX_CALC_ATTEMPTS else "insufficient_answer"


def route_after_calculation(state: AgentState) -> str:
    if state.get("error"):
        return "fail_answer"
    return "generate_answer" if state["calculation"].ok else "insufficient_answer"


def route_after_answer(state: AgentState) -> str:
    return "fail_answer" if state.get("error") else "attach_sources"


def build_graph() -> CompiledStateGraph:
    g = StateGraph(AgentState)
    for name, fn in {
        "analyze_query": nodes.analyze_query, "plan_tools": nodes.plan_tools, "execute_tools": nodes.execute_tools,
        "assess_evidence": nodes.assess_evidence_node, "plan_calculation": nodes.plan_calculation,
        "verify_values": nodes.verify_values_node, "execute_calculation": nodes.execute_calculation,
        "generate_answer": nodes.generate_answer, "attach_sources": nodes.attach_sources, "direct_answer": nodes.direct_answer,
        "insufficient_answer": nodes.insufficient_answer, "fail_answer": nodes.fail_answer,
    }.items():
        g.add_node(name, fn)

    g.add_edge(START, "analyze_query")
    g.add_conditional_edges("analyze_query", route_after_analysis, ["plan_tools", "fail_answer"])
    g.add_conditional_edges("plan_tools", route_after_plan, ["execute_tools", "plan_calculation", "direct_answer", "fail_answer"])
    g.add_conditional_edges("execute_tools", route_after_execute, ["assess_evidence", "fail_answer"])
    g.add_conditional_edges("assess_evidence", route_after_assessment, ["generate_answer", "plan_calculation", "insufficient_answer", "fail_answer"])
    g.add_conditional_edges("plan_calculation", route_after_calc_plan, ["verify_values", "fail_answer"])
    g.add_conditional_edges("verify_values", route_after_verification, ["execute_calculation", "plan_calculation", "insufficient_answer", "fail_answer"])
    g.add_conditional_edges("execute_calculation", route_after_calculation, ["generate_answer", "insufficient_answer", "fail_answer"])
    g.add_conditional_edges("generate_answer", route_after_answer, ["attach_sources", "fail_answer"])
    for terminal in ("attach_sources", "direct_answer", "insufficient_answer", "fail_answer"):
        g.add_edge(terminal, END)
    return g.compile()
