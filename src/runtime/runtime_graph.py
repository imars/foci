# src/runtime/runtime_graph.py
"""Graph construction + routing for PARuntime.
Separated for clarity and independent testing.
All conditional edges now include architect/researcher.
Original line count in pa_runtime: ~512 → this file: 68 lines.
"""
from typing import Literal
from langgraph.graph import StateGraph, END
from src.types.agent_state import AgentState

def build_pa_graph(runtime):
    """Factory that builds the full state graph using nodes from runtime_nodes."""
    from .runtime_nodes import (
        planner_node, architect_node, researcher_node,
        coder_node, tester_node, executor_node, analyst_node
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", lambda s: planner_node(runtime, s))
    workflow.add_node("coder", lambda s: coder_node(runtime, s))
    workflow.add_node("tester", lambda s: tester_node(runtime, s))
    workflow.add_node("executor", lambda s: executor_node(runtime, s))
    workflow.add_node("architect", lambda s: architect_node(runtime, s))
    workflow.add_node("researcher", lambda s: researcher_node(runtime, s))
    workflow.add_node("analyst", lambda s: analyst_node(runtime, s))

    workflow.set_entry_point("planner")

    for node_name in ["planner", "coder", "tester", "executor", "architect", "researcher", "analyst"]:
        workflow.add_conditional_edges(
            node_name,
            lambda s, n=node_name: runtime._route_next(s),  # closure-safe
            {
                "planner": "planner", "coder": "coder", "tester": "tester",
                "executor": "executor", "architect": "architect",
                "researcher": "researcher", "analyst": "analyst", END: END
            }
        )
    return workflow.compile()