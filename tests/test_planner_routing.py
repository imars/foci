# tests/test_planner_routing.py
"""Planner routing: parser honors LLM's ASSIGNED_ROLE across the full
role set, and the runtime_nodes.planner_node preserves that decision
except for a narrow set of invariants.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _make_planner(chain_output: str):
    from src.agents.planner import PlannerAgent

    p = PlannerAgent.__new__(PlannerAgent)
    p.use_mock = False
    p.llm = MagicMock()
    p.chain = MagicMock()
    p.chain.invoke = MagicMock(return_value=chain_output)
    p.consecutive_routing = 0
    return p


@pytest.mark.parametrize(
    "role",
    ["planner", "researcher", "architect", "analyst", "coder", "tester", "executor", "end"],
)
def test_planner_parses_all_valid_roles(role):
    resp = f"NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: {role}\nNEXT_FOCUS_ID: abc"
    p = _make_planner(resp)
    _, next_role = p.plan({"messages": []}, {})
    assert next_role == role


def test_planner_role_parsing_is_tolerant_of_punctuation_and_case():
    resp = "NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: Analyst.\nNEXT_FOCUS_ID: abc"
    p = _make_planner(resp)
    _, next_role = p.plan({"messages": []}, {})
    assert next_role == "analyst"


def test_planner_falls_back_to_coder_when_role_missing():
    resp = "NEXT_STEP: x\nREASON: y\nNEXT_FOCUS_ID: abc"
    p = _make_planner(resp)
    _, next_role = p.plan({"messages": []}, {})
    assert next_role == "coder"


def test_planner_falls_back_to_coder_for_unknown_role():
    resp = "NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: wizard\nNEXT_FOCUS_ID: abc"
    p = _make_planner(resp)
    _, next_role = p.plan({"messages": []}, {})
    assert next_role == "coder"


def test_planner_reasoning_keywords_do_not_override_role():
    # Previously, a REASON mentioning 'research' or 'architect' would flip
    # the next_role via keyword scanning. The planner must now ignore those.
    resp = (
        "NEXT_STEP: run diagnostics\n"
        "REASON: need to research system health and architecture\n"
        "ASSIGNED_ROLE: analyst\n"
        "NEXT_FOCUS_ID: abc"
    )
    p = _make_planner(resp)
    _, next_role = p.plan({"messages": []}, {})
    assert next_role == "analyst"


def test_runtime_node_preserves_planner_role():
    from src.runtime.runtime_nodes import planner_node

    resp = "NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: analyst\nNEXT_FOCUS_ID: abc"
    runtime = MagicMock()
    runtime.planner.plan = MagicMock(return_value=(resp, "analyst"))
    runtime._update_llm_stats = MagicMock(return_value={})

    state = {"focus_manifest": {}, "architect_calls": 0, "coder_runs": 0}
    out = planner_node(runtime, state)
    assert out["next_role"] == "analyst"


def test_runtime_node_forces_coder_when_architect_just_ran():
    from src.runtime.runtime_nodes import planner_node

    resp = "NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: tester\nNEXT_FOCUS_ID: abc"
    runtime = MagicMock()
    runtime.planner.plan = MagicMock(return_value=(resp, "tester"))
    runtime._update_llm_stats = MagicMock(return_value={})

    state = {"focus_manifest": {}, "architect_calls": 1, "coder_runs": 0}
    out = planner_node(runtime, state)
    assert out["next_role"] == "coder"


def test_runtime_node_blocks_end_without_success():
    from src.runtime.runtime_nodes import planner_node

    resp = "NEXT_STEP: done\nREASON: y\nASSIGNED_ROLE: end\nNEXT_FOCUS_ID: abc"
    runtime = MagicMock()
    runtime.planner.plan = MagicMock(return_value=(resp, "end"))
    runtime._update_llm_stats = MagicMock(return_value={})

    state = {"focus_manifest": {}, "architect_calls": 0, "coder_runs": 0, "success": False}
    out = planner_node(runtime, state)
    assert out["next_role"] == "coder"


def test_runtime_node_allows_end_with_success():
    from src.runtime.runtime_nodes import planner_node

    resp = "NEXT_STEP: done\nREASON: y\nASSIGNED_ROLE: end\nNEXT_FOCUS_ID: abc"
    runtime = MagicMock()
    runtime.planner.plan = MagicMock(return_value=(resp, "end"))
    runtime._update_llm_stats = MagicMock(return_value={})

    state = {"focus_manifest": {}, "architect_calls": 0, "coder_runs": 0, "success": True}
    out = planner_node(runtime, state)
    assert out["next_role"] == "end"


# ──────────────────────────────────────────────────────────────────────────
# pa_runtime.PARuntime.planner_node — the LIVE planner the pipeline uses.
# Must delegate routing to PlannerAgent.plan() instead of the old heuristic.
# ──────────────────────────────────────────────────────────────────────────

def _make_pa_runtime_stub(plan_return, use_mock=False):
    """Build a minimal PARuntime-like stub that exercises planner_node only."""
    from src.runtime import pa_runtime as _pa
    from src.types.agent_state import AgentState  # noqa: F401 — import-time check

    stub = MagicMock()
    stub.planner = MagicMock()
    stub.planner.use_mock = use_mock
    stub.planner.plan = MagicMock(return_value=plan_return)
    stub.vector_memory = MagicMock()
    stub._update_llm_stats = MagicMock(return_value={})
    stub._is_complex_query = MagicMock(return_value=False)
    stub._carry_preferences = lambda state, update: update
    # Unbound-method trick: call the real planner_node with our stub as self.
    return _pa.PARuntime.planner_node.__get__(stub)


def test_pa_runtime_planner_delegates_to_planner_agent():
    from langchain_core.messages import HumanMessage

    resp = "NEXT_STEP: analyse\nREASON: health\nASSIGNED_ROLE: analyst\nNEXT_FOCUS_ID: abc"
    planner_node = _make_pa_runtime_stub((resp, "analyst"))

    state = {
        "messages": [HumanMessage(content="how are my engines doing?")],
        "focus_manifest": {},
        "architect_calls": 0,
        "coder_runs": 0,
        "cycles": 0,
    }
    out = planner_node(state)
    assert out["next_role"] == "analyst"


def test_pa_runtime_planner_honors_tester_route():
    from langchain_core.messages import HumanMessage

    resp = "NEXT_STEP: validate\nREASON: coder ran\nASSIGNED_ROLE: tester\nNEXT_FOCUS_ID: abc"
    planner_node = _make_pa_runtime_stub((resp, "tester"))

    state = {
        "messages": [HumanMessage(content="please validate the file")],
        "focus_manifest": {},
        "architect_calls": 0,
        "coder_runs": 1,
        "cycles": 0,
    }
    out = planner_node(state)
    assert out["next_role"] == "tester"


def test_pa_runtime_planner_falls_back_to_heuristic_in_mock_mode():
    """When PlannerAgent is in mock mode (no LLM), fall back to the old
    heuristic so CI without credentials still works."""
    from langchain_core.messages import HumanMessage

    planner_node = _make_pa_runtime_stub(("unused", "unused"), use_mock=True)

    state = {
        "messages": [HumanMessage(content="hi")],
        "focus_manifest": {},
        "architect_calls": 0,
        "coder_runs": 0,
        "cycles": 0,
    }
    out = planner_node(state)
    # default_after_planner is "coder" per pa_runtime.yaml
    assert out["next_role"] == "coder"
    assert "Hybrid ChromaDB routing applied" in out["messages"][0].content


def test_pa_runtime_planner_forces_coder_after_architect():
    from langchain_core.messages import HumanMessage

    resp = "NEXT_STEP: x\nREASON: y\nASSIGNED_ROLE: tester\nNEXT_FOCUS_ID: abc"
    planner_node = _make_pa_runtime_stub((resp, "tester"))

    state = {
        "messages": [HumanMessage(content="build it")],
        "focus_manifest": {},
        "architect_calls": 1,
        "coder_runs": 0,
        "cycles": 0,
    }
    out = planner_node(state)
    assert out["next_role"] == "coder"
