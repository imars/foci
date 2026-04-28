"""Routing tests for the Developer agent's pipeline integration.

We bypass the heavy PARuntime.__init__ (LLM provider, vector store, etc.)
with PARuntime.__new__ and stub the bits the developer_node touches.
"""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from src.agents.developer import BackendCalledProcessError
from src.runtime.pa_runtime import PARuntime


@pytest.fixture
def runtime():
    """Bare PARuntime with the minimum surface developer_node touches."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6
    return rt


# ── _route_next accepts "developer" ─────────────────────────────────────────


def test_route_next_accepts_developer(runtime):
    assert runtime._route_next({"next_role": "developer", "cycles": 0}) == "developer"


def test_route_next_case_insensitive_developer(runtime):
    assert runtime._route_next({"next_role": "DEVELOPER", "cycles": 0}) == "developer"


def test_route_next_unknown_role_falls_to_end(runtime):
    assert runtime._route_next({"next_role": "carpenter", "cycles": 0}) == END


def test_route_next_max_cycles_overrides_developer(runtime):
    assert runtime._route_next({"next_role": "developer", "cycles": 6}) == END


# ── developer_node behavior ─────────────────────────────────────────────────


def test_developer_node_passes_latest_message_to_invoke(runtime):
    runtime.developer.invoke.return_value = "developer reply"
    state = {
        "messages": [
            HumanMessage(content="old"),
            HumanMessage(content="please add a route"),
        ],
        "task_slug": "router-fix",
    }
    result = runtime.developer_node(state)

    runtime.developer.invoke.assert_called_once_with(
        "please add a route", task_slug="router-fix"
    )
    assert result["next_role"] == "planner"
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].content == "developer reply"
    assert result["developer_runs"] == 1


def test_developer_node_forwards_missing_task_slug_as_none(runtime):
    """When state has no task_slug, invoke() is called with task_slug=None
    so the persistence layer routes it to _no_task/."""
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [HumanMessage(content="hi")]}
    runtime.developer_node(state)
    runtime.developer.invoke.assert_called_once_with("hi", task_slug=None)


def test_developer_node_falls_back_to_focus_manifest_when_no_messages(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [], "focus_manifest": "build a thing"}
    runtime.developer_node(state)
    runtime.developer.invoke.assert_called_once_with(
        "build a thing", task_slug=None
    )


def test_developer_node_increments_run_counter(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [HumanMessage(content="hi")], "developer_runs": 4}
    result = runtime.developer_node(state)
    assert result["developer_runs"] == 5


def test_developer_node_catches_developer_error(runtime):
    runtime.developer.invoke.side_effect = BackendCalledProcessError(
        binary="claude",
        returncode=2,
        stderr="bad flag",
        stdout="",
    )
    state = {"messages": [HumanMessage(content="hi")]}
    result = runtime.developer_node(state)

    # Doesn't crash; returns a readable message and routes back to planner.
    assert result["next_role"] == "planner"
    assert "Developer agent failed" in result["messages"][0].content
    assert "bad flag" in result["messages"][0].content


def test_developer_node_routes_back_to_planner(runtime):
    """Even on success, MVP routing always hands back to planner so the
    planner can decide what's next. (Autonomous next_role parsing is a
    later iteration.)"""
    runtime.developer.invoke.return_value = "done"
    state = {"messages": [HumanMessage(content="hi")]}
    result = runtime.developer_node(state)
    assert result["next_role"] == "planner"
