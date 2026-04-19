"""Tests for the pipeline todo seed + phase transitions.

per_concept_sub_projects.md §6.5 item 3 — Claude-Code-style todos.
Covers the L1 seed (planner dispatch) and the L2 phase transitions
keyed on agent name, exercised without booting the full PARuntime.
"""
from unittest.mock import MagicMock

import pytest


# --- shared fixtures -------------------------------------------------------

@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod

    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    yield store
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


def _build_runtime(monkeypatch, session_id):
    """Build an EventEmittingRuntime without the full PARuntime bootstrap."""
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()

    import threading
    rt._thread_task_id = threading.local()
    rt._task_contexts = {}
    rt._ctx_lock = threading.Lock()

    bus = MagicMock(spec=TaskEventBus)
    ctx = TaskContext(bus=bus, task_id="t1", session_id=session_id)
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx, bus


def _todo_events(bus):
    """Collect todo_state_change events emitted to the bus."""
    return [
        call.args[0] for call in bus.emit.call_args_list
        if getattr(call.args[0], "event_type", "") == "todo_state_change"
    ]


def _statuses(store, session_id):
    return {
        t["content"]: t["status"]
        for t in store.list_todos(session_id)
    }


# --- L1 seed ---------------------------------------------------------------

def test_seed_pipeline_todos_writes_three_agent_todos(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    rt._seed_pipeline_todos(ctx)

    todos = fresh_store.list_todos(session["id"])
    assert [t["content"] for t in todos] == [
        "Run the architect",
        "Run the coder",
        "Run the tester",
    ]
    assert all(t["status"] == "pending" for t in todos)
    assert all(t["owner"] == "planner" for t in todos)
    assert [t["active_form"] for t in todos] == [
        "Running the architect",
        "Running the coder",
        "Running the tester",
    ]


def test_seed_pipeline_todos_emits_observation_event(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    rt._seed_pipeline_todos(ctx)

    events = _todo_events(bus)
    assert len(events) == 1
    ev = events[0]
    assert ev.agent == "planner"
    assert ev.metadata["session_id"] == session["id"]
    assert ev.metadata["owner"] == "planner"
    assert ev.metadata["before"] == []
    assert len(ev.metadata["after"]) == 3


def test_todo_state_change_persists_to_event_log(fresh_store, monkeypatch):
    """Regression guard — the SSE bus emit alone wasn't enough: the
    observation-log spec requires todo_state_change to land in the
    session's synchronous event_log too, or reload / mining loses it."""
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "architect", "in_progress")

    logged = [
        e for e in ctx.event_log
        if e["event_type"] == "todo_state_change"
    ]
    assert len(logged) == 2  # one seed + one transition
    # Each payload must carry the full diff for observation-log miners.
    for e in logged:
        md = e["metadata"]
        assert "before" in md
        assert "after" in md
        assert md["session_id"] == session["id"]


def test_seed_pipeline_todos_without_session_is_noop(fresh_store, monkeypatch):
    rt, ctx, bus = _build_runtime(monkeypatch, session_id=None)
    rt._seed_pipeline_todos(ctx)
    assert _todo_events(bus) == []


# --- _transition_todo semantics -------------------------------------------

def test_transition_architect_to_in_progress(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    bus.emit.reset_mock()

    rt._transition_todo(ctx, "architect", "in_progress")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Run the architect"] == "in_progress"
    assert statuses["Run the coder"] == "pending"
    assert statuses["Run the tester"] == "pending"
    assert len(_todo_events(bus)) == 1


def test_transition_invariant_coerces_prior_in_progress(fresh_store, monkeypatch):
    """If a prior agent's in_progress leaked through, a new in_progress
    advance coerces it to done — belt-and-braces guard for the
    at-most-one invariant."""
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "architect", "in_progress")

    # Skip the architect-done close and jump to coder in_progress.
    rt._transition_todo(ctx, "coder", "in_progress")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Run the architect"] == "done"
    assert statuses["Run the coder"] == "in_progress"


def test_full_sequence_leaves_all_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "architect", "in_progress")
    rt._transition_todo(ctx, "architect", "done")
    rt._transition_todo(ctx, "coder", "in_progress")
    rt._transition_todo(ctx, "coder", "done")
    rt._transition_todo(ctx, "tester", "in_progress")
    rt._transition_todo(ctx, "tester", "done")

    statuses = [t["status"] for t in fresh_store.list_todos(session["id"])]
    assert statuses == ["done", "done", "done"]


def test_tester_fail_then_coder_retry_keeps_invariant(fresh_store, monkeypatch):
    """Tester fail → coder retry re-opens the coder todo; tester re-open
    on its next turn re-opens the tester todo. At no point are two
    todos simultaneously in_progress."""
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)

    def assert_one_in_progress():
        ips = [
            t for t in fresh_store.list_todos(session["id"])
            if t["status"] == "in_progress"
        ]
        assert len(ips) <= 1, f"invariant violated: {ips}"

    rt._transition_todo(ctx, "architect", "in_progress")
    assert_one_in_progress()
    rt._transition_todo(ctx, "architect", "done")
    rt._transition_todo(ctx, "coder", "in_progress")
    assert_one_in_progress()
    rt._transition_todo(ctx, "coder", "done")
    rt._transition_todo(ctx, "tester", "in_progress")
    assert_one_in_progress()
    rt._transition_todo(ctx, "tester", "done")  # fail verdict, still closes
    rt._transition_todo(ctx, "coder", "in_progress")  # retry
    assert_one_in_progress()
    rt._transition_todo(ctx, "coder", "done")
    rt._transition_todo(ctx, "tester", "in_progress")
    assert_one_in_progress()
    rt._transition_todo(ctx, "tester", "done")

    statuses = [t["status"] for t in fresh_store.list_todos(session["id"])]
    assert statuses == ["done", "done", "done"]


def test_transition_on_empty_todos_is_noop(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._transition_todo(ctx, "architect", "in_progress")

    assert fresh_store.list_todos(session["id"]) == []
    assert _todo_events(bus) == []


def test_transition_unknown_agent_is_noop(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    bus.emit.reset_mock()

    rt._transition_todo(ctx, "does-not-exist", "in_progress")

    statuses = [t["status"] for t in fresh_store.list_todos(session["id"])]
    assert statuses == ["pending", "pending", "pending"]
    assert _todo_events(bus) == []


def test_transition_completed_alias_canonicalizes_to_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)

    rt._transition_todo(ctx, "architect", "completed")

    arch = next(
        t for t in fresh_store.list_todos(session["id"])
        if t["content"] == "Run the architect"
    )
    assert arch["status"] == "done"


# --- Node-override wiring (L2 hooks) --------------------------------------

def test_architect_node_flips_architect_todo(fresh_store, monkeypatch):
    """architect_node: Run the architect goes in_progress → done."""
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)

    from langchain_core.messages import AIMessage
    from src.api.runtime_wrapper import PARuntime
    monkeypatch.setattr(
        PARuntime, "architect_node",
        lambda self, state: {
            "messages": [AIMessage(content="ok")],
            "build_steps": [],
            "architect_artifact": None,
        },
    )
    monkeypatch.setattr(rt, "_check_cancelled", lambda state: False)
    monkeypatch.setattr(rt, "_maybe_enforce_plan_approval", lambda s, r: None)

    rt.architect_node({"messages": []})

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Run the architect"] == "done"
    assert statuses["Run the coder"] == "pending"
    assert statuses["Run the tester"] == "pending"


def test_coder_node_flips_coder_todo(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    # architect already closed
    rt._transition_todo(ctx, "architect", "done")

    from langchain_core.messages import AIMessage
    from src.api.runtime_wrapper import PARuntime
    monkeypatch.setattr(
        PARuntime, "coder_node",
        lambda self, state: {
            "messages": [AIMessage(content="coded")],
            "output_version": state.get("output_version", 0),
        },
    )
    monkeypatch.setattr(rt, "_check_cancelled", lambda state: False)

    rt.coder_node({"messages": [], "output_version": 0})

    statuses = _statuses(fresh_store, session["id"])
    # coder_node opens and closes the coder todo in one turn.
    assert statuses["Run the coder"] == "done"
    assert statuses["Run the tester"] == "pending"


def test_tester_node_flips_tester_todo_on_pass(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "architect", "done")
    rt._transition_todo(ctx, "coder", "done")

    from langchain_core.messages import AIMessage
    from src.api.runtime_wrapper import PARuntime
    monkeypatch.setattr(
        PARuntime, "tester_node",
        lambda self, state: {
            "messages": [AIMessage(content="VALIDATION PASSED")],
            "success": True,
            "next_role": "END",
        },
    )
    monkeypatch.setattr(rt, "_check_cancelled", lambda state: False)

    rt.tester_node({"messages": []})

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Run the tester"] == "done"


def test_tester_node_fail_also_closes_tester_todo(fresh_store, monkeypatch):
    """A failing tester still finished its turn → todo closes. The
    orchestrator re-opens it on the retry via coder_node → tester_node."""
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "architect", "done")
    rt._transition_todo(ctx, "coder", "done")

    from langchain_core.messages import AIMessage
    from src.api.runtime_wrapper import PARuntime
    monkeypatch.setattr(
        PARuntime, "tester_node",
        lambda self, state: {
            "messages": [AIMessage(content="validation failed")],
            "success": False,
            "next_role": "coder",
        },
    )
    monkeypatch.setattr(rt, "_check_cancelled", lambda state: False)
    monkeypatch.setattr(rt, "_emit_agent_error", lambda *a, **k: None)

    rt.tester_node({"messages": []})

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Run the tester"] == "done"
