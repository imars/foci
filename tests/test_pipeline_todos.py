"""Tests for the pipeline todo seed + phase transitions.

per_concept_sub_projects.md §6.5 item 3 — Claude-Code-style todos.
Covers the L1 seed (planner dispatch) and the L2 phase transitions
(plan/build/verify), exercised without booting the full PARuntime.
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


# --- L1 seed ---------------------------------------------------------------

def test_seed_pipeline_todos_writes_plan_build_verify(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    rt._seed_pipeline_todos(ctx)

    todos = fresh_store.list_todos(session["id"])
    assert [t["content"] for t in todos] == [
        "Plan the build",
        "Build the output",
        "Verify the output",
    ]
    assert all(t["status"] == "pending" for t in todos)
    assert all(t["owner"] == "planner" for t in todos)
    assert [t["active_form"] for t in todos] == [
        "Planning the build",
        "Building the output",
        "Verifying the output",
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


def test_seed_pipeline_todos_without_session_is_noop(fresh_store, monkeypatch):
    rt, ctx, bus = _build_runtime(monkeypatch, session_id=None)
    rt._seed_pipeline_todos(ctx)
    # No crash; no emit.
    assert _todo_events(bus) == []


# --- L2 transitions --------------------------------------------------------

def test_transition_plan_to_in_progress(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    bus.emit.reset_mock()

    rt._transition_todo(ctx, "plan", "in_progress")

    todos = fresh_store.list_todos(session["id"])
    statuses = {t["content"]: t["status"] for t in todos}
    assert statuses["Plan the build"] == "in_progress"
    assert statuses["Build the output"] == "pending"
    assert statuses["Verify the output"] == "pending"
    # Emitted exactly one observation event.
    assert len(_todo_events(bus)) == 1


def test_transition_advances_and_closes_previous_phase(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "plan", "in_progress")

    # Moving to build in_progress must close plan → done automatically.
    rt._transition_todo(ctx, "build", "in_progress")

    statuses = {
        t["content"]: t["status"]
        for t in fresh_store.list_todos(session["id"])
    }
    assert statuses["Plan the build"] == "done"
    assert statuses["Build the output"] == "in_progress"
    assert statuses["Verify the output"] == "pending"


def test_transition_verify_completed_marks_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    rt._transition_todo(ctx, "plan", "in_progress")
    rt._transition_todo(ctx, "plan", "done")
    rt._transition_todo(ctx, "build", "in_progress")
    rt._transition_todo(ctx, "build", "done")
    rt._transition_todo(ctx, "verify", "in_progress")
    rt._transition_todo(ctx, "verify", "done")

    statuses = [
        t["status"] for t in fresh_store.list_todos(session["id"])
    ]
    # All three phases should be closed.
    assert statuses == ["done", "done", "done"]


def test_transition_on_empty_todos_is_noop(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    # Never seeded.
    rt._transition_todo(ctx, "plan", "in_progress")

    assert fresh_store.list_todos(session["id"]) == []
    assert _todo_events(bus) == []


def test_transition_unknown_phase_is_noop(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)
    bus.emit.reset_mock()

    rt._transition_todo(ctx, "does-not-exist", "in_progress")

    statuses = [
        t["status"] for t in fresh_store.list_todos(session["id"])
    ]
    assert statuses == ["pending", "pending", "pending"]
    assert _todo_events(bus) == []


def test_transition_completed_alias_canonicalizes_to_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_pipeline_todos(ctx)

    rt._transition_todo(ctx, "plan", "completed")

    plan = next(
        t for t in fresh_store.list_todos(session["id"])
        if t["content"] == "Plan the build"
    )
    assert plan["status"] == "done"
