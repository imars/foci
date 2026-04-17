"""Tests for chip completion auto-transition (focus_015 increment 4)."""
import threading
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    yield ss_mod.SessionStore()
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


# --- store-level: reverse ref plumbing ---

def test_parent_chip_ref_roundtrip(fresh_store):
    parent = fresh_store.create(title="parent")
    chip = fresh_store.add_chip(parent["id"], "t", "x", "p")
    spawned = fresh_store.create(title="chip: t")
    assert fresh_store.set_parent_chip_ref(
        spawned["id"], parent["id"], chip["id"]) is True
    ref = fresh_store.get_parent_chip_ref(spawned["id"])
    assert ref == {"session_id": parent["id"], "chip_id": chip["id"]}


def test_get_parent_chip_ref_missing_session_is_none(fresh_store):
    assert fresh_store.get_parent_chip_ref("no-such") is None


def test_get_parent_chip_ref_unset_session_is_none(fresh_store):
    s = fresh_store.create()
    assert fresh_store.get_parent_chip_ref(s["id"]) is None


# --- runtime_wrapper: task_complete transitions ---

def _build_wrapper_with_ctx(session_id: str, monkeypatch):
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus
    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()
    ctx = TaskContext(bus=MagicMock(spec=TaskEventBus),
                      task_id="t1", session_id=session_id)
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx


def test_task_complete_on_spawned_marks_chip_completed(fresh_store, monkeypatch):
    parent = fresh_store.create()
    chip = fresh_store.add_chip(parent["id"], "t", "x", "p")
    spawned = fresh_store.create(title=f"chip: {chip['title']}")
    fresh_store.accept_chip(parent["id"], chip["id"],
                              branch="claude/chip-x", new_session_id=spawned["id"],
                              worktree_path="/tmp/wt")
    fresh_store.set_parent_chip_ref(spawned["id"], parent["id"], chip["id"])

    rt, _ctx = _build_wrapper_with_ctx(spawned["id"], monkeypatch)
    # Patch the sessionstore-side import path the wrapper uses internally.
    import src.memory.session_store as ss_mod
    monkeypatch.setattr(ss_mod, "get_session_store",
                         lambda: fresh_store)

    rt._maybe_transition_parent_chip(spawned["id"], {"success": True})

    chip_after = next(c for c in fresh_store.list_chips(parent["id"])
                       if c["id"] == chip["id"])
    assert chip_after["status"] == "completed"


def test_task_complete_on_spawned_with_failure_marks_chip_failed(
        fresh_store, monkeypatch):
    parent = fresh_store.create()
    chip = fresh_store.add_chip(parent["id"], "t", "x", "p")
    spawned = fresh_store.create()
    fresh_store.accept_chip(parent["id"], chip["id"],
                              branch="claude/chip-y", new_session_id=spawned["id"],
                              worktree_path="/tmp/wt2")
    fresh_store.set_parent_chip_ref(spawned["id"], parent["id"], chip["id"])

    rt, _ctx = _build_wrapper_with_ctx(spawned["id"], monkeypatch)
    import src.memory.session_store as ss_mod
    monkeypatch.setattr(ss_mod, "get_session_store", lambda: fresh_store)

    rt._maybe_transition_parent_chip(spawned["id"], {"success": False})

    chip_after = next(c for c in fresh_store.list_chips(parent["id"])
                       if c["id"] == chip["id"])
    assert chip_after["status"] == "failed"


def test_task_complete_on_plain_session_is_noop(fresh_store, monkeypatch):
    """A session without a parent_chip_ref must be left untouched."""
    plain = fresh_store.create()
    rt, _ = _build_wrapper_with_ctx(plain["id"], monkeypatch)
    import src.memory.session_store as ss_mod
    monkeypatch.setattr(ss_mod, "get_session_store", lambda: fresh_store)
    # Should not raise, should not touch anything.
    rt._maybe_transition_parent_chip(plain["id"], {"success": True})


def test_task_complete_without_session_id_is_noop(monkeypatch):
    rt, _ = _build_wrapper_with_ctx(None, monkeypatch)
    # No session_id on ctx — helper should noop before any store lookup.
    rt._maybe_transition_parent_chip(None, {"success": True})
