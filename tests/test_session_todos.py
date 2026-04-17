"""Tests for per-session todo store (focus_011 increment 2)."""
import pytest
from unittest.mock import patch


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    """A SessionStore that persists to a temp directory (no global pollution)."""
    from src.memory import session_store as ss_mod
    from src.skills.file_skill import get_file_skill

    monkeypatch.setattr(
        "src.config.slate.slate_data_dir", lambda: tmp_path
    )
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    assert str(store._data_dir) == str(tmp_path)
    yield store
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


def test_todos_empty_for_new_session(fresh_store):
    session = fresh_store.create(title="test")
    assert fresh_store.list_todos(session["id"]) == []


def test_todos_missing_session_returns_none(fresh_store):
    assert fresh_store.list_todos("nonexistent") is None


def test_add_todo_roundtrip(fresh_store):
    session = fresh_store.create()
    todo = fresh_store.add_todo(session["id"], "Ship it")
    assert todo is not None
    assert todo["text"] == "Ship it"
    assert todo["status"] == "pending"
    assert "id" in todo and len(todo["id"]) >= 4

    listed = fresh_store.list_todos(session["id"])
    assert len(listed) == 1
    assert listed[0]["id"] == todo["id"]


def test_add_todo_rejects_empty_text(fresh_store):
    session = fresh_store.create()
    assert fresh_store.add_todo(session["id"], "") is None
    assert fresh_store.add_todo(session["id"], "   ") is None
    assert fresh_store.list_todos(session["id"]) == []


def test_add_todo_defaults_invalid_status_to_pending(fresh_store):
    session = fresh_store.create()
    todo = fresh_store.add_todo(session["id"], "x", status="bogus")
    assert todo["status"] == "pending"


def test_update_todo_status_and_text(fresh_store):
    session = fresh_store.create()
    todo = fresh_store.add_todo(session["id"], "original")

    updated = fresh_store.update_todo(
        session["id"], todo["id"], text="renamed", status="in_progress"
    )
    assert updated["text"] == "renamed"
    assert updated["status"] == "in_progress"
    assert updated["updated_at"] >= todo["updated_at"]

    done = fresh_store.update_todo(session["id"], todo["id"], status="done")
    assert done["status"] == "done"


def test_update_todo_ignores_unknown_status(fresh_store):
    session = fresh_store.create()
    todo = fresh_store.add_todo(session["id"], "x")
    updated = fresh_store.update_todo(session["id"], todo["id"], status="zzz")
    assert updated["status"] == "pending"


def test_update_missing_todo_returns_none(fresh_store):
    session = fresh_store.create()
    assert fresh_store.update_todo(session["id"], "no-such", status="done") is None


def test_delete_todo(fresh_store):
    session = fresh_store.create()
    a = fresh_store.add_todo(session["id"], "a")
    b = fresh_store.add_todo(session["id"], "b")

    assert fresh_store.delete_todo(session["id"], a["id"]) is True
    remaining = fresh_store.list_todos(session["id"])
    assert [t["id"] for t in remaining] == [b["id"]]

    # deleting again is a no-op false
    assert fresh_store.delete_todo(session["id"], a["id"]) is False


def test_todos_persist_across_store_reload(fresh_store, tmp_path):
    session = fresh_store.create()
    fresh_store.add_todo(session["id"], "survives reload")

    # Simulate process restart: reset singleton, re-instantiate on same dir.
    from src.memory import session_store as ss_mod
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    reloaded = ss_mod.SessionStore()
    todos = reloaded.list_todos(session["id"])
    assert len(todos) == 1
    assert todos[0]["text"] == "survives reload"
