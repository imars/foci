"""Multi-page todo seeding + transitions (per_concept_sub_projects §7 M1).

Mirrors the single-pipeline ``test_pipeline_todos.py`` for the
multi-page checklist shape. The orchestrator seeds one todo per page +
one for the composition step, then transitions each as its sub-project
run fires.
"""
from unittest.mock import MagicMock

import pytest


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


def _statuses(store, session_id):
    return {
        t["content"]: t["status"]
        for t in store.list_todos(session_id)
    }


def _todo_events(bus):
    return [
        call.args[0] for call in bus.emit.call_args_list
        if getattr(call.args[0], "event_type", "") == "todo_state_change"
    ]


def _manifest(pages=("home", "about", "contact"), app="portfolio"):
    from src.skills.multi_page import MultiPageManifest, PageSpec
    return MultiPageManifest(
        app_slug=app,
        pages=[PageSpec(slug=p) for p in pages],
        raw_prompt=(
            f"build a {len(pages)}-page {app} site at out/{app}/ with "
            + ", ".join(pages)
        ),
    )


def test_seed_multi_page_todos_writes_one_per_page_plus_composition(
    fresh_store, monkeypatch
):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    manifest = _manifest()
    rt._seed_multi_page_todos(ctx, manifest)

    todos = fresh_store.list_todos(session["id"])
    contents = [t["content"] for t in todos]
    assert contents == [
        "Build the home page",
        "Build the about page",
        "Build the contact page",
        "Compose the landing page + shared shell",
    ]
    assert all(t["status"] == "pending" for t in todos)
    assert all(t["owner"] == "planner" for t in todos)


def test_seed_multi_page_todos_emits_observation_event(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])

    manifest = _manifest(pages=("alpha", "beta"))
    rt._seed_multi_page_todos(ctx, manifest)

    events = _todo_events(bus)
    assert len(events) == 1
    md = events[0].metadata
    assert md["before"] == []
    assert len(md["after"]) == 3  # 2 pages + composition


def test_seed_multi_page_todos_without_session_is_noop(fresh_store, monkeypatch):
    rt, ctx, bus = _build_runtime(monkeypatch, session_id=None)
    manifest = _manifest()
    rt._seed_multi_page_todos(ctx, manifest)
    assert _todo_events(bus) == []


def test_transition_page_to_in_progress(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())
    bus.emit.reset_mock()

    rt._transition_multi_page_todo(ctx, "home", "in_progress")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Build the home page"] == "in_progress"
    assert statuses["Build the about page"] == "pending"
    assert statuses["Compose the landing page + shared shell"] == "pending"


def test_transition_composition_uses_composition_content(
    fresh_store, monkeypatch
):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())

    rt._transition_multi_page_todo(ctx, "composition", "in_progress")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Compose the landing page + shared shell"] == "in_progress"


def test_transition_invariant_coerces_prior_in_progress(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())

    rt._transition_multi_page_todo(ctx, "home", "in_progress")
    # Skip home done → jump to about in_progress. The invariant
    # helper must coerce home → done so only one is in_progress.
    rt._transition_multi_page_todo(ctx, "about", "in_progress")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Build the home page"] == "done"
    assert statuses["Build the about page"] == "in_progress"


def test_transition_completed_canonicalizes_to_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())

    rt._transition_multi_page_todo(ctx, "home", "completed")

    statuses = _statuses(fresh_store, session["id"])
    assert statuses["Build the home page"] == "done"


def test_full_sequence_leaves_all_done(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())

    for slug in ("home", "about", "contact", "composition"):
        rt._transition_multi_page_todo(ctx, slug, "in_progress")
        rt._transition_multi_page_todo(ctx, slug, "done")

    statuses = [
        t["status"] for t in fresh_store.list_todos(session["id"])
    ]
    assert statuses == ["done", "done", "done", "done"]


def test_transition_unknown_slug_is_noop(fresh_store, monkeypatch):
    session = fresh_store.create()
    rt, ctx, bus = _build_runtime(monkeypatch, session["id"])
    rt._seed_multi_page_todos(ctx, _manifest())
    bus.emit.reset_mock()

    rt._transition_multi_page_todo(ctx, "does-not-exist", "in_progress")

    statuses = [
        t["status"] for t in fresh_store.list_todos(session["id"])
    ]
    assert statuses == ["pending", "pending", "pending", "pending"]
    assert _todo_events(bus) == []
