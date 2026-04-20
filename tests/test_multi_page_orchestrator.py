"""Multi-page orchestrator fan-out (per_concept_sub_projects §7 M1).

Exercises ``EventEmittingRuntime._run_multi_page_inline`` end-to-end
without booting the real PARuntime/LangGraph/LLM stack. The runtime's
``add_task`` and ``run`` methods are stubbed; the orchestrator's
contract is:

1. Seeds N+1 todos (one per page + composition) and transitions each
   as its sub-project run fires.
2. Calls ``add_task`` once per page + once for composition with
   ``pin_task_slug`` / ``pin_sub_project`` / ``pin_target_filename``
   set correctly.
3. Emits BUILD_OUTCOME observations with ``sub_project`` populated
   (one per page + one for composition).
4. Fires composition AFTER all page runs complete.
5. Returns a summary dict with per-sub-project results.
"""
from __future__ import annotations

import asyncio
from typing import Dict, List
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod

    monkeypatch.setattr(
        "src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    yield store
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


@pytest.fixture
def tmp_obs_writer(tmp_path):
    from src.observation import (
        ObservationWriter,
        set_default_writer,
        reset_default_writer,
    )
    w = ObservationWriter(root=tmp_path / "obs")
    set_default_writer(w)
    yield w
    reset_default_writer()


def _manifest():
    from src.skills.multi_page import MultiPageManifest, PageSpec
    return MultiPageManifest(
        app_slug="portfolio",
        pages=[
            PageSpec(slug="home"),
            PageSpec(slug="about"),
            PageSpec(slug="contact"),
        ],
        raw_prompt=(
            "build a 3-page portfolio site at out/portfolio/ "
            "with home, about, contact"
        ),
    )


def _build_runtime(monkeypatch, session_id, add_task_sink: List[Dict],
                   run_results: Dict[str, Dict]):
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()

    import threading
    rt._thread_task_id = threading.local()
    rt._task_contexts = {}
    rt._ctx_lock = threading.Lock()

    bus = MagicMock(spec=TaskEventBus)
    ctx = TaskContext(bus=bus, task_id="outer-task",
                      session_id=session_id)
    rt._task_contexts["outer-task"] = ctx
    rt._thread_task_id.value = "outer-task"

    # Stub add_task: capture the call's pin kwargs, return an
    # init_state that encodes the sub_project so run() can echo it.
    def _fake_add_task(query, **kwargs):
        add_task_sink.append({"query": query, **kwargs})
        init_state = {
            "task_id": f"inner-{len(add_task_sink)}",
            "task_slug": kwargs.get("pin_task_slug"),
            "sub_project": kwargs.get("pin_sub_project"),
            "target_filename": kwargs.get("pin_target_filename"),
            "output_version": kwargs.get("pin_output_version", 0),
            "session_id": kwargs.get("session_id"),
            "api_task_id": kwargs.get("api_task_id"),
            "messages": [],
        }
        return init_state["task_id"], init_state

    def _fake_run(init_state, max_steps=50):
        sub = init_state.get("sub_project")
        result = dict(run_results.get(sub, {
            "success": True,
            "output_file": (
                f"out/{init_state['task_slug']}/"
                f"{sub}/v1/{init_state['target_filename']}"
            ),
            "output_version": 1,
            "cycles": 1,
            "tester_attempts": 1,
        }))
        result.setdefault("task_slug", init_state["task_slug"])
        result.setdefault("sub_project", sub)
        result.setdefault(
            "target_filename", init_state["target_filename"])
        return result

    rt.add_task = _fake_add_task
    rt.run = _fake_run
    return rt, ctx, bus


def _read_obs(writer) -> list:
    import json
    path = writer.path_for()
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _statuses(store, session_id):
    return [
        (t["content"], t["status"])
        for t in store.list_todos(session_id)
    ]


def test_fan_out_dispatches_one_add_task_per_page_plus_composition(
    fresh_store, tmp_obs_writer, monkeypatch
):
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, ctx, bus = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})

    manifest = _manifest()
    result = asyncio.run(rt._run_multi_page_inline(
        manifest, manifest.raw_prompt, "outer-task", ctx, 0.0))

    assert len(add_task_calls) == 4
    assert [c["pin_sub_project"] for c in add_task_calls] == [
        "home", "about", "contact", "composition",
    ]
    assert [c["pin_task_slug"] for c in add_task_calls] == [
        "portfolio"] * 4
    assert [c["pin_target_filename"] for c in add_task_calls] == [
        "home.html", "about.html", "contact.html", "index.html",
    ]
    # Fresh builds — output_version pinned to 0 so the coder writes
    # v1, not v{prior+1}. Iterative flag is False for the same
    # reason (no existing file to surgically edit yet).
    assert all(c["pin_output_version"] == 0 for c in add_task_calls)
    assert all(c["pin_iterative_refinement"] is False
               for c in add_task_calls)
    assert result["success"] is True
    assert result["task_slug"] == "portfolio"
    assert result["multi_page"] is True
    assert set(result["sub_project_results"].keys()) == {
        "home", "about", "contact", "composition",
    }


def test_fan_out_seeds_four_todos_and_transitions_all_to_done(
    fresh_store, tmp_obs_writer, monkeypatch
):
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})
    ctx = rt._task_contexts["outer-task"]

    asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    statuses = _statuses(fresh_store, session["id"])
    assert statuses == [
        ("Build the home page", "done"),
        ("Build the about page", "done"),
        ("Build the contact page", "done"),
        ("Compose the landing page + shared shell", "done"),
    ]


def test_fan_out_emits_build_outcome_per_sub_project(
    fresh_store, tmp_obs_writer, monkeypatch
):
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})
    ctx = rt._task_contexts["outer-task"]

    asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    events = _read_obs(tmp_obs_writer)
    build_outcomes = [
        e for e in events
        if e["event_type"] == "build_outcome"
    ]
    # Should be exactly 4 — one per sub-project.
    assert len(build_outcomes) == 4
    sub_projects = sorted(e["sub_project"] for e in build_outcomes)
    assert sub_projects == ["about", "composition", "contact", "home"]
    # All tagged with the same project_slug + turn_id.
    assert all(e["project_slug"] == "portfolio" for e in build_outcomes)
    assert all(e["turn_id"] == "outer-task" for e in build_outcomes)


def test_fan_out_emits_architect_decomposition_with_manifest(
    fresh_store, tmp_obs_writer, monkeypatch
):
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})
    ctx = rt._task_contexts["outer-task"]

    asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    events = _read_obs(tmp_obs_writer)
    decomps = [
        e for e in events
        if e["event_type"] == "architect_decomposition"
        and e["payload"].get("decomposition") == "multi_page"
    ]
    assert len(decomps) == 1
    payload = decomps[0]["payload"]
    assert payload["pages"] == ["home", "about", "contact"]
    assert payload["page_count"] == 3
    assert payload["composition_slug"] == "composition"
    assert decomps[0]["project_slug"] == "portfolio"


def test_composition_step_event_emitted_after_pages(
    fresh_store, tmp_obs_writer, monkeypatch
):
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})
    ctx = rt._task_contexts["outer-task"]

    asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    events = _read_obs(tmp_obs_writer)
    comp_events = [
        e for e in events if e["event_type"] == "composition_step"
    ]
    assert len(comp_events) == 1
    payload = comp_events[0]["payload"]
    assert payload["pages_completed"] == 3
    assert payload["pages_total"] == 3
    assert payload["composition_filename"] == "index.html"
    assert comp_events[0]["sub_project"] == "composition"


def test_fan_out_reports_overall_failure_when_a_page_fails(
    fresh_store, tmp_obs_writer, monkeypatch
):
    """A failed page run must flip overall_success=False and still
    let composition run (so the user gets a landing page pointing at
    whatever did land)."""
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    run_results = {
        "about": {"success": False, "output_file": "", "cycles": 3},
    }
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, run_results)
    ctx = rt._task_contexts["outer-task"]

    result = asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    # Composition still ran — all 4 add_task calls happened.
    assert len(add_task_calls) == 4
    assert result["success"] is False
    # Composition itself succeeded in the stub → that's captured.
    assert result["sub_project_results"]["about"]["success"] is False
    assert result["sub_project_results"]["composition"]["success"] is True


def test_composition_fires_after_all_pages(
    fresh_store, tmp_obs_writer, monkeypatch
):
    """Ordering guard — composition must NOT fire before pages have
    finished. The stubbed add_task captures order directly."""
    session = fresh_store.create()
    add_task_calls: List[Dict] = []
    rt, _, _ = _build_runtime(
        monkeypatch, session["id"], add_task_calls, {})
    ctx = rt._task_contexts["outer-task"]

    asyncio.run(rt._run_multi_page_inline(
        _manifest(), "prompt", "outer-task", ctx, 0.0))

    order = [c["pin_sub_project"] for c in add_task_calls]
    # Composition is always last.
    assert order[-1] == "composition"
    # Pages occupy the first N slots in manifest order.
    assert order[:-1] == ["home", "about", "contact"]
