"""Regression guard for multi-page orchestrator call_context stamping.

Follow-up to PR #370 (multi-page M1 fan-out) and PR #389 (call_context
auto-stamp of project_slug + sub_project).

#389 taught ``record()`` to pull ``project_slug`` / ``sub_project`` from
the active ``call_context`` when the caller didn't pass them
explicitly. That only fires if the orchestrator actually enters a
``call_context`` with those fields set around each per-page dispatch.
This test pins that wiring so a future refactor can't silently drop the
wrapping and leave ``provider_call`` rows untagged again.

The test shares the same ``_make_harness`` shape as
``test_multipage_orchestration.py`` (stubbed ``add_task`` / ``run``),
but ``_fake_run`` captures ``get_call_context()`` to assert the
orchestrator is entering the expected context on each dispatch.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.observation.call_context import get_call_context


def _make_harness(tmp_path, monkeypatch):
    """Build the same stubbed EventEmittingRuntime as the sibling
    orchestration tests, but with ``run`` capturing the active
    call_context so we can assert on it."""
    monkeypatch.chdir(tmp_path)
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import create_bus

    monkeypatch.setattr(
        "src.config.slate.slate_data_dir", lambda: tmp_path)
    from src.memory import session_store as _session_store_mod
    _session_store_mod.SessionStore._instance = None
    from src.memory.session_store import get_session_store
    store = get_session_store()
    session = store.create(title="multipage call_context test")
    session_id = session["id"]

    rt = EventEmittingRuntime.__new__(EventEmittingRuntime)
    bus = create_bus("task-cc-1")
    ctx = TaskContext(
        task_id="task-cc-1", session_id=session_id, bus=bus)
    rt._task_contexts = {"task-cc-1": ctx}
    rt._thread_task_id = MagicMock()
    rt._thread_task_id.value = None
    rt.out_dir = tmp_path / "out"
    rt.out_dir.mkdir()
    rt._proactivity = 2

    def _fake_add_task(query, **kwargs):
        init_state = {
            "task_slug": kwargs.get("slug_hint"),
            "sub_project": kwargs.get("sub_project_override"),
            "target_filename": kwargs.get("target_filename_override"),
            "session_id": kwargs.get("session_id"),
            "api_task_id": kwargs.get("api_task_id"),
        }
        return ("sub-task", init_state)

    rt.add_task = _fake_add_task  # type: ignore[assignment]

    captured_contexts: list = []

    def _fake_run(init_state):
        # Snapshot what the worker thread sees for call_context — this
        # is what LLMWrapper's record() will fall back to.
        snapshot = dict(get_call_context())
        snapshot.pop("_usage_accumulator", None)
        captured_contexts.append(snapshot)
        return {
            "success": True,
            "output_file": (
                f"out/{init_state['task_slug']}/"
                f"{init_state['sub_project']}/v1/"
                f"{init_state['target_filename']}"
            ),
            "task_slug": init_state["task_slug"],
            "sub_project": init_state["sub_project"],
            "target_filename": init_state["target_filename"],
            "output_version": 1,
        }

    rt.run = _fake_run  # type: ignore[assignment]
    monkeypatch.setattr(
        "src.skills.permissions.set_thread_session",
        lambda _sid: None, raising=False)

    rt._record_task = MagicMock()
    rt._append_build_outcome = MagicMock()
    rt._save_pipeline_result = AsyncMock()
    rt._teardown_bus = MagicMock()

    return rt, ctx, captured_contexts


@pytest.mark.asyncio
async def test_each_page_dispatch_enters_call_context_with_slugs(
        tmp_path, monkeypatch):
    """Per-page dispatch must enter call_context carrying project_slug
    and sub_project so LLMWrapper's provider_call rows auto-stamp."""
    from src.runtime.multipage import (
        COMPOSITION_SLUG,
        MultiPageManifest,
        PageSpec,
    )

    rt, ctx, captured_contexts = _make_harness(tmp_path, monkeypatch)
    manifest = MultiPageManifest(
        app_slug="portfolio",
        pages=[PageSpec("home"), PageSpec("about"), PageSpec("contact")],
    )
    await rt._run_multipage_pipeline(
        manifest, "build a 3-page portfolio", "task-cc-1", ctx,
        task_start=0.0,
    )

    # One capture per page + one for composition, in order.
    assert [c.get("sub_project") for c in captured_contexts] == [
        "home", "about", "contact", COMPOSITION_SLUG]
    # Every dispatch carries the app slug as project_slug.
    assert all(
        c.get("project_slug") == "portfolio"
        for c in captured_contexts)
    # Session / turn / pipeline_task_id plumbed through too so
    # provider_call rows correlate with the outer task.
    assert all(
        c.get("turn_id") == "task-cc-1"
        and c.get("pipeline_task_id") == "task-cc-1"
        for c in captured_contexts)


@pytest.mark.asyncio
async def test_composition_dispatch_sub_project_is_composition(
        tmp_path, monkeypatch):
    """Composition step uses the COMPOSITION_SLUG sentinel — not the
    last page's slug — so its provider_call rows don't collide with
    the final page."""
    from src.runtime.multipage import (
        COMPOSITION_SLUG,
        MultiPageManifest,
        PageSpec,
    )

    rt, ctx, captured_contexts = _make_harness(tmp_path, monkeypatch)
    manifest = MultiPageManifest(
        app_slug="portfolio",
        pages=[PageSpec("home")],
    )
    await rt._run_multipage_pipeline(
        manifest, "portfolio with home", "task-cc-1", ctx,
        task_start=0.0,
    )
    # Two dispatches: one page ("home") then composition.
    assert len(captured_contexts) == 2
    assert captured_contexts[-1]["sub_project"] == COMPOSITION_SLUG
    assert captured_contexts[-1]["project_slug"] == "portfolio"


@pytest.mark.asyncio
async def test_call_context_does_not_leak_after_fan_out(
        tmp_path, monkeypatch):
    """Outer caller's context must be restored after the orchestrator
    returns — no sub_project bleed into whatever runs next."""
    from src.runtime.multipage import MultiPageManifest, PageSpec

    rt, ctx, _captured = _make_harness(tmp_path, monkeypatch)
    manifest = MultiPageManifest(
        app_slug="portfolio",
        pages=[PageSpec("home"), PageSpec("about")],
    )
    assert "sub_project" not in get_call_context()
    assert "project_slug" not in get_call_context()
    await rt._run_multipage_pipeline(
        manifest, "two-page build", "task-cc-1", ctx, task_start=0.0)
    assert "sub_project" not in get_call_context()
    assert "project_slug" not in get_call_context()
