"""Multi-page orchestration integration tests (M1).

Exercises the two runtime seams the design doc's M1 adds:

1. ``PARuntime.add_task`` accepts ``sub_project_override`` /
   ``target_filename_override`` and pins them on init_state without
   requiring the nested path to exist on disk (first-time build).

2. ``EventEmittingRuntime._run_multipage_pipeline`` seeds one todo per
   page plus one for composition, dispatches a pipeline run for each,
   and marks each todo ``done`` on completion.

Heavy dependencies (LLM providers, LangGraph, signal bus) are stubbed
so the test runs in <1s with no network.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """PARuntime stubbed just enough to exercise add_task."""
    monkeypatch.chdir(tmp_path)
    from src.runtime.pa_runtime import PARuntime

    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: slug_hint or "stub-slug")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension", lambda self, slug: None)
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = tmp_path / "out"
    rt.out_dir.mkdir()
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(
        return_value={"calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"
    return rt


class TestAddTaskOverrides:
    def test_sub_project_override_pins_without_disk_existence(self, runtime):
        """First-time multi-page build: nested path doesn't exist yet."""
        from src.runtime.pa_runtime import PARuntime
        # Fan-out query — the per-page prompt built by build_page_query.
        # The nested out/portfolio/home/v1/home.html doesn't exist yet.
        query = (
            "Build a single self-contained HTML page at "
            "out/portfolio/home/v1/home.html."
        )
        with patch("src.runtime.pa_runtime.git_create_focus_branch",
                   return_value="stub-branch"):
            _, init_state = runtime.add_task(
                query,
                slug_hint="portfolio",
                sub_project_override="home",
                target_filename_override="home.html",
            )
        assert init_state["task_slug"] == "portfolio"
        assert init_state["sub_project"] == "home"
        assert init_state["target_filename"] == "home.html"
        # First-time build: no pinned version, not a fix turn.
        assert init_state["output_version"] == 0
        assert not init_state["iterative_refinement"]

    def test_override_wins_over_extractor_when_prompt_has_existing_path(
            self, runtime, tmp_path):
        """Override takes precedence when both could apply.

        The fan-out orchestrator builds its own prompts; the override
        is authoritative regardless of what the prompt text says.
        """
        # Stage a file that would otherwise be picked up.
        p = tmp_path / "out" / "other-app" / "foo" / "v2" / "foo.html"
        p.parent.mkdir(parents=True)
        p.write_text("<html></html>")
        query = f"edit {p.relative_to(tmp_path)} and also build something"
        with patch("src.runtime.pa_runtime.git_create_focus_branch",
                   return_value="stub-branch"):
            _, init_state = runtime.add_task(
                query,
                slug_hint="portfolio",
                sub_project_override="home",
                target_filename_override="home.html",
            )
        assert init_state["sub_project"] == "home"
        assert init_state["target_filename"] == "home.html"

    def test_composition_override(self, runtime):
        query = (
            "Build the shared composition layer at "
            "out/portfolio/composition/v1/."
        )
        with patch("src.runtime.pa_runtime.git_create_focus_branch",
                   return_value="stub-branch"):
            _, init_state = runtime.add_task(
                query,
                slug_hint="portfolio",
                sub_project_override="composition",
                target_filename_override="index.html",
            )
        assert init_state["sub_project"] == "composition"
        assert init_state["target_filename"] == "index.html"


class TestMultiPageFanOut:
    """Orchestrator-level dispatch + todo transitions.

    The orchestrator method is coupled to EventEmittingRuntime's
    runtime state (bus, session store). We exercise the fan-out by
    building a thin harness that replaces ``self.run`` with a stub and
    asserts the sequence of (add_task, sub_project, filename) calls.
    """

    def _make_harness(self, tmp_path, monkeypatch, pages):
        """Build an EventEmittingRuntime with stubs for I/O seams."""
        monkeypatch.chdir(tmp_path)
        from src.api.runtime_wrapper import EventEmittingRuntime

        # Redirect session-store persistence into tmp_path by pointing
        # slate_data_dir there and clearing the singleton so the next
        # get_session_store() call spins up a fresh instance rooted
        # under the temp dir.
        monkeypatch.setattr(
            "src.config.slate.slate_data_dir",
            lambda: tmp_path)
        from src.memory import session_store as _session_store_mod
        _session_store_mod.SessionStore._instance = None
        from src.memory.session_store import get_session_store
        store = get_session_store()
        session = store.create(title="multipage test")
        session_id = session["id"]

        rt = EventEmittingRuntime.__new__(EventEmittingRuntime)

        # Minimal attribute wiring. __init__ is heavy (LLM, graph,
        # vector memory) so we bypass it and inject only what the
        # orchestrator touches.
        from src.api.events import create_bus
        bus = create_bus("task-mp-1")
        from src.api.runtime_wrapper import TaskContext
        ctx = TaskContext(
            task_id="task-mp-1",
            session_id=session_id,
            bus=bus,
        )
        rt._task_contexts = {"task-mp-1": ctx}
        rt._thread_task_id = MagicMock()
        rt._thread_task_id.value = None
        rt.out_dir = tmp_path / "out"
        rt.out_dir.mkdir()
        rt._proactivity = 2

        # Record orchestrator calls without running the real pipeline.
        call_log: list = []

        def _fake_add_task(query, **kwargs):
            call_log.append({
                "query": query,
                "sub_project": kwargs.get("sub_project_override"),
                "target_filename": kwargs.get("target_filename_override"),
                "slug_hint": kwargs.get("slug_hint"),
                "api_task_id": kwargs.get("api_task_id"),
            })
            init_state = {
                "task_slug": kwargs.get("slug_hint"),
                "sub_project": kwargs.get("sub_project_override"),
                "target_filename": kwargs.get("target_filename_override"),
                "session_id": kwargs.get("session_id"),
                "api_task_id": kwargs.get("api_task_id"),
            }
            return (f"sub-task-{len(call_log)}", init_state)

        rt.add_task = _fake_add_task  # type: ignore[assignment]

        # Stub the pipeline run — success by default.
        run_results: list = []

        def _fake_run(init_state):
            out_file = (
                f"out/{init_state['task_slug']}/"
                f"{init_state['sub_project']}/v1/"
                f"{init_state['target_filename']}"
            )
            result = {
                "success": True,
                "output_file": out_file,
                "task_slug": init_state["task_slug"],
                "sub_project": init_state["sub_project"],
                "target_filename": init_state["target_filename"],
                "output_version": 1,
            }
            run_results.append(result)
            return result

        rt.run = _fake_run  # type: ignore[assignment]

        # Avoid the permission thread-local wiring — it's optional.
        monkeypatch.setattr(
            "src.skills.permissions.set_thread_session",
            lambda _sid: None, raising=False)

        # Stub telemetry helpers (record_task / append_build_outcome /
        # save_pipeline_result / teardown_bus).
        rt._record_task = MagicMock()
        rt._append_build_outcome = MagicMock()
        rt._save_pipeline_result = AsyncMock()
        rt._teardown_bus = MagicMock()

        return rt, ctx, call_log, store, session_id

    @pytest.mark.asyncio
    async def test_fan_out_dispatches_per_page_then_composition(
            self, tmp_path, monkeypatch):
        from src.runtime.multipage import (
            COMPOSITION_SLUG,
            MultiPageManifest,
            PageSpec,
        )

        rt, ctx, call_log, store, session_id = self._make_harness(
            tmp_path, monkeypatch,
            pages=["home", "about", "contact"])

        manifest = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about"), PageSpec("contact")],
        )
        await rt._run_multipage_pipeline(
            manifest, "build a 3-page portfolio", "task-mp-1", ctx,
            task_start=0.0,
        )

        # One add_task per page + one for composition, in order.
        assert [c["sub_project"] for c in call_log] == [
            "home", "about", "contact", COMPOSITION_SLUG]
        # Filenames follow the M1 contract.
        assert [c["target_filename"] for c in call_log] == [
            "home.html", "about.html", "contact.html", "index.html"]
        # Every run is tagged with the outer task_id for observation
        # correlation.
        assert all(c["api_task_id"] == "task-mp-1" for c in call_log)

    @pytest.mark.asyncio
    async def test_fan_out_writes_four_todos_and_completes_all(
            self, tmp_path, monkeypatch):
        from src.runtime.multipage import (
            COMPOSITION_SLUG,
            MultiPageManifest,
            PageSpec,
        )

        rt, ctx, call_log, store, session_id = self._make_harness(
            tmp_path, monkeypatch, pages=["home", "about", "contact"])

        manifest = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about"), PageSpec("contact")],
        )
        await rt._run_multipage_pipeline(
            manifest, "build a 3-page portfolio", "task-mp-1", ctx,
            task_start=0.0,
        )
        todos = store.list_todos(session_id) or []
        assert len(todos) == 4
        sub_projects = [t.get("sub_project") for t in todos]
        assert sub_projects == [
            "home", "about", "contact", COMPOSITION_SLUG]
        # All four should be closed after the run.
        assert {t["status"] for t in todos} == {"done"}

    @pytest.mark.asyncio
    async def test_fan_out_emits_composition_step_observation(
            self, tmp_path, monkeypatch):
        from src.runtime.multipage import MultiPageManifest, PageSpec

        rt, ctx, call_log, store, session_id = self._make_harness(
            tmp_path, monkeypatch, pages=["home", "about"])

        captured: list = []

        def _fake_obs(layer, event_type, **kwargs):
            captured.append({
                "layer": layer,
                "event_type": event_type,
                **kwargs,
            })

        monkeypatch.setattr(
            "src.api.runtime_wrapper._obs_record", _fake_obs)

        manifest = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        await rt._run_multipage_pipeline(
            manifest, "2-page portfolio at out/portfolio/ "
            "with home and about",
            "task-mp-1", ctx, task_start=0.0,
        )

        # Exactly one composition-step record.
        from src.observation import EventType
        comp_events = [
            e for e in captured
            if e["event_type"] == EventType.COMPOSITION_STEP
        ]
        assert len(comp_events) == 1
        assert comp_events[0]["sub_project"] == "composition"
        assert comp_events[0]["project_slug"] == "portfolio"
        # And one build_outcome that tags the run as multi_page.
        outcome_events = [
            e for e in captured
            if e["event_type"] == EventType.BUILD_OUTCOME
        ]
        assert len(outcome_events) == 1
        assert outcome_events[0]["payload"]["kind"] == "multi_page"
        assert outcome_events[0]["payload"]["pages"] == [
            "home", "about"]
