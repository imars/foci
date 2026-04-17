"""Tests for chapter-marker emission (focus_011 increment 3)."""
from unittest.mock import MagicMock

import pytest


def _build_runtime(monkeypatch):
    """Build an EventEmittingRuntime without initialising the full PARuntime.

    We only exercise the chapter-emission helper, so mocking __init__ avoids
    the expensive hybrid-LLM / scheduler bootstrap.
    """
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    # Minimal thread-local for _get_current_ctx()
    import threading
    rt._thread_task_id = threading.local()
    rt._task_contexts = {}
    rt._ctx_lock = threading.Lock()

    # Stub event bus that records emits without needing a running loop
    bus = MagicMock(spec=TaskEventBus)
    ctx = TaskContext(bus=bus, task_id="t1")
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx


def _phases(ctx):
    return [
        e["metadata"].get("phase")
        for e in ctx.event_log
        if e["event_type"] == "chapter"
    ]


def test_chapter_emitted_on_first_phase_entry(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    rt._emit_chapter("planner")
    assert _phases(ctx) == ["plan"]


def test_chapter_not_re_emitted_while_phase_unchanged(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    rt._emit_chapter("planner")
    rt._emit_chapter("researcher")  # still 'plan' phase
    rt._emit_chapter("architect")   # still 'plan' phase
    assert _phases(ctx) == ["plan"]


def test_full_pipeline_emits_plan_build_verify(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    for agent in ["planner", "architect", "coder", "tester"]:
        rt._emit_chapter(agent)
    assert _phases(ctx) == ["plan", "build", "verify"]


def test_coder_after_verify_becomes_refine(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    for agent in ["planner", "coder", "tester", "coder"]:
        rt._emit_chapter(agent)
    assert _phases(ctx) == ["plan", "build", "verify", "refine"]


def test_refine_does_not_re_emit_on_second_coder(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    for agent in ["planner", "coder", "tester", "coder", "coder"]:
        rt._emit_chapter(agent)
    # Second trailing coder stays in 'refine' — no duplicate emission.
    assert _phases(ctx) == ["plan", "build", "verify", "refine"]


def test_unknown_agent_is_a_no_op(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    rt._emit_chapter("executor")     # not in _AGENT_TO_PHASE
    rt._emit_chapter("loki")         # not in _AGENT_TO_PHASE
    assert _phases(ctx) == []


def test_chapter_event_carries_title_and_phase_metadata(monkeypatch):
    rt, ctx = _build_runtime(monkeypatch)
    rt._emit_chapter("coder")
    chapter = next(e for e in ctx.event_log if e["event_type"] == "chapter")
    assert chapter["content"] == "Build"
    assert chapter["metadata"]["phase"] == "build"
    assert chapter["agent"] == "coder"
