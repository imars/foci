"""Tests for token-streaming emission (focus_023 inc.1)."""
import threading
from unittest.mock import MagicMock

import pytest


def _build_wrapper_with_ctx(monkeypatch):
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()

    ctx = TaskContext(bus=MagicMock(spec=TaskEventBus),
                      task_id="t1", session_id="s1")
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx


def _events_of(ctx, *types):
    return [e for e in ctx.event_log if e["event_type"] in types]


# --- emission semantics ---

def test_stream_emits_one_partial_per_chunk(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    chunks = ["The ", "quick ", "brown ", "fox"]
    final = rt._emit_partial_tokens(
        iter(chunks), agent="loki", stream_id="abc",
    )
    assert final == "The quick brown fox"
    partials = _events_of(ctx, "partial_message")
    # 4 chunk deltas + 1 done:true close = 5 events
    assert len(partials) == 5
    # Check seq ordering
    seqs = [p["metadata"]["seq"] for p in partials]
    assert seqs == [0, 1, 2, 3, 4]
    assert partials[0]["metadata"]["done"] is False
    assert partials[-1]["metadata"]["done"] is True
    assert partials[-1]["metadata"]["error"] == ""


def test_stream_emits_atomic_agent_message_on_close(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    rt._emit_partial_tokens(iter(["one ", "two"]),
                             agent="loki", stream_id="x")
    atomic = _events_of(ctx, "agent_message")
    assert len(atomic) == 1
    assert atomic[0]["content"] == "one two"
    assert atomic[0]["metadata"]["streamed"] is True
    assert atomic[0]["metadata"]["stream_id"] == "x"


def test_stream_honours_chunk_text_extractor(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)

    class Chunk:
        def __init__(self, s): self.content = s

    rt._emit_partial_tokens(
        iter([Chunk("alpha"), Chunk(" beta")]),
        agent="coder", stream_id="y",
    )
    atomic = _events_of(ctx, "agent_message")
    assert atomic[0]["content"] == "alpha beta"


def test_stream_skips_empty_deltas(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    rt._emit_partial_tokens(iter(["data", "", "more"]),
                             agent="loki", stream_id="z")
    partials = _events_of(ctx, "partial_message")
    # 2 non-empty deltas + 1 done close = 3 partial_message events
    assert len(partials) == 3
    # First two are the non-empty chunks.
    assert partials[0]["content"] == "data"
    assert partials[1]["content"] == "more"


def test_stream_iterator_exception_closes_cleanly(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)

    def explode():
        yield "partial "
        raise RuntimeError("network died")

    result = rt._emit_partial_tokens(explode(),
                                       agent="loki", stream_id="err")
    # One partial + one done:true (with error) = 2 partial_message events
    partials = _events_of(ctx, "partial_message")
    assert len(partials) == 2
    done = partials[-1]
    assert done["metadata"]["done"] is True
    assert "network died" in done["metadata"]["error"]
    # Atomic agent_message still fires — the UI must render the error
    atomic = _events_of(ctx, "agent_message")
    assert len(atomic) == 1
    assert "partial" in atomic[0]["content"] or "error" in atomic[0]["content"]


def test_stream_no_ctx_returns_empty_string(monkeypatch):
    from src.api.runtime_wrapper import EventEmittingRuntime
    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()
    # No thread-local task — _get_current_ctx returns None.
    out = rt._emit_partial_tokens(iter(["hi"]),
                                    agent="loki", stream_id="z")
    assert out == ""


def test_stream_generates_random_id_when_unset(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    rt._emit_partial_tokens(iter(["hi"]), agent="loki")
    partials = _events_of(ctx, "partial_message")
    sid = partials[0]["metadata"]["stream_id"]
    assert sid and isinstance(sid, str) and len(sid) >= 4


def test_stream_empty_iterator_still_closes_and_emits_nothing(monkeypatch):
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    final = rt._emit_partial_tokens(iter([]), agent="loki", stream_id="e")
    assert final == ""
    partials = _events_of(ctx, "partial_message")
    # No chunks → still emits the done:true close
    assert len(partials) == 1
    assert partials[0]["metadata"]["done"] is True
    # Atomic agent_message is NOT fired for empty success (buffer empty, no error)
    atomic = _events_of(ctx, "agent_message")
    assert atomic == []
