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


# ── Phase 3: async sibling _emit_partial_tokens_async ──────────────────────


import asyncio


async def _async_iter(chunks):
    """Helper: turn a list into an `async for`-able iterator."""
    for c in chunks:
        yield c


def test_stream_async_emits_one_partial_per_chunk(monkeypatch):
    """Phase 3 async helper: same wire format as the sync helper —
    one partial_message per chunk + a final done=True close.
    Mirrors `test_stream_emits_one_partial_per_chunk` exactly so any
    drift between the two helpers (which would split the UI consumer
    into two contracts) shows up immediately."""
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)
    chunks = ["The ", "quick ", "brown ", "fox"]

    async def run():
        return await rt._emit_partial_tokens_async(
            _async_iter(chunks), agent="developer", stream_id="abc",
        )
    final = asyncio.run(run())

    assert final == "The quick brown fox"
    partials = _events_of(ctx, "partial_message")
    assert len(partials) == 5
    seqs = [p["metadata"]["seq"] for p in partials]
    assert seqs == [0, 1, 2, 3, 4]
    assert partials[0]["metadata"]["done"] is False
    assert partials[-1]["metadata"]["done"] is True
    assert partials[-1]["metadata"]["error"] == ""


def test_stream_async_emits_atomic_agent_message_on_close(monkeypatch):
    """Atomic `agent_message` with `streamed=True` metadata fires at
    end. Non-streaming consumers (session persistence, non-SSE clients)
    rely on this for the complete reply."""
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)

    async def run():
        return await rt._emit_partial_tokens_async(
            _async_iter(["one ", "two"]),
            agent="developer", stream_id="x",
        )
    asyncio.run(run())
    atomic = _events_of(ctx, "agent_message")
    assert len(atomic) == 1
    assert atomic[0]["content"] == "one two"
    assert atomic[0]["metadata"]["streamed"] is True
    assert atomic[0]["metadata"]["stream_id"] == "x"


def test_stream_async_honours_chunk_text_extractor(monkeypatch):
    """Phase 3 passes `chunk_text=lambda c: c.text` because
    `DeveloperAgent.send_stream` yields `Chunk` dataclasses with
    `.text` (not LangChain's `.content`)."""
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)

    class FakeChunk:
        def __init__(self, t):
            self.text = t

    async def run():
        return await rt._emit_partial_tokens_async(
            _async_iter([FakeChunk("alpha"), FakeChunk(" beta")]),
            agent="developer", stream_id="y",
            chunk_text=lambda c: c.text,
        )
    asyncio.run(run())
    atomic = _events_of(ctx, "agent_message")
    assert atomic[0]["content"] == "alpha beta"


def test_stream_async_iterator_exception_closes_with_error(monkeypatch):
    """Mid-stream exception → done=true with error field + atomic
    agent_message carrying the buffer text. UI never hangs on an
    incomplete bubble — same contract as the sync helper."""
    rt, ctx = _build_wrapper_with_ctx(monkeypatch)

    async def boom_iter():
        yield "got "
        yield "some "
        raise RuntimeError("upstream broke")

    async def run():
        return await rt._emit_partial_tokens_async(
            boom_iter(), agent="developer", stream_id="boom",
        )
    asyncio.run(run())

    partials = _events_of(ctx, "partial_message")
    # 2 non-empty chunks + 1 done(error) close
    assert len(partials) == 3
    assert partials[-1]["metadata"]["done"] is True
    assert "upstream broke" in partials[-1]["metadata"]["error"]

    atomic = _events_of(ctx, "agent_message")
    # Buffer was non-empty AND error fired → atomic still emits.
    assert len(atomic) == 1
    assert atomic[0]["metadata"]["streamed"] is True


def test_stream_async_no_ctx_returns_empty_string(monkeypatch):
    """Outside a TaskContext, the helper is a no-op returning "" —
    same defensive contract as the sync version. Lets bare runtime
    test fixtures call into the streaming surface without crashing."""
    from src.api.runtime_wrapper import EventEmittingRuntime
    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()
    # No ctx set on _thread_task_id

    async def run():
        return await rt._emit_partial_tokens_async(
            _async_iter(["a", "b"]),
            agent="developer", stream_id="z",
        )
    result = asyncio.run(run())
    assert result == ""
