"""Tests for the new scheduler REST endpoints:
  POST /api/scheduler/preview
  GET  /api/sessions/{id}/deferred
  GET  /api/scheduler/events  (smoke only — SSE shape)

The server's startup hook boots the full runtime which is heavy.
These tests exercise each endpoint function directly instead of through
TestClient so we don't pay the PARuntime init cost.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from src.api.models import SchedulePreviewBody
from src.api.scheduler_bus import SchedulerEvent, SchedulerEventBus


# ─── Preview endpoint ────────────────────────────────────────────────────────


def _call_preview(trigger: str):
    """Invoke the preview endpoint's async body directly."""
    from src.api.server import preview_schedule_trigger
    return asyncio.run(
        preview_schedule_trigger(SchedulePreviewBody(trigger=trigger))
    )


def test_preview_cron_returns_three_fires():
    result = _call_preview("0 9 * * *")
    assert result["trigger_type"] == "cron"
    assert result["canonical"] == "0 9 * * *"
    assert len(result["next_fires"]) == 3
    # Three daily fires → separated by ~86400s
    diffs = {
        result["next_fires"][i + 1] - result["next_fires"][i]
        for i in range(2)
    }
    assert diffs == {86400}


def test_preview_interval_returns_three_fires():
    result = _call_preview("every 15m")
    assert result["trigger_type"] == "interval"
    assert result["canonical"] == "every 900s"
    assert len(result["next_fires"]) == 3
    diffs = {
        result["next_fires"][i + 1] - result["next_fires"][i]
        for i in range(2)
    }
    assert diffs == {900}


def test_preview_one_shot_returns_single_fire():
    result = _call_preview("in 30 seconds")
    assert result["trigger_type"] == "once"
    # OneShot only has one fire time
    assert len(result["next_fires"]) == 1


def test_preview_bad_trigger_raises_400():
    with pytest.raises(HTTPException) as exc_info:
        _call_preview("sometimes maybe")
    assert exc_info.value.status_code == 400
    assert "bad trigger" in exc_info.value.detail.lower()


def test_preview_named_schedule():
    result = _call_preview("@daily")
    assert result["trigger_type"] == "cron"
    assert result["canonical"] == "0 0 * * *"


# ─── /api/sessions/{id}/deferred endpoint ────────────────────────────────────


def test_deferred_endpoint_reads_memory(monkeypatch):
    """The endpoint pulls loki_deferred:{session_id} straight from the
    runtime's memory singleton. Mock the runtime + memory to test."""

    class _MemMock:
        def __init__(self):
            self._d = {}
        def get(self, key, default=None):
            return self._d.get(key, default)
        def set(self, key, value):
            self._d[key] = value

    class _RuntimeMock:
        def __init__(self):
            self._mem = _MemMock()
        def _get_memory(self):
            return self._mem
        def _ctx_key(self, base, session_id=None):
            return f"{base}:{session_id}" if session_id else base

    runtime = _RuntimeMock()
    runtime._mem.set("loki_deferred:session_a", [
        {"agent": "emailer", "task": "draft note"},
        {"agent": "researcher", "task": "read paper"},
    ])

    import src.api.server as server_mod
    monkeypatch.setattr(server_mod, "get_runtime", lambda: runtime)

    result = asyncio.run(server_mod.get_session_deferred("session_a"))
    assert result == {
        "deferred": [
            {"agent": "emailer", "task": "draft note"},
            {"agent": "researcher", "task": "read paper"},
        ]
    }


def test_deferred_endpoint_empty_session(monkeypatch):
    class _MemMock:
        def get(self, key, default=None):
            return default
        def set(self, key, value):
            pass

    class _RuntimeMock:
        def _get_memory(self):
            return _MemMock()
        def _ctx_key(self, base, session_id=None):
            return f"{base}:{session_id}"

    import src.api.server as server_mod
    monkeypatch.setattr(server_mod, "get_runtime", lambda: _RuntimeMock())

    result = asyncio.run(server_mod.get_session_deferred("no_such_session"))
    assert result == {"deferred": []}


# ─── /api/scheduler/events SSE shape ─────────────────────────────────────────


def test_scheduler_events_stream_yields_buffered_events(monkeypatch):
    """The SSE endpoint reads from the module-level bus singleton. Swap
    in a fresh bus, pre-seed it, close, and drain."""
    fresh = SchedulerEventBus()
    fresh.emit(SchedulerEvent("schedule_created", "j1", "alice"))
    fresh.emit(SchedulerEvent("schedule_fired", "j1", "alice"))
    fresh.close()

    from src.api import scheduler_bus as sb
    monkeypatch.setattr(sb, "_bus", fresh)

    from src.api.server import stream_scheduler_events

    async def go():
        resp = await stream_scheduler_events(cursor=0)
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode())
        return chunks

    chunks = asyncio.run(go())
    # Expect at least: 2 events + stream_end
    assert len(chunks) >= 3
    assert 'schedule_created' in chunks[0]
    assert 'schedule_fired' in chunks[1]
    assert 'stream_end' in chunks[-1]


def test_scheduler_events_stream_respects_cursor(monkeypatch):
    fresh = SchedulerEventBus()
    fresh.emit(SchedulerEvent("schedule_created", "j1", "alice"))
    fresh.emit(SchedulerEvent("schedule_updated", "j1", "alice"))
    fresh.emit(SchedulerEvent("schedule_cancelled", "j1", "alice"))
    fresh.close()

    from src.api import scheduler_bus as sb
    monkeypatch.setattr(sb, "_bus", fresh)

    from src.api.server import stream_scheduler_events

    async def go():
        resp = await stream_scheduler_events(cursor=2)
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode())
        return chunks

    chunks = asyncio.run(go())
    # Should see only the cancelled event + stream_end
    assert len(chunks) == 2
    assert 'schedule_cancelled' in chunks[0]
