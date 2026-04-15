"""Tests for src.api.scheduler_bus and its integration with SchedulerSkill
and SchedulerEngine.

The bus tests exercise the buffered/cursor/trim logic directly. The
integration tests wire a real skill+engine to the module-level bus and
drain the stream to verify the full create→fire→complete lifecycle
emits the right events.
"""
import asyncio
import time
from pathlib import Path

import pytest

from src.api.scheduler_bus import (
    SchedulerEvent,
    SchedulerEventBus,
    get_scheduler_bus,
    make_cancelled,
    make_completed,
    make_created,
    make_fired,
    make_updated,
)
from src.scheduler.engine import SchedulerEngine
from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill


# ─── Fakes ───────────────────────────────────────────────────────────────────


class FakeRuntime:
    def __init__(self):
        self.run_task_calls = []

    async def run_task(self, prompt, session_id=None, creator=None, generation=1):
        self.run_task_calls.append(prompt)
        return "task-fake"

    def get_skill(self, name):
        return None

    async def dispatch_agent(self, *args, **kwargs):
        return None


# ─── Bus-only unit tests ─────────────────────────────────────────────────────


def test_emit_without_loop_buffers():
    """Events emitted before attach_loop still land in the buffer so
    the first SSE reader replays them."""
    bus = SchedulerEventBus()
    bus.emit(SchedulerEvent("schedule_created", "j1", "alice"))
    bus.emit(SchedulerEvent("schedule_created", "j2", "alice"))
    assert bus.next_cursor == 2


def test_iterate_reads_from_cursor():
    async def go():
        bus = SchedulerEventBus(loop=asyncio.get_running_loop())
        bus.emit(SchedulerEvent("e", "j1", "o"))
        bus.emit(SchedulerEvent("e", "j2", "o"))
        # Drain buffered events so bus.iterate returns.
        bus.close()
        got = []
        async for ev in bus.iterate(from_cursor=0):
            got.append(ev.job_id)
        return got
    assert asyncio.run(go()) == ["j1", "j2"]


def test_iterate_resume_skips_older():
    async def go():
        bus = SchedulerEventBus(loop=asyncio.get_running_loop())
        bus.emit(SchedulerEvent("e", "j1", "o"))
        bus.emit(SchedulerEvent("e", "j2", "o"))
        bus.emit(SchedulerEvent("e", "j3", "o"))
        bus.close()
        got = []
        async for ev in bus.iterate(from_cursor=2):
            got.append(ev.job_id)
        return got
    assert asyncio.run(go()) == ["j3"]


def test_buffer_trim_advances_offset():
    """Once the buffer hits the cap, oldest events are evicted and the
    absolute offset bumps so cursors stay meaningful."""
    bus = SchedulerEventBus(buffer_cap=3)
    for i in range(5):
        bus.emit(SchedulerEvent("e", f"j{i}", "o"))
    # 5 emitted, cap 3 → offset should be 2, buffer holds j2..j4
    assert bus.next_cursor == 5

    async def go():
        bus.close()
        got = []
        async for ev in bus.iterate(from_cursor=0):
            got.append(ev.job_id)
        return got
    # Cold reader (cursor 0) clamps to current head = offset 2 → j2..j4
    assert asyncio.run(go()) == ["j2", "j3", "j4"]


def test_singleton_identity():
    a = get_scheduler_bus()
    b = get_scheduler_bus()
    assert a is b


# ─── Event constructors ─────────────────────────────────────────────────────


class _FakeJob:
    def __init__(self, **kw):
        defaults = dict(
            id="jx",
            owner="sess",
            name="test",
            description="d",
            trigger_type="cron",
            trigger_spec="0 9 * * *",
            next_run_at=123,
            enabled=1,
            run_count=0,
            action_type="loki_prompt",
        )
        defaults.update(kw)
        for k, v in defaults.items():
            setattr(self, k, v)


def test_make_created_shape():
    ev = make_created(_FakeJob())
    assert ev.event_type == "schedule_created"
    assert ev.job_id == "jx"
    assert ev.owner == "sess"
    assert ev.payload["trigger_spec"] == "0 9 * * *"
    assert ev.payload["enabled"] is True


def test_make_cancelled_shape():
    ev = make_cancelled("jx", "sess")
    assert ev.event_type == "schedule_cancelled"
    assert ev.job_id == "jx"
    assert ev.owner == "sess"
    assert ev.payload == {}


def test_make_fired_carries_task_id():
    ev = make_fired(_FakeJob(run_count=3), task_id="t1")
    assert ev.event_type == "schedule_fired"
    assert ev.payload["task_id"] == "t1"
    assert ev.payload["run_count"] == 3


def test_make_completed_carries_next_run_at():
    ev = make_completed(_FakeJob(run_count=5, next_run_at=200, enabled=0))
    assert ev.event_type == "schedule_completed"
    assert ev.payload["run_count"] == 5
    assert ev.payload["next_run_at"] == 200
    assert ev.payload["enabled"] is False


def test_sse_serialises():
    ev = SchedulerEvent("schedule_created", "jx", "sess", payload={"k": 1})
    sse = ev.to_sse()
    assert sse.startswith("data: ")
    assert sse.endswith("\n\n")
    assert '"schedule_created"' in sse


# ─── Integration: SchedulerSkill → bus ───────────────────────────────────────


@pytest.fixture
def store(tmp_path: Path):
    s = JobStore(db_path=tmp_path / "sched.db")
    yield s
    s.close()


@pytest.fixture
def isolated_bus(monkeypatch):
    """Swap the module-level singleton for a fresh bus per test so
    prior-test events don't leak in."""
    from src.api import scheduler_bus as sb
    fresh = SchedulerEventBus()
    monkeypatch.setattr(sb, "_bus", fresh)
    return fresh


def test_skill_schedule_emits_created(store, isolated_bus):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(
        name="j", trigger="@daily", owner="sess",
        action_payload={"prompt": "x"},
    )
    events = list(isolated_bus._buffer)
    assert len(events) == 1
    assert events[0].event_type == "schedule_created"
    assert events[0].job_id == job.id


def test_skill_cancel_emits_cancelled(store, isolated_bus):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@daily", owner="sess",
                         action_payload={"prompt": "x"})
    skill.cancel(job.id)
    types = [e.event_type for e in isolated_bus._buffer]
    assert types == ["schedule_created", "schedule_cancelled"]


def test_skill_pause_resume_emits_updated(store, isolated_bus):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@daily", owner="sess",
                         action_payload={"prompt": "x"})
    skill.pause(job.id)
    skill.resume(job.id)
    types = [e.event_type for e in isolated_bus._buffer]
    assert types == ["schedule_created", "schedule_updated", "schedule_updated"]


def test_skill_update_trigger_emits_updated(store, isolated_bus):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@hourly", owner="sess",
                         action_payload={"prompt": "x"})
    skill.update(job.id, trigger="@daily")
    types = [e.event_type for e in isolated_bus._buffer]
    assert types == ["schedule_created", "schedule_updated"]


# ─── Integration: SchedulerEngine → bus ──────────────────────────────────────


def test_engine_tick_emits_fired_and_completed(store, isolated_bus):
    runtime = FakeRuntime()
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(
        name="once", trigger="in 60 seconds", owner="sess",
        action_payload={"prompt": "hi"},
    )
    # Rewind both fields so the one-shot path disables the job.
    store.update(
        job.id,
        next_run_at=int(time.time()) - 1,
        trigger_spec="2020-01-01T00:00:00",
    )

    async def go():
        engine = SchedulerEngine(store, runtime, tick_seconds=0.05)
        engine.start()
        await asyncio.sleep(0.15)
        await engine.stop()
    asyncio.run(go())

    types = [e.event_type for e in isolated_bus._buffer]
    # Expected: created from schedule(), fired + completed from the tick.
    assert "schedule_created" in types
    assert "schedule_fired" in types
    assert "schedule_completed" in types
    # After completed, the job should be disabled.
    completed = [e for e in isolated_bus._buffer if e.event_type == "schedule_completed"][0]
    assert completed.payload["enabled"] is False
