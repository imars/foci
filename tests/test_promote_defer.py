"""Tests for EventEmittingRuntime.promote_defer_to_schedule.

Exercises the runtime method directly via a MiniRuntime that wires in
a JobStore + SchedulerSkill + a mock in-memory `SimpleMemory`. Avoids
constructing the full EventEmittingRuntime (heavy).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill


class _MemMock:
    """Drop-in for src.memory.simple_memory.memory — dict-backed."""

    def __init__(self):
        self._d: Dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._d[key] = value


class _MiniRuntime:
    """Enough of EventEmittingRuntime to exercise promote_defer_to_schedule."""

    def __init__(self, store: JobStore, mem: _MemMock):
        self._scheduler_skill = SchedulerSkill(store, min_interval_seconds=1)
        self._mem = mem

    def _get_memory(self):
        return self._mem

    def _ctx_key(self, base: str, session_id: Optional[str] = None) -> str:
        return f"{base}:{session_id}" if session_id else base

    # Bind the real runtime method so we test the actual implementation.
    from src.api.runtime_wrapper import EventEmittingRuntime as _ER
    promote_defer_to_schedule = _ER.promote_defer_to_schedule


@pytest.fixture
def rt(tmp_path: Path):
    store = JobStore(db_path=tmp_path / "sched.db")
    mem = _MemMock()
    yield _MiniRuntime(store, mem)
    store.close()


def _seed_defer(rt: _MiniRuntime, session_id: str, entries: List[Dict]):
    rt._mem.set(f"loki_deferred:{session_id}", list(entries))


# ─── Happy path ──────────────────────────────────────────────────────────────


def test_promote_basic(rt):
    _seed_defer(rt, "session_a", [
        {"agent": "emailer", "task": "draft a reply to Alex"},
        {"agent": "researcher", "task": "read the whitepaper"},
    ])
    job = rt.promote_defer_to_schedule(
        session_id="session_a",
        defer_index=0,
        trigger="tomorrow 9am",
    )
    assert job.owner == "session_a"
    assert job.creator == "loki"
    assert job.action_payload["prompt"] == "emailer: draft a reply to Alex"
    assert job.trigger_type == "once"
    # The promoted entry is removed; the other stays.
    remaining = rt._mem.get("loki_deferred:session_a")
    assert len(remaining) == 1
    assert remaining[0]["task"] == "read the whitepaper"


def test_promote_preserves_order_of_remaining_entries(rt):
    _seed_defer(rt, "s", [
        {"agent": "a", "task": "one"},
        {"agent": "b", "task": "two"},
        {"agent": "c", "task": "three"},
    ])
    rt.promote_defer_to_schedule("s", defer_index=1, trigger="@daily")
    remaining = rt._mem.get("loki_deferred:s")
    assert [e["task"] for e in remaining] == ["one", "three"]


def test_promote_uses_custom_name(rt):
    _seed_defer(rt, "s", [{"agent": "e", "task": "something long " * 20}])
    job = rt.promote_defer_to_schedule(
        "s", defer_index=0, trigger="@daily", name="nightly task",
    )
    assert job.name == "nightly task"


def test_promote_default_name_truncated(rt):
    long = "x" * 200
    _seed_defer(rt, "s", [{"agent": "e", "task": long}])
    job = rt.promote_defer_to_schedule("s", defer_index=0, trigger="@daily")
    assert len(job.name) <= 60


def test_promote_entry_without_agent(rt):
    _seed_defer(rt, "s", [{"task": "just a task, no agent"}])
    job = rt.promote_defer_to_schedule("s", defer_index=0, trigger="@daily")
    assert job.action_payload["prompt"] == "just a task, no agent"


# ─── Error paths ─────────────────────────────────────────────────────────────


def test_promote_out_of_range_raises(rt):
    _seed_defer(rt, "s", [{"agent": "a", "task": "one"}])
    with pytest.raises(IndexError):
        rt.promote_defer_to_schedule("s", defer_index=5, trigger="@daily")


def test_promote_empty_backlog_raises(rt):
    with pytest.raises(IndexError):
        rt.promote_defer_to_schedule("empty_session", defer_index=0, trigger="@daily")


def test_promote_missing_task_raises(rt):
    _seed_defer(rt, "s", [{"agent": "a"}])  # no 'task' field
    with pytest.raises(ValueError, match="task"):
        rt.promote_defer_to_schedule("s", defer_index=0, trigger="@daily")


def test_promote_bad_trigger_bubbles_up(rt):
    from src.scheduler.triggers import TriggerParseError
    _seed_defer(rt, "s", [{"agent": "a", "task": "t"}])
    with pytest.raises(TriggerParseError):
        rt.promote_defer_to_schedule("s", defer_index=0, trigger="nonsense")
    # On failure the defer entry should still be in the backlog (promotion
    # only removes the entry AFTER the scheduler accepts it).
    assert len(rt._mem.get("loki_deferred:s")) == 1
