"""Tests for per-session run_task serialization (PR #443 follow-up).

The plan-review gate (PR #443) surfaced a pre-existing race: concurrent
``run_task`` calls for the same ``session_id`` interleave reads and writes
against session-scoped SimpleMemory keys. The most user-visible
manifestation: two turns racing past the gate both read
``loki_plan_review_active=True``, both clear it, and both dispatch the
pipeline on what the user meant as a single confirmation.

The fix wraps the planner + dispatch portion of ``run_task`` in a
per-session ``asyncio.Lock``. This file exercises the four properties
the lock needs to provide:

  * Same-session calls execute serially.
  * Different-session calls overlap (parallelism preserved).
  * The plan-review gate race specifically: TWO concurrent affirmations
    after a fired gate result in EXACTLY ONE pipeline dispatch.
  * Sessionless calls (no ``session_id``) don't block each other.
"""

import asyncio
from typing import List, Optional

import pytest

from src.api.loki_planner import LokiActionPlan


@pytest.fixture
def fresh_runtime(tmp_path, monkeypatch):
    """A bare EventEmittingRuntime with isolated session-store state.

    Each test gets a clean SimpleMemory + SessionStore so per-session
    locks created in this test's event loop don't conflict with state
    bled from earlier tests.
    """
    from src.memory import session_store as ss_mod
    monkeypatch.setattr(
        "src.config.slate.slate_data_dir", lambda: tmp_path, raising=False)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    from src.api.runtime_wrapper import EventEmittingRuntime
    return EventEmittingRuntime()


def _make_session(title: str = "ser-test") -> str:
    from src.memory.session_store import get_session_store
    return get_session_store().create(title=title)["id"]


# ─── Same-session serialization ─────────────────────────────────────────────


def test_same_session_calls_execute_serially(fresh_runtime, monkeypatch):
    """Two concurrent run_task calls for the SAME session must not overlap
    inside _loki_think. We capture each call's enter/exit timestamps and
    assert no interval overlaps another."""
    runtime = fresh_runtime
    sid = _make_session()

    intervals: List[tuple] = []

    async def slow_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        # Record [enter, exit] window. Sleep yields the loop so a
        # broken lock would let the other coro slip in.
        enter = asyncio.get_event_loop().time()
        await asyncio.sleep(0.05)
        exit_ = asyncio.get_event_loop().time()
        intervals.append((enter, exit_))
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def noop_pipeline(*a, **kw):
        return None

    monkeypatch.setattr(runtime, "_loki_think", slow_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", noop_pipeline)

    async def driver():
        await asyncio.gather(
            runtime.run_task("first turn", session_id=sid),
            runtime.run_task("second turn", session_id=sid),
        )

    asyncio.run(driver())

    assert len(intervals) == 2
    a, b = sorted(intervals, key=lambda iv: iv[0])
    # Second interval must START at or after the first's END — strict
    # serialization, no interleaving.
    assert b[0] >= a[1] - 1e-3, (
        f"same-session calls overlapped: first=({a[0]:.4f}, {a[1]:.4f}) "
        f"second=({b[0]:.4f}, {b[1]:.4f}) — lock did not serialize")


# ─── Cross-session parallelism ──────────────────────────────────────────────


def test_different_session_calls_overlap(fresh_runtime, monkeypatch):
    """Two concurrent run_task calls for DIFFERENT sessions must overlap.
    Per-session locks must not act as a global mutex."""
    runtime = fresh_runtime
    sid_a = _make_session("A")
    sid_b = _make_session("B")

    intervals: List[tuple] = []

    async def slow_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        enter = asyncio.get_event_loop().time()
        await asyncio.sleep(0.05)
        exit_ = asyncio.get_event_loop().time()
        intervals.append((enter, exit_))
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def noop_pipeline(*a, **kw):
        return None

    monkeypatch.setattr(runtime, "_loki_think", slow_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", noop_pipeline)

    async def driver():
        await asyncio.gather(
            runtime.run_task("turn for A", session_id=sid_a),
            runtime.run_task("turn for B", session_id=sid_b),
        )

    asyncio.run(driver())

    assert len(intervals) == 2
    a, b = sorted(intervals, key=lambda iv: iv[0])
    # Cross-session: second interval starts BEFORE the first finishes.
    assert b[0] < a[1], (
        f"different-session calls did not overlap: "
        f"a=({a[0]:.4f}, {a[1]:.4f}) b=({b[0]:.4f}, {b[1]:.4f}) — "
        f"per-session lock leaked into a global mutex")


# ─── Plan-review gate race ──────────────────────────────────────────────────


def test_plan_review_gate_dispatches_pipeline_exactly_once(
        fresh_runtime, monkeypatch):
    """The pre-#444 race: turn 2 fires the gate (sets
    ``loki_plan_review_active=True``), then two concurrent "yes" turns 3
    arrive (user double-tap, multi-tab, replay). Without serialization,
    BOTH read the flag as True, both dispatch the pipeline, and the user
    gets two builds on what they meant as one confirmation.

    With serialization, the second turn waits, sees the flag has been
    cleared, and stays in chat shape — exactly ONE pipeline dispatch."""
    runtime = fresh_runtime
    sid = _make_session("gate-race")

    # Seed loki-owned todos as if turn 1 emitted them.
    from src.api.todo_events import write_todos
    write_todos(sid, [
        {"content": "Tighten researcher temperature from 0.7 to 0.3",
         "status": "pending", "owner": "loki"},
    ], owner="loki")

    # Turn 2 fired the gate — flag is True coming into both racing turns.
    runtime._set_plan_review_active(sid, True)
    assert runtime._load_plan_review_active(sid) is True

    pipeline_calls: List[str] = []

    async def fake_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        # The runtime reads plan_review_active BEFORE calling this. To
        # simulate the race, yield the loop here so the other coroutine
        # would (without locking) get its own pre-think snapshot of the
        # flag and also see plan_review_active=True. With the lock in
        # place, the second coroutine waits OUTSIDE _loki_think entirely
        # and reads the flag only after the first completes — finding
        # it cleared.
        await asyncio.sleep(0.02)
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def fake_pipeline(pipeline_query, task_id, ctx, task_start,
                            **kwargs):
        pipeline_calls.append(pipeline_query)

    monkeypatch.setattr(runtime, "_loki_think", fake_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", fake_pipeline)

    async def driver():
        # Two concurrent "yes" turns — the gate-race scenario.
        await asyncio.gather(
            runtime.run_task("yes", session_id=sid),
            runtime.run_task("yes", session_id=sid),
        )

    asyncio.run(driver())

    assert len(pipeline_calls) == 1, (
        f"expected exactly one pipeline dispatch from a single gate "
        f"confirmation; got {len(pipeline_calls)}: {pipeline_calls!r}. "
        f"The plan-review gate race regressed.")
    # Flag was cleared — the second turn saw a chat-only state.
    assert runtime._load_plan_review_active(sid) is False


# ─── Sessionless calls do not block each other ──────────────────────────────


def test_sessionless_calls_do_not_block_each_other(fresh_runtime, monkeypatch):
    """run_task calls without a session_id (CLI / ad-hoc invocations)
    have no shared state to protect, so they must not be serialized."""
    runtime = fresh_runtime

    intervals: List[tuple] = []

    async def slow_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        enter = asyncio.get_event_loop().time()
        await asyncio.sleep(0.05)
        exit_ = asyncio.get_event_loop().time()
        intervals.append((enter, exit_))
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def noop_pipeline(*a, **kw):
        return None

    monkeypatch.setattr(runtime, "_loki_think", slow_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", noop_pipeline)

    async def driver():
        await asyncio.gather(
            runtime.run_task("ad-hoc one"),
            runtime.run_task("ad-hoc two"),
        )

    asyncio.run(driver())

    assert len(intervals) == 2
    a, b = sorted(intervals, key=lambda iv: iv[0])
    assert b[0] < a[1], (
        f"sessionless calls were serialized: "
        f"a=({a[0]:.4f}, {a[1]:.4f}) b=({b[0]:.4f}, {b[1]:.4f}) — "
        f"the lock should be a no-op when session_id is None")


# ─── Lock registry housekeeping ─────────────────────────────────────────────


def test_lock_registry_reuses_per_session(fresh_runtime):
    """Sanity: repeated calls for the same session use the SAME lock."""
    runtime = fresh_runtime

    async def driver():
        sid = _make_session("reuse")
        async with runtime._session_lock(sid):
            first = runtime._session_locks[sid]
        async with runtime._session_lock(sid):
            second = runtime._session_locks[sid]
        return first, second

    first, second = asyncio.run(driver())
    assert first is second


def test_lock_registry_soft_caps_idle_entries(fresh_runtime):
    """When the registry hits ``_SESSION_LOCKS_CAP``, opportunistic
    eviction trims one idle entry to make room. Held locks are never
    evicted, so the cap is a soft ceiling."""
    runtime = fresh_runtime
    runtime._SESSION_LOCKS_CAP = 3  # Shrink for test ergonomics.

    async def driver():
        # Fill the registry past its cap.
        for sid in ("a", "b", "c"):
            async with runtime._session_lock(sid):
                pass
        assert len(runtime._session_locks) == 3
        # New session triggers eviction of one idle entry.
        async with runtime._session_lock("d"):
            pass
        assert len(runtime._session_locks) == 3
        assert "d" in runtime._session_locks

    asyncio.run(driver())
