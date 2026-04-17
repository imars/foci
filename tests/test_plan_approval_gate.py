"""Tests for plan-approval gate (focus_013 increment 3)."""
import threading
import time
from unittest.mock import MagicMock

import pytest


def _build_wrapper(monkeypatch, proactivity: int = 1, gate_cfg=None):
    """Instantiate EventEmittingRuntime bypassing the LLM bootstrap."""
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()
    rt._proactivity = proactivity

    if gate_cfg is not None:
        monkeypatch.setattr(rt, "_plan_gate_config",
                            lambda: gate_cfg)

    ctx = TaskContext(bus=MagicMock(spec=TaskEventBus), task_id="t1")
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx


def _events_of(ctx, *types):
    return [e for e in ctx.event_log if e["event_type"] in types]


# --- flag off is a true no-op ---

def test_flag_off_is_noop(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=1,
                              gate_cfg={"enabled": False, "timeout_s": 60})
    rt._maybe_enforce_plan_approval({}, {"build_steps": [1, 2, 3]})
    # No plan events emitted, no state mutation.
    assert _events_of(ctx, "plan_pending", "plan_approved", "plan_timeout") == []
    assert ctx.plan_approved.is_set() is False
    assert ctx.plan_timeout is False


# --- proactivity >= 2 auto-approves with audit ---

def test_flag_on_active_proactivity_auto_approves(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=2,
                              gate_cfg={"enabled": True, "timeout_s": 60})
    rt._maybe_enforce_plan_approval({}, {"build_steps": [1]})
    approvals = _events_of(ctx, "plan_approved")
    assert len(approvals) == 1
    assert approvals[0]["metadata"]["auto"] is True
    assert approvals[0]["metadata"]["proactivity"] == 2
    # No pending event — the gate never paused.
    assert _events_of(ctx, "plan_pending") == []


def test_flag_on_root_proactivity_auto_approves(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=3,
                              gate_cfg={"enabled": True, "timeout_s": 60})
    rt._maybe_enforce_plan_approval({}, {"build_steps": [1]})
    assert len(_events_of(ctx, "plan_approved")) == 1


# --- proactivity <= 1 pauses, unblocks on ack ---

def test_flag_on_reactive_pauses_until_approval(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=1,
                              gate_cfg={"enabled": True, "timeout_s": 5})
    state = {}

    # Fire the approval from a helper thread after a short delay,
    # simulating the POST /api/tasks/{id}/plan/approve endpoint.
    def ack_later():
        time.sleep(0.3)
        ctx.plan_approved.set()

    threading.Thread(target=ack_later, daemon=True).start()

    started = time.time()
    rt._maybe_enforce_plan_approval(state, {"build_steps": [1, 2]})
    elapsed = time.time() - started

    assert 0.2 < elapsed < 2.0  # waited but was unblocked before timeout
    pending = _events_of(ctx, "plan_pending")
    approved = _events_of(ctx, "plan_approved")
    assert len(pending) == 1
    assert pending[0]["metadata"]["proactivity"] == 1
    assert len(approved) == 1
    assert approved[0]["metadata"]["auto"] is False
    assert state.get("plan_approval_timeout") in (None, False)


# --- timeout path archives cleanly ---

def test_flag_on_reactive_times_out_and_archives(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=0,
                              gate_cfg={"enabled": True, "timeout_s": 1})
    state = {}

    started = time.time()
    rt._maybe_enforce_plan_approval(state, {"build_steps": [1]})
    elapsed = time.time() - started

    # Waited the configured timeout (not the default 600s).
    assert 0.9 < elapsed < 3.0
    assert len(_events_of(ctx, "plan_timeout")) == 1
    assert ctx.plan_timeout is True
    assert state.get("plan_approval_timeout") is True
    assert state.get("next_role") == "END"


# --- ack fires only when flag is on ---

def test_plan_approved_event_is_reset_each_pass(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch, proactivity=2,
                              gate_cfg={"enabled": True, "timeout_s": 60})
    # Pre-set the event from a previous run — the gate must clear it
    # before waiting so re-plans don't spuriously continue.
    ctx.plan_approved.set()
    rt._maybe_enforce_plan_approval({}, {"build_steps": [1]})
    # After auto-approve branch the event is re-set; after inc.3 we
    # clear at the top, then proactivity>=2 bypasses the wait. The
    # key invariant: the pending-phase path wouldn't see a stale True.
    # Verify directly by rerunning at proactivity 0 with ack arriving:
    rt._proactivity = 0
    ctx.plan_approved.set()
    # When run at proactivity 0, the gate clears the event first, so
    # the wait() blocks for real timeout — we use a tiny timeout so
    # this test runs fast.
    monkeypatch.setattr(rt, "_plan_gate_config",
                        lambda: {"enabled": True, "timeout_s": 0.3})
    state = {}
    started = time.time()
    rt._maybe_enforce_plan_approval(state, {"build_steps": [1]})
    elapsed = time.time() - started
    # Should have waited the full 0.3s timeout — proves the event
    # was cleared before wait().
    assert elapsed >= 0.25
