"""Tests for pipeline-completion race serialization (PR #445 follow-up).

PR #445 added per-session ``run_task`` serialization but explicitly left
``_run_pipeline_background`` running unsynchronized — that's the
intentional async fan-out for parallel pipelines. The completion writes
inside ``_save_pipeline_result`` still race: when pipelines N and N+1
run concurrently for the same session, their seven ``loki_last_*`` writes
can interleave. Even one out-of-order completion can leave session
memory in a half-N, half-N+1 state where, e.g., ``loki_last_output_path``
points to the new file but ``loki_last_source`` is the old snippet.

The fix wraps ``_save_pipeline_result`` in the same per-session
``asyncio.Lock`` used by ``run_task``. This file exercises:

  * Concurrent same-session saves serialize — the seven fields land as
    one atomic group reflecting whichever save the lock ordered last.
  * Cross-session saves do not block each other.
  * A held session lock blocks a save until released (the lock is the
    actual serialization mechanism, not a coincidence of asyncio
    cooperative scheduling).
  * Existing same-session ``run_task`` serialization properties from
    PR #445 still hold; the planner+dispatch lock and the save lock
    interact without deadlock.
"""

import asyncio
from typing import List

import pytest


@pytest.fixture
def fresh_runtime(tmp_path, monkeypatch):
    """A bare EventEmittingRuntime with isolated session-store state."""
    from src.memory import session_store as ss_mod
    monkeypatch.setattr(
        "src.config.slate.slate_data_dir", lambda: tmp_path, raising=False)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    from src.api.runtime_wrapper import EventEmittingRuntime
    return EventEmittingRuntime()


def _make_session(title: str = "race-test") -> str:
    from src.memory.session_store import get_session_store
    return get_session_store().create(title=title)["id"]


def _result_for(tag: str) -> dict:
    """Build a pipeline result dict with all fields stamped from ``tag``."""
    return {
        "output_file": f"out/{tag}/v1/{tag}.html",
        "task_slug": tag,
        "target_filename": f"{tag}.html",
        "source_code": f"<!-- source for {tag} -->",
        "output_version": 1,
        "sub_project": tag,
        "success": True,
    }


def _read_seven(runtime, session_id):
    """Snapshot the seven session-scoped keys ``_save_pipeline_result``
    writes. Used to verify atomicity (no half-N+half-(N+1) state)."""
    mem = runtime._get_memory()
    return {
        "result": mem.get(
            runtime._ctx_key("loki_last_result", session_id)),
        "source": mem.get(
            runtime._ctx_key("loki_last_source", session_id)),
        "slug": mem.get(
            runtime._ctx_key("loki_last_slug", session_id)),
        "filename": mem.get(
            runtime._ctx_key("loki_last_filename", session_id)),
        "output_path": mem.get(
            runtime._ctx_key("loki_last_output_path", session_id)),
        "version": mem.get(
            runtime._ctx_key("loki_last_version", session_id)),
        "sub_project": mem.get(
            runtime._ctx_key("loki_last_sub_project", session_id)),
    }


def _all_match_tag(snapshot: dict, tag: str) -> bool:
    """All seven fields agree this came from the run identified by ``tag``."""
    return (
        snapshot["slug"] == tag
        and snapshot["filename"] == f"{tag}.html"
        and snapshot["output_path"] == f"out/{tag}/v1/{tag}.html"
        and snapshot["sub_project"] == tag
        and tag in (snapshot["source"] or "")
        and tag in (snapshot["result"] or "")
    )


# ─── Same-session: concurrent saves land atomically ────────────────────────


def test_concurrent_same_session_saves_land_atomically(fresh_runtime):
    """Two concurrent ``_save_pipeline_result`` calls for the same session
    must leave memory reflecting EXACTLY ONE of the two results — never a
    mix of fields from each. The lock ordering picks the deterministic
    winner; the loser's writes have either all landed first (and been
    overwritten) or none landed yet, but the final snapshot is coherent.
    """
    runtime = fresh_runtime
    sid = _make_session()

    result_a = _result_for("alpha")
    result_b = _result_for("bravo")

    async def driver():
        await asyncio.gather(
            runtime._save_pipeline_result(result_a, session_id=sid),
            runtime._save_pipeline_result(result_b, session_id=sid),
        )

    asyncio.run(driver())

    snapshot = _read_seven(runtime, sid)
    assert _all_match_tag(snapshot, "alpha") or _all_match_tag(snapshot, "bravo"), (
        f"Same-session saves left a mixed-field state: {snapshot!r}. "
        f"The lock should have made the seven writes atomic per save.")


def test_save_blocks_while_session_lock_is_held(fresh_runtime):
    """The lock is the real mechanism — not an accident of asyncio
    cooperative scheduling. While another coroutine holds the session
    lock, a save must not write any of its seven fields, and must
    proceed only once the holder releases."""
    runtime = fresh_runtime
    sid = _make_session("held-lock")

    held = asyncio.Event()
    release = asyncio.Event()

    async def holder():
        async with runtime._session_lock(sid):
            held.set()
            await release.wait()

    async def driver():
        holder_task = asyncio.create_task(holder())
        await held.wait()  # lock is now held by `holder`

        save_task = asyncio.create_task(
            runtime._save_pipeline_result(_result_for("late"), session_id=sid))

        # Give the loop a few turns — save must NOT have written anything
        # because the lock is held.
        for _ in range(5):
            await asyncio.sleep(0)
        snapshot = _read_seven(runtime, sid)
        assert all(v in (None, "", 0) for v in snapshot.values()), (
            f"Save wrote fields while another coroutine held the session "
            f"lock: {snapshot!r}. The lock did not gate the save.")

        release.set()
        await holder_task
        await save_task

        snapshot_after = _read_seven(runtime, sid)
        assert _all_match_tag(snapshot_after, "late"), (
            f"After lock release, save did not complete coherently: "
            f"{snapshot_after!r}")

    asyncio.run(driver())


# ─── Cross-session: saves do not block each other ─────────────────────────


def test_cross_session_saves_do_not_block(fresh_runtime):
    """A save for session B must not be gated by session A's lock. Per-
    session locks must not act as a global mutex on completion writes."""
    runtime = fresh_runtime
    sid_a = _make_session("A")
    sid_b = _make_session("B")

    held_a = asyncio.Event()
    release_a = asyncio.Event()

    async def hold_a():
        async with runtime._session_lock(sid_a):
            held_a.set()
            await release_a.wait()

    async def driver():
        hold_task = asyncio.create_task(hold_a())
        await held_a.wait()

        # While A is locked, save for B should complete without waiting.
        await asyncio.wait_for(
            runtime._save_pipeline_result(
                _result_for("bravo"), session_id=sid_b),
            timeout=2.0,
        )

        snap_b = _read_seven(runtime, sid_b)
        assert _all_match_tag(snap_b, "bravo"), (
            f"Cross-session save for B did not complete while A's lock "
            f"was held: {snap_b!r}. The lock has regressed into a "
            f"global mutex.")

        # A's save still works once we release.
        release_a.set()
        await hold_task
        await runtime._save_pipeline_result(
            _result_for("alpha"), session_id=sid_a)

        snap_a = _read_seven(runtime, sid_a)
        assert _all_match_tag(snap_a, "alpha"), (
            f"Save for A did not land after releasing its lock: {snap_a!r}")

    asyncio.run(driver())


def test_concurrent_cross_session_saves_both_land(fresh_runtime):
    """Two saves in flight for DIFFERENT sessions must both land, each
    coherently. No global mutex regression."""
    runtime = fresh_runtime
    sid_a = _make_session("A")
    sid_b = _make_session("B")

    async def driver():
        await asyncio.gather(
            runtime._save_pipeline_result(
                _result_for("alpha"), session_id=sid_a),
            runtime._save_pipeline_result(
                _result_for("bravo"), session_id=sid_b),
        )

    asyncio.run(driver())

    snap_a = _read_seven(runtime, sid_a)
    snap_b = _read_seven(runtime, sid_b)
    assert _all_match_tag(snap_a, "alpha"), (
        f"Session A's seven fields are not coherent: {snap_a!r}")
    assert _all_match_tag(snap_b, "bravo"), (
        f"Session B's seven fields are not coherent: {snap_b!r}")


# ─── No deadlock with run_task lock ─────────────────────────────────────────


def test_save_after_run_task_does_not_deadlock(fresh_runtime, monkeypatch):
    """The save lock and the run_task lock are the SAME asyncio.Lock per
    session. After run_task releases its lock, a subsequent call to
    ``_save_pipeline_result`` for the same session must be able to take
    the lock without self-deadlock or hang. Mirrors the production
    sequence where ``_run_pipeline_background`` (created via
    ``asyncio.create_task`` inside run_task) finishes after run_task
    returns and calls into ``_save_pipeline_result``.
    """
    from src.api.loki_planner import LokiActionPlan
    runtime = fresh_runtime
    sid = _make_session("post-run-task")

    async def fake_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def noop_pipeline(*a, **kw):
        return None

    monkeypatch.setattr(runtime, "_loki_think", fake_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", noop_pipeline)

    async def driver():
        # run_task acquires + releases the session lock around its
        # planner+dispatch. After it returns, the save below must be
        # able to acquire the same lock — a deadlock would hang here.
        await asyncio.wait_for(
            runtime.run_task("first turn", session_id=sid), timeout=5.0)
        await asyncio.wait_for(
            runtime._save_pipeline_result(
                _result_for("post"), session_id=sid),
            timeout=5.0)

    asyncio.run(driver())

    snapshot = _read_seven(runtime, sid)
    assert _all_match_tag(snapshot, "post"), (
        f"Save after run_task did not land coherently: {snapshot!r}")


def test_save_concurrent_with_next_run_task_serializes(fresh_runtime, monkeypatch):
    """Real production race: pipeline N is mid-completion (in
    ``_save_pipeline_result``, holding the session lock) when run_task
    N+1 fires. N+1 must wait for the save to complete before reading
    session memory in ``_load_context``. The save and the next planner
    round share the same lock, so this is automatic — but the test
    pins the property so a future "save lock" / "run_task lock" split
    can't break it silently."""
    from src.api.loki_planner import LokiActionPlan
    runtime = fresh_runtime
    sid = _make_session("save-vs-next-turn")

    seen_loki_last_slug: List[str] = []

    save_started = asyncio.Event()
    save_can_finish = asyncio.Event()

    # We can't add an `await` inside _save_pipeline_result without
    # patching production code, so simulate a slow save by holding the
    # session lock externally — this is what a real save would do
    # while it's running. The next run_task should block on the lock
    # until release, then read coherent state.
    original_save = runtime._save_pipeline_result

    async def slow_save(result, session_id=None):
        async with runtime._session_lock(session_id):
            save_started.set()
            await save_can_finish.wait()
            # Now actually do the writes — must NOT take the lock again
            # (that would self-deadlock); call inner mem.set logic
            # directly via the real save with locking suppressed.
            mem = runtime._get_memory()
            mem.set(runtime._ctx_key("loki_last_slug", session_id),
                    result["task_slug"])
            mem.set(runtime._ctx_key("loki_last_filename", session_id),
                    result["target_filename"])

    async def fake_loki_think(user_prompt, session_id=None, ctx=None,
                              loki_todos=None, plan_review_active=False):
        # By the time the planner runs, the save must have finished —
        # the lock guarantees this. Snapshot the field to verify.
        mem = runtime._get_memory()
        seen_loki_last_slug.append(
            mem.get(runtime._ctx_key("loki_last_slug", session_id)))
        return LokiActionPlan(
            reply="ok", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    async def noop_pipeline(*a, **kw):
        return None

    monkeypatch.setattr(runtime, "_save_pipeline_result", slow_save)
    monkeypatch.setattr(runtime, "_loki_think", fake_loki_think)
    monkeypatch.setattr(runtime, "_run_pipeline_background", noop_pipeline)

    async def driver():
        save_task = asyncio.create_task(
            slow_save(_result_for("first"), session_id=sid))
        await save_started.wait()  # save now holds the lock

        # Kick off the next turn; its planner can't run until the save
        # releases the lock.
        run_task = asyncio.create_task(
            runtime.run_task("second turn", session_id=sid))

        # Give the loop several turns to confirm run_task is parked.
        for _ in range(5):
            await asyncio.sleep(0)
        assert not seen_loki_last_slug, (
            "Next-turn planner ran while a previous save still held "
            "the session lock — read-after-save serialization broken")

        save_can_finish.set()
        await save_task
        await asyncio.wait_for(run_task, timeout=2.0)

    asyncio.run(driver())

    assert seen_loki_last_slug == ["first"], (
        f"Expected next-turn planner to observe the save's writes "
        f"({seen_loki_last_slug!r})")
