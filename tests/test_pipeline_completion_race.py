"""Tests for pipeline-completion race serialization (PR #445 follow-up).

PR #445 added per-session ``run_task`` serialization but explicitly left
``_run_pipeline_background`` running unsynchronized — that's the
intentional async fan-out for parallel pipelines. The completion writes
inside ``_save_pipeline_result`` still race: when pipelines N and N+1
run concurrently for the same session, their seven ``loki_last_*`` writes
can interleave, and a slower N completing AFTER a faster N+1 will
overwrite N+1's results with stale data.

The fix has two layers:

  * Approach A — wrap ``_save_pipeline_result`` in the same per-session
    ``asyncio.Lock`` used by ``run_task``, so the seven writes land as
    one atomic group.
  * Approach B — allocate a monotonic ``pipeline_generation`` per
    dispatch, check it inside the lock, and skip writes whose
    generation is lower than the recorded ``loki_last_completed_gen``.
    This is what makes "the user-visible bug" (next turn returns the
    older file's name) actually go away, not just become deterministic.

This file exercises:

  * Concurrent same-session saves serialize and land atomically.
  * Cross-session saves do not block each other.
  * A held session lock blocks a save until released.
  * Existing same-session ``run_task`` serialization properties from
    PR #445 still hold; planner+dispatch and save locks don't deadlock.
  * Stale completions are skipped: when generation N completes after
    N+1, N's writes are dropped.
  * In-order completions still both land (last writer wins).
  * Generation counter is per-session (no cross-session collisions).
  * Sessionless / generation-less callers bypass the check (back-compat).
  * Stale-skip never moves ``last_completed_gen`` backwards.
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


# ─── Stale-completion skipping (Approach B: generation stamps) ─────────────


def test_stale_completion_is_skipped(fresh_runtime):
    """Pipeline N dispatched first, N+1 dispatched second. N+1 finishes
    FIRST and writes; then N finishes and tries to overwrite. Without
    the generation check, N's stale completion would clobber N+1's
    result — user-visible as "which file did you just write?" returning
    the older file. With the generation check, N's save is a no-op."""
    runtime = fresh_runtime
    sid = _make_session("stale-skip")

    # Allocate two generations in dispatch order: gen_n first, gen_np1 second.
    gen_n = runtime._allocate_pipeline_generation(sid)
    gen_np1 = runtime._allocate_pipeline_generation(sid)
    assert gen_np1 > gen_n, "Generations must be strictly increasing"

    async def driver():
        # N+1 finishes first.
        await runtime._save_pipeline_result(
            _result_for("newer"), session_id=sid,
            pipeline_generation=gen_np1)
        # Now N finishes (stale) — must be a no-op.
        await runtime._save_pipeline_result(
            _result_for("older"), session_id=sid,
            pipeline_generation=gen_n)

    asyncio.run(driver())

    snapshot = _read_seven(runtime, sid)
    assert _all_match_tag(snapshot, "newer"), (
        f"Stale completion (gen={gen_n}) overwrote fresh result "
        f"(gen={gen_np1}). Snapshot: {snapshot!r}")


def test_in_order_completions_both_land(fresh_runtime):
    """Pipeline N completes first, N+1 completes second. Both should
    land — the later (higher) generation wins, as expected. This is
    the happy path; stale-skip must not block it."""
    runtime = fresh_runtime
    sid = _make_session("in-order")

    gen_n = runtime._allocate_pipeline_generation(sid)
    gen_np1 = runtime._allocate_pipeline_generation(sid)

    async def driver():
        await runtime._save_pipeline_result(
            _result_for("first"), session_id=sid,
            pipeline_generation=gen_n)
        # First save's writes are visible at this point.
        snap_after_first = _read_seven(runtime, sid)
        assert _all_match_tag(snap_after_first, "first"), (
            f"First save did not land: {snap_after_first!r}")
        # Then N+1 completes, overwrites cleanly.
        await runtime._save_pipeline_result(
            _result_for("second"), session_id=sid,
            pipeline_generation=gen_np1)

    asyncio.run(driver())

    snapshot = _read_seven(runtime, sid)
    assert _all_match_tag(snapshot, "second"), (
        f"In-order N+1 save did not win as expected: {snapshot!r}")


def test_generation_counter_is_per_session(fresh_runtime):
    """Two sessions allocate generations independently. Each session's
    counter starts at 1; cross-session generation collisions are not a
    thing because the stale-skip key is also per-session."""
    runtime = fresh_runtime
    sid_a = _make_session("A")
    sid_b = _make_session("B")

    gen_a1 = runtime._allocate_pipeline_generation(sid_a)
    gen_b1 = runtime._allocate_pipeline_generation(sid_b)
    gen_a2 = runtime._allocate_pipeline_generation(sid_a)

    assert gen_a1 == 1 and gen_b1 == 1, (
        f"Each session's counter must start at 1: "
        f"a1={gen_a1}, b1={gen_b1}")
    assert gen_a2 == 2, f"A's counter must increment: a2={gen_a2}"


def test_sessionless_save_skips_generation_check(fresh_runtime):
    """Sessionless calls bypass the generation check entirely — there's
    no shared completion state to protect. Two saves with different
    generations both land in order (last-writer-wins, no skipping)."""
    runtime = fresh_runtime

    # Sessionless allocate returns None; saves with generation=None or
    # session_id=None must both bypass the check.
    assert runtime._allocate_pipeline_generation(None) is None

    async def driver():
        await runtime._save_pipeline_result(
            _result_for("first"), session_id=None,
            pipeline_generation=None)
        await runtime._save_pipeline_result(
            _result_for("second"), session_id=None,
            pipeline_generation=None)

    asyncio.run(driver())

    # Sessionless writes go to the un-namespaced keys.
    snapshot = _read_seven(runtime, None)
    assert _all_match_tag(snapshot, "second"), (
        f"Sessionless saves did not land in order: {snapshot!r}")


def test_save_without_generation_param_still_writes(fresh_runtime):
    """Backward compat: legacy / test callers that don't pass
    pipeline_generation must still land their writes. The skip logic
    only activates when both session_id and pipeline_generation are
    set."""
    runtime = fresh_runtime
    sid = _make_session("legacy")

    # Pre-set last_completed_gen to a high value to make sure a
    # generation-less save still writes (doesn't trip the comparison).
    mem = runtime._get_memory()
    mem.set(runtime._ctx_key("loki_last_completed_gen", sid), 999)

    async def driver():
        await runtime._save_pipeline_result(
            _result_for("legacy"), session_id=sid,
            pipeline_generation=None)

    asyncio.run(driver())

    snapshot = _read_seven(runtime, sid)
    assert _all_match_tag(snapshot, "legacy"), (
        f"Save without pipeline_generation should bypass the skip: "
        f"{snapshot!r}")


def test_stale_skip_does_not_advance_last_completed(fresh_runtime):
    """When a stale completion is skipped, last_completed_gen must NOT
    move backwards. Pipeline N (stale) finishing after N+1 should leave
    last_completed at N+1, not at N. Otherwise a third pipeline N+2
    finishing after wouldn't see N+1's stamp."""
    runtime = fresh_runtime
    sid = _make_session("no-regression")

    gen_n = runtime._allocate_pipeline_generation(sid)
    gen_np1 = runtime._allocate_pipeline_generation(sid)

    mem = runtime._get_memory()
    last_key = runtime._ctx_key("loki_last_completed_gen", sid)

    async def driver():
        await runtime._save_pipeline_result(
            _result_for("newer"), session_id=sid,
            pipeline_generation=gen_np1)
        assert mem.get(last_key) == gen_np1, (
            f"After N+1 save, last_completed should be {gen_np1}, "
            f"got {mem.get(last_key)}")
        # Stale N completion — must not move last_completed backwards.
        await runtime._save_pipeline_result(
            _result_for("older"), session_id=sid,
            pipeline_generation=gen_n)
        assert mem.get(last_key) == gen_np1, (
            f"Stale completion regressed last_completed to "
            f"{mem.get(last_key)}, expected {gen_np1}")

    asyncio.run(driver())
