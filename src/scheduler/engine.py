"""Tick-loop engine that fires due scheduler jobs.

The engine is a single `asyncio.Task` that:
  1. Queries the JobStore for due rows
  2. For each row, computes next_run_at via the trigger (or None for
     one-shots), and atomically records the fire via mark_fired()
     BEFORE dispatching — so a crash mid-tick never double-fires
  3. Dispatches the job by action_type on a new asyncio.Task so slow
     jobs don't stall the tick loop
  4. Sleeps until the next tick

Dispatch is routed through a caller-supplied runtime reference. The
engine never imports EventEmittingRuntime directly — it takes any
object satisfying the RuntimeLike protocol so tests can pass a fake.

Guardrails:
  - min_interval_seconds: interval triggers below this are rejected at
    schedule() time (not in engine — see SchedulerSkill)
  - per_owner_cap: schedule() rejects new jobs above this cap
  - max_generation: jobs created by an in-flight fire are gen = parent+1;
    anything above max_generation (default 2) is rejected
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Protocol

from src.api.scheduler_bus import (
    get_scheduler_bus,
    make_completed,
    make_fired,
)
from src.scheduler.store import Job, JobStore
from src.scheduler.triggers import (
    CronTrigger,
    IntervalTrigger,
    OnceTrigger,
    Trigger,
    parse_trigger,
)

log = logging.getLogger(__name__)


# ─── Runtime protocol ────────────────────────────────────────────────────────


class RuntimeLike(Protocol):
    """Minimal interface the engine needs from the host runtime.

    EventEmittingRuntime satisfies this via its existing methods; tests
    supply a fake with the same shape.
    """

    async def run_task(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        creator: Optional[str] = None,
        generation: int = 1,
    ) -> Optional[str]:
        ...

    def get_skill(self, name: str) -> Any:
        ...

    async def dispatch_agent(
        self,
        agent_name: str,
        prompt: str,
        session_id: Optional[str] = None,
        creator: Optional[str] = None,
        generation: int = 1,
    ) -> Optional[str]:
        ...


# ─── Engine ──────────────────────────────────────────────────────────────────


class SchedulerEngine:
    """Async tick loop that fires due jobs against a RuntimeLike host."""

    def __init__(
        self,
        store: JobStore,
        runtime: RuntimeLike,
        tick_seconds: float = 10.0,
        max_generation: int = 2,
    ) -> None:
        self.store = store
        self.runtime = runtime
        self.tick_seconds = tick_seconds
        self.max_generation = max_generation
        self._task: Optional[asyncio.Task] = None
        self._stopping = False
        # Track in-flight fire tasks so stop() can await them.
        self._inflight: set[asyncio.Task] = set()

    # ─── Lifecycle ───────────────────────────────────────────────────────

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stopping = False
        self._task = asyncio.create_task(self._loop(), name="scheduler-tick")
        log.info("SchedulerEngine started (tick=%.1fs)", self.tick_seconds)

    async def stop(self, wait_inflight: bool = True) -> None:
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if wait_inflight and self._inflight:
            await asyncio.gather(*self._inflight, return_exceptions=True)
        log.info("SchedulerEngine stopped")

    # ─── Tick loop ───────────────────────────────────────────────────────

    async def _loop(self) -> None:
        while not self._stopping:
            try:
                await self._tick()
            except Exception as e:
                log.exception("scheduler tick failed: %s", e)
            try:
                await asyncio.sleep(self.tick_seconds)
            except asyncio.CancelledError:
                break

    async def _tick(self) -> None:
        now = int(time.time())
        due = self.store.due(now)
        if not due:
            return
        for job in due:
            # Compute next fire time BEFORE dispatch to close the race.
            next_ts = self._compute_next(job, fired_at=now)
            settled = self.store.mark_fired(
                job.id, fired_at=now, next_run_at=next_ts
            )
            # Emit fire/complete events for UI consumers. "fired" marks the
            # start of dispatch; "completed" carries the post-settle state
            # so listeners see whether the job disabled itself or rescheduled.
            try:
                bus = get_scheduler_bus()
                bus.emit(make_fired(job))
                if settled is not None:
                    bus.emit(make_completed(settled))
            except Exception:
                log.debug("scheduler bus emit from tick failed", exc_info=True)
            task = asyncio.create_task(
                self._dispatch(job), name=f"scheduler-fire-{job.id}"
            )
            self._inflight.add(task)
            task.add_done_callback(self._inflight.discard)

    def _compute_next(self, job: Job, fired_at: int) -> Optional[int]:
        """Recompute next_run_at for a job that just fired."""
        try:
            trig = _rebuild_trigger(job, now_unix=fired_at)
        except Exception as e:
            log.warning("cannot rebuild trigger for job %s: %s", job.id, e)
            return None
        return trig.next_after(fired_at)

    # ─── Dispatch routing ────────────────────────────────────────────────

    async def _dispatch(self, job: Job) -> None:
        try:
            child_generation = min(job.generation + 1, self.max_generation + 1)
            if job.action_type == "loki_prompt":
                prompt = job.action_payload.get("prompt") or job.description or job.name
                # Positional user_query — EventEmittingRuntime.run_task
                # names its first param user_query, not prompt.
                task_id = await self.runtime.run_task(
                    prompt,
                    session_id=job.owner if job.owner != "system" else None,
                    creator=f"scheduler:{job.id}",
                    generation=child_generation,
                )
                # Re-emit fired with the spawned task_id so the UI can
                # pivot from a schedule_fired event to the new task's
                # SSE stream.
                if task_id:
                    try:
                        get_scheduler_bus().emit(make_fired(job, task_id=task_id))
                    except Exception:
                        log.debug("scheduler bus re-emit (fired w/ task_id) failed",
                                  exc_info=True)
            elif job.action_type == "skill":
                skill_name = job.action_payload.get("skill")
                method = job.action_payload.get("method", "run")
                args = job.action_payload.get("args") or []
                kwargs = job.action_payload.get("kwargs") or {}
                if not skill_name:
                    log.warning("job %s: skill action missing 'skill' field", job.id)
                    return
                skill = self.runtime.get_skill(skill_name)
                if skill is None:
                    log.warning("job %s: skill %r not found", job.id, skill_name)
                    return
                fn = getattr(skill, method, None)
                if fn is None:
                    log.warning("job %s: skill %r has no method %r",
                                job.id, skill_name, method)
                    return
                result = fn(*args, **kwargs)
                if asyncio.iscoroutine(result):
                    await result
            elif job.action_type == "agent":
                agent = job.action_payload.get("agent")
                prompt = job.action_payload.get("prompt") or job.description
                if not agent:
                    log.warning("job %s: agent action missing 'agent' field", job.id)
                    return
                await self.runtime.dispatch_agent(
                    agent_name=agent,
                    prompt=prompt,
                    session_id=job.owner if job.owner != "system" else None,
                    creator=f"scheduler:{job.id}",
                    generation=child_generation,
                )
            elif job.action_type == "shell":
                await self._dispatch_shell(job)
            else:
                log.warning("job %s: unknown action_type %r",
                            job.id, job.action_type)
        except Exception as e:
            log.exception("job %s dispatch failed: %s", job.id, e)

    async def _dispatch_shell(self, job: Job) -> None:
        """Run a shell command for a `shell`-type job.

        Payload: {"command": str, "cwd": Optional[str], "timeout_seconds": int}

        Exit code, stdout, and stderr are logged. A non-zero exit is not an
        exception — the next scheduled run will try again. Timeouts kill the
        process group and log a warning.
        """
        command = job.action_payload.get("command")
        if not command:
            log.warning("job %s: shell action missing 'command' field", job.id)
            return
        cwd = job.action_payload.get("cwd")
        timeout = int(job.action_payload.get("timeout_seconds", 600))

        log.info("job %s: shell fire — cwd=%s timeout=%ds", job.id, cwd, timeout)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            log.warning("job %s: shell command timed out after %ds", job.id, timeout)
            return

        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr = (stderr_b or b"").decode("utf-8", errors="replace")
        # Truncate chatty output so scheduler logs stay readable.
        tail = lambda s: s if len(s) <= 2000 else "…" + s[-2000:]
        if proc.returncode == 0:
            log.info("job %s: shell ok (exit 0)\nstdout: %s", job.id, tail(stdout))
        else:
            log.warning(
                "job %s: shell exit %s\nstdout: %s\nstderr: %s",
                job.id, proc.returncode, tail(stdout), tail(stderr),
            )


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _rebuild_trigger(job: Job, now_unix: int) -> Trigger:
    """Reconstruct a Trigger from the canonical trigger_spec on a Job row.

    For interval triggers, we anchor to the job's created_at so fires stay
    drift-free across restarts. For cron and once we just re-parse.
    """
    if job.trigger_type == "interval":
        seconds = _interval_seconds_from_spec(job.trigger_spec)
        return IntervalTrigger(seconds=seconds, anchor=job.created_at or now_unix)
    return parse_trigger(job.trigger_spec, now_unix=now_unix)


def _interval_seconds_from_spec(spec: str) -> int:
    # Canonical form from IntervalTrigger is "every <N>s"
    parts = spec.strip().lower().split()
    if len(parts) == 2 and parts[0] == "every" and parts[1].endswith("s"):
        try:
            return int(parts[1][:-1])
        except ValueError:
            pass
    raise ValueError(f"bad canonical interval spec: {spec!r}")
