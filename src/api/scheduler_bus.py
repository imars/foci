"""Global scheduler event bus — streams scheduler state changes to SSE.

The per-task TaskEventBus only carries events for a single task_id. Scheduler
events are cross-task and cross-session (one global tick loop, many jobs),
so they need their own bus.

Consumers: the web UI opens `/api/scheduler/events?cursor=N` and filters by
owner client-side. The backend emits every scheduler event here and does no
fan-out — callers get the full stream and decide what's relevant.

Event types:
  schedule_created    — a new job was inserted
  schedule_updated    — name/trigger/payload changed, paused/resumed, etc.
  schedule_cancelled  — a job was deleted
  schedule_fired      — the tick loop picked a job for dispatch
  schedule_completed  — dispatch returned (after mark_fired settled enabled)

Event payload is always a dict serialisable as JSON. Use the helpers below
(make_*) so the emit sites stay consistent.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator, Dict, Optional


@dataclass
class SchedulerEvent:
    event_type: str
    job_id: str
    owner: str
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_sse(self) -> str:
        data = json.dumps(asdict(self), ensure_ascii=False)
        return f"data: {data}\n\n"


class SchedulerEventBus:
    """Process-wide bus for scheduler state changes.

    Same buffered/cursored pattern as TaskEventBus so SSE reconnects are
    lossless (the frontend resumes from the last cursor). Buffer is bounded
    to keep memory flat — callers that connect "cold" get the tail, not
    the full history.

    Thread-safe: emit() is callable from any thread (scheduler engine
    runs on the asyncio loop thread today, but this is cheap insurance).
    """

    DEFAULT_BUFFER_CAP = 1024

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None,
                 buffer_cap: int = DEFAULT_BUFFER_CAP) -> None:
        self._loop = loop
        self._buffer: list[SchedulerEvent] = []
        self._waiters: list[asyncio.Event] = []
        self._cap = buffer_cap
        # Offset so readers can compute an absolute cursor even after
        # buffer trimming. absolute_index = _offset + local_index.
        self._offset = 0
        self._closed = False

    # ─── Writer side ─────────────────────────────────────────────────────

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Late-bind the event loop once the server is up.

        The bus is typically instantiated at import time (before any loop
        exists), then attached from the FastAPI startup hook.
        """
        self._loop = loop

    def emit(self, event: SchedulerEvent) -> None:
        """Thread-safe emit. Inlines when the caller is already on the
        loop thread so synchronous test flows (and in-loop scheduler
        dispatch) observe the event immediately instead of waiting for
        the next tick."""
        if self._loop is None:
            # Pre-loop: buffer synchronously. Anything emitted before the
            # server starts is kept so SSE replays on first connect.
            self._emit_internal(event)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            # Already on the loop thread — append directly so readers
            # in the same sync chunk see the event.
            self._emit_internal(event)
        else:
            self._loop.call_soon_threadsafe(self._emit_internal, event)

    def _emit_internal(self, event: SchedulerEvent) -> None:
        self._buffer.append(event)
        # Bounded FIFO: trim head and advance absolute offset.
        if len(self._buffer) > self._cap:
            drop = len(self._buffer) - self._cap
            self._buffer = self._buffer[drop:]
            self._offset += drop
        for w in self._waiters:
            w.set()

    def close(self) -> None:
        self._closed = True
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._wake_all)
        else:
            self._wake_all()

    def _wake_all(self) -> None:
        for w in self._waiters:
            w.set()

    # ─── Reader side ─────────────────────────────────────────────────────

    @property
    def next_cursor(self) -> int:
        """Absolute index of the next event that will be appended."""
        return self._offset + len(self._buffer)

    async def iterate(self, from_cursor: int = 0) -> AsyncIterator[SchedulerEvent]:
        """Async generator yielding events from `from_cursor` onward.

        Cursor is absolute (survives buffer trimming). If the client's
        cursor is older than the oldest buffered event, we start from the
        current head — events between the gap are lost (cold reconnect).
        """
        # Clamp to current head if the caller is behind the buffer window.
        pos = max(from_cursor, self._offset)
        waiter = asyncio.Event()
        self._waiters.append(waiter)
        try:
            while True:
                # Drain any buffered events the reader hasn't seen.
                while pos < self._offset + len(self._buffer):
                    local = pos - self._offset
                    if 0 <= local < len(self._buffer):
                        yield self._buffer[local]
                    pos += 1
                if self._closed:
                    return
                waiter.clear()
                await waiter.wait()
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)


# ─── Module-level singleton ──────────────────────────────────────────────────

_bus: Optional[SchedulerEventBus] = None


def get_scheduler_bus() -> SchedulerEventBus:
    """Return the process-wide SchedulerEventBus singleton, creating it
    lazily. The singleton has no loop attached until
    attach_scheduler_bus_loop() is called from FastAPI startup.
    """
    global _bus
    if _bus is None:
        _bus = SchedulerEventBus()
    return _bus


def attach_scheduler_bus_loop(loop: asyncio.AbstractEventLoop) -> None:
    get_scheduler_bus().attach_loop(loop)


# ─── Event constructors ─────────────────────────────────────────────────────


def _job_payload(job) -> Dict[str, Any]:
    """Common compact payload shape for job events."""
    return {
        "name": job.name,
        "trigger_type": job.trigger_type,
        "trigger_spec": job.trigger_spec,
        "next_run_at": job.next_run_at,
        "enabled": bool(job.enabled),
        "run_count": job.run_count,
        "description": job.description,
        "action_type": job.action_type,
    }


def make_created(job) -> SchedulerEvent:
    return SchedulerEvent(
        event_type="schedule_created",
        job_id=job.id,
        owner=job.owner,
        payload=_job_payload(job),
    )


def make_updated(job) -> SchedulerEvent:
    return SchedulerEvent(
        event_type="schedule_updated",
        job_id=job.id,
        owner=job.owner,
        payload=_job_payload(job),
    )


def make_cancelled(job_id: str, owner: str) -> SchedulerEvent:
    return SchedulerEvent(
        event_type="schedule_cancelled",
        job_id=job_id,
        owner=owner,
        payload={},
    )


def make_fired(job, task_id: Optional[str] = None) -> SchedulerEvent:
    return SchedulerEvent(
        event_type="schedule_fired",
        job_id=job.id,
        owner=job.owner,
        payload={
            "name": job.name,
            "run_count": job.run_count,
            "task_id": task_id,
        },
    )


def make_completed(job) -> SchedulerEvent:
    return SchedulerEvent(
        event_type="schedule_completed",
        job_id=job.id,
        owner=job.owner,
        payload={
            "name": job.name,
            "run_count": job.run_count,
            "next_run_at": job.next_run_at,
            "enabled": bool(job.enabled),
        },
    )
