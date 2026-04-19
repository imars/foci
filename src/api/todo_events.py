"""Todo observation-log emit helper.

Every `replace_todos` call by an agent should emit a `todo_state_change`
event both to the task's SSE bus (live UI updates) and to the session's
sync event_log (persisted history, observation-log mining). Routing
through the runtime's `_emit_to_ctx` gives both for free, so this
module's job is:

  1. Call `SessionStore.replace_todos` (tolerant of invariant violations).
  2. Invoke a caller-supplied `emit` callable with the diff payload.

Payload shape (unchanged):
  event_type=todo_state_change
  agent=owner (e.g. "planner", "pa_runtime")
  content=""  (todos live in metadata; keep `content` empty for UI brevity)
  metadata={
    "session_id": str,
    "owner": str,
    "before": list[dict],   # prior todos (may be empty)
    "after":  list[dict],   # normalized todos returned by replace_todos
  }

Tolerant by design: missing session, missing emit callable, or an
invariant rejection all no-op — todo tracking is a UX affordance, never
a pipeline-critical signal.
"""
from __future__ import annotations

from typing import Callable, Optional

from src.api.events import PipelineEvent, TaskEventBus


EmitFn = Callable[[str, list, list, str], None]


def emit_todo_state_change(
    bus: Optional[TaskEventBus],
    session_id: str,
    before: list,
    after: list,
    owner: str = "",
) -> None:
    """Bus-only emit (no session_log persistence).

    Kept for callers that only have a bus in hand (tests, tools
    operating outside the runtime). Production callers should use
    `write_todos(..., emit=ctx_emit)` so the event also lands in the
    synchronous session event_log.
    """
    if bus is None:
        return
    try:
        bus.emit(PipelineEvent(
            event_type="todo_state_change",
            agent=owner or "system",
            content="",
            metadata={
                "session_id": session_id,
                "owner": owner,
                "before": list(before or []),
                "after": list(after or []),
            },
        ))
    except Exception:
        pass


def write_todos(
    session_id: Optional[str],
    todos: list,
    owner: str = "",
    bus: Optional[TaskEventBus] = None,
    emit: Optional[EmitFn] = None,
) -> Optional[list]:
    """Atomic replace + emit. Returns the normalized list or None.

    Pass `emit` to route the event through a callable with signature
    `(session_id, before, after, owner) -> None` — the runtime supplies
    one that wraps `_emit_to_ctx`, which persists to session event_log
    in addition to the SSE bus. Callers that only have a bus can pass
    `bus=...` instead and the helper emits to the bus only.

    Missing session_id → no-op (returns None) so callers can pass
    `ctx.session_id` unconditionally without guarding.
    """
    if not session_id:
        return None
    from src.memory.session_store import get_session_store
    store = get_session_store()
    before = store.list_todos(session_id) or []
    try:
        after = store.replace_todos(session_id, todos, owner=owner)
    except ValueError:
        import sys
        sys.stdout.write(
            f"⚠️ [todo_events] replace_todos rejected for session "
            f"{session_id}; skipping emit\n"
        )
        sys.stdout.flush()
        return None
    if after is None:
        return None
    if emit is not None:
        try:
            emit(session_id, before, after, owner)
        except Exception:
            pass
    else:
        emit_todo_state_change(bus, session_id, before, after, owner=owner)
    return after
