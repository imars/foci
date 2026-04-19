"""Todo observation-log emit helper.

Every `replace_todos` call by an agent should emit a `todo_state_change`
event to the task's event bus (and, in the future, the M0 observation
log). This module centralizes that emit so L1 and L2 writers stay tiny
and the payload shape stays consistent.

Payload:
  event_type=todo_state_change
  agent=owner (e.g. "planner", "pa_runtime")
  content=""  (todos live in metadata; keep `content` empty for UI brevity)
  metadata={
    "session_id": str,
    "owner": str,
    "before": list[dict],   # prior todos (may be empty)
    "after":  list[dict],   # normalized todos returned by replace_todos
  }

Intentionally tolerant: if the bus is missing, is already closed, or the
emit raises, we swallow — todo tracking is a UX affordance, never a
pipeline-critical signal.
"""
from __future__ import annotations

from typing import Optional

from src.api.events import PipelineEvent, TaskEventBus


def emit_todo_state_change(
    bus: Optional[TaskEventBus],
    session_id: str,
    before: list,
    after: list,
    owner: str = "",
) -> None:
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
        # Never break a pipeline over a UX affordance emit.
        pass


def write_todos(
    session_id: Optional[str],
    todos: list,
    owner: str = "",
    bus: Optional[TaskEventBus] = None,
) -> Optional[list]:
    """Atomic replace + bus emit. Returns the normalized list or None.

    Convenience wrapper: every L1/L2 site goes through this so the emit
    cannot be forgotten. Missing session_id → no-op (returns None) so
    callers can pass `ctx.session_id` unconditionally without guarding.
    """
    if not session_id:
        return None
    from src.memory.session_store import get_session_store
    store = get_session_store()
    before = store.list_todos(session_id) or []
    try:
        after = store.replace_todos(session_id, todos, owner=owner)
    except ValueError:
        # Invariant violation — caller bug. Log and drop to keep the
        # pipeline running; the UI just won't see this transition.
        import sys
        sys.stdout.write(
            f"⚠️ [todo_events] replace_todos rejected for session "
            f"{session_id}; skipping emit\n"
        )
        sys.stdout.flush()
        return None
    if after is None:
        return None
    emit_todo_state_change(bus, session_id, before, after, owner=owner)
    return after
