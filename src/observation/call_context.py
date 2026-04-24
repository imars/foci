# src/observation/call_context.py
"""Per-thread/async call context for `provider_call` telemetry.

LLMWrapper doesn't know *who* invoked it — architect, coder, tester,
assistant chat, or miner. Threading that role through every call site
would touch a dozen files; a contextvar keeps the wrapper oblivious and
lets each caller annotate its own slice of the stack.

Use as:

    from src.observation import call_context
    with call_context(caller="coder", pipeline_task_id=state.get("task_id")) as usage:
        result = llm.invoke(messages)
    # usage["input_tokens"], usage["output_tokens"], usage["provider_calls"]

Anything the wrapper emits inside that block will carry the `caller` and
`pipeline_task_id`. Nested contexts merge — an outer `caller="main_chat"`
plus an inner `pipeline_task_id=...` both survive into the payload. The
yielded dict is an accumulator the wrapper writes into so the caller can
stamp event-level totals on coder_run / tester_verdict without having to
re-query the observation log.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional


_call_context: ContextVar[Dict[str, Any]] = ContextVar(
    "foci_provider_call_context", default={}
)


def get_call_context() -> Dict[str, Any]:
    """Return the active call context (may be empty).

    Returned dict is the live mapping — callers should treat it as
    read-only except for the ``_usage_accumulator`` slot which is
    append-only and shared by design.
    """
    return _call_context.get()


def get_usage_accumulator() -> Optional[Dict[str, Any]]:
    """Return the active usage accumulator, or None outside any context."""
    return _call_context.get().get("_usage_accumulator")


def _new_accumulator() -> Dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "provider_calls": 0,
        "provider": None,      # last provider used (best-effort attribution)
    }


@contextmanager
def call_context(
    *,
    caller: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    pipeline_task_id: Optional[str] = None,
    project_slug: Optional[str] = None,
    sub_project: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Stash call attribution for any `record()` invoked within the block.

    Only non-None args are written — nested contexts inherit the outer
    frame's values unless explicitly overridden. Always restores the
    prior context on exit, even if an exception propagates through the
    caller. Yields a usage accumulator dict that the wrapper increments
    on every successful provider call.

    ``sub_project`` is the M1 multi-page slice tag — the fan-out
    orchestrator in ``_run_multipage_pipeline`` (#370) can wrap each
    inner pipeline invocation in its own context so every
    ``provider_call`` / ``coder_run`` / ``tester_verdict`` deep in the
    agent code carries the page slug without explicit plumbing. The
    ``record()`` entry point auto-looks-up both ``project_slug`` and
    ``sub_project`` from the context when the caller didn't pass them
    explicitly, so LLMWrapper rows (which have no state in scope) get
    stamped too.
    """
    current = dict(_call_context.get())
    if caller is not None:
        current["caller"] = caller
    if session_id is not None:
        current["session_id"] = session_id
    if turn_id is not None:
        current["turn_id"] = turn_id
    if pipeline_task_id is not None:
        current["pipeline_task_id"] = pipeline_task_id
    if project_slug is not None:
        current["project_slug"] = project_slug
    if sub_project is not None:
        current["sub_project"] = sub_project
    # Fresh accumulator per context entry — nested `with call_context`
    # blocks each see their own slice, and the outer frame is restored
    # when this block exits.
    accumulator = _new_accumulator()
    current["_usage_accumulator"] = accumulator
    token = _call_context.set(current)
    try:
        yield accumulator
    finally:
        _call_context.reset(token)
