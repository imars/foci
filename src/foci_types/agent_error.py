"""AgentError — typed failure payload (focus_020 inc.1).

A small closed vocabulary of failure kinds, carried on a lightweight
dataclass, replaces the content-grep pattern that downstream agents
and Loki used to need. Classification is pure (no side effects) so
callers can safely invoke it inside exception handlers without worrying
about compounding failures.

Kind vocabulary:
  llm_timeout         — bounded LLM call exceeded its timeout
  tool_error          — a tool call returned a structured error
  validation          — tester / schema validator rejected output
  permission_denied   — permissions.enforce raised PermissionDenied
  resource_exhausted  — rate limit, quota, TPD, disk-full, etc.
  internal            — anything else — NOT retriable
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


# Canonical kind strings. Treat as a closed vocabulary; consumers should
# fail safe (render as 'unknown') rather than parse novel values.
KIND_LLM_TIMEOUT = "llm_timeout"
KIND_TOOL_ERROR = "tool_error"
KIND_VALIDATION = "validation"
KIND_PERMISSION_DENIED = "permission_denied"
KIND_RESOURCE_EXHAUSTED = "resource_exhausted"
KIND_INTERNAL = "internal"

ALL_KINDS = (
    KIND_LLM_TIMEOUT, KIND_TOOL_ERROR, KIND_VALIDATION,
    KIND_PERMISSION_DENIED, KIND_RESOURCE_EXHAUSTED, KIND_INTERNAL,
)

# Retriability defaults per kind. Callers may override via the
# retriable= kwarg; this table reflects the cheapest safe default.
_RETRIABLE_BY_KIND: Dict[str, bool] = {
    KIND_LLM_TIMEOUT: True,
    KIND_TOOL_ERROR: True,
    KIND_VALIDATION: True,
    KIND_PERMISSION_DENIED: False,
    KIND_RESOURCE_EXHAUSTED: True,
    KIND_INTERNAL: False,
}

# Context size ceiling per spec safety_constraint: a chatty error
# context can't bloat the event stream.
_MAX_CONTEXT_CHARS = 4000


@dataclass
class AgentError:
    kind: str
    agent: str
    message: str
    retriable: bool
    context: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_event_metadata(self) -> Dict[str, Any]:
        """Serialise for inclusion in a PipelineEvent.metadata block."""
        # Bound the context payload — we never want a runaway traceback
        # dict to balloon the event stream.
        ctx_repr = _bound_context(self.context)
        return {
            "kind": self.kind,
            "agent": self.agent,
            "retriable": self.retriable,
            "context": ctx_repr,
            # message + timestamp duplicated as dedicated top-level
            # event fields by the caller; we keep them out of metadata
            # to avoid a double-print in the UI.
        }

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _bound_context(ctx: Any) -> Dict[str, Any]:
    """Return a dict no larger than _MAX_CONTEXT_CHARS when serialised."""
    if not isinstance(ctx, dict):
        return {"repr": str(ctx)[:_MAX_CONTEXT_CHARS]}
    out: Dict[str, Any] = {}
    budget = _MAX_CONTEXT_CHARS
    for k, v in ctx.items():
        key = str(k)[:200]
        val = v if isinstance(v, (int, float, bool)) else str(v)
        if isinstance(val, str):
            val = val[: max(0, min(budget, 1000))]
            budget -= len(val) + len(key) + 6  # padding for repr overhead
        out[key] = val
        if budget <= 0:
            out["_truncated"] = True
            break
    return out


def classify_exception(exc: BaseException,
                        agent: str = "",
                        context: Optional[Dict[str, Any]] = None) -> AgentError:
    """Classify an exception into a typed AgentError.

    Never raises — even an input that's not an exception falls through
    to kind='internal' so callers inside `except` blocks never compound.
    """
    kind = KIND_INTERNAL
    message = ""
    try:
        message = str(exc)
    except Exception:
        message = repr(exc)

    # PermissionDenied from focus_013 inc.4
    if type(exc).__name__ == "PermissionDenied":
        kind = KIND_PERMISSION_DENIED
    elif isinstance(exc, TimeoutError):
        kind = KIND_LLM_TIMEOUT
    elif isinstance(exc, ConnectionError):
        kind = KIND_RESOURCE_EXHAUSTED
    elif isinstance(exc, ValueError):
        kind = KIND_VALIDATION
    else:
        # Walk string signatures common in provider responses. Rate
        # limits + quota messages are retriable; TimeoutError subclasses
        # may already be caught above but some libs raise generic
        # exceptions with timeout wording.
        msg_low = (message or "").lower()
        if any(s in msg_low for s in ("rate limit", "quota", "tokens per day",
                                        "tpd", "insufficient_quota", "429")):
            kind = KIND_RESOURCE_EXHAUSTED
        elif "timeout" in msg_low or "timed out" in msg_low:
            kind = KIND_LLM_TIMEOUT
        elif "validation" in msg_low or "invalid" in msg_low:
            kind = KIND_VALIDATION
        elif "tool" in msg_low and ("error" in msg_low or "failed" in msg_low):
            kind = KIND_TOOL_ERROR

    retriable = _RETRIABLE_BY_KIND.get(kind, False)
    return AgentError(
        kind=kind,
        agent=str(agent or ""),
        message=message[:1000],
        retriable=retriable,
        context=dict(context or {}),
    )


def make_validation_error(agent: str, message: str,
                           context: Optional[Dict[str, Any]] = None) -> AgentError:
    """Convenience constructor for the tester-failure path."""
    return AgentError(
        kind=KIND_VALIDATION,
        agent=agent,
        message=message[:1000],
        retriable=True,
        context=dict(context or {}),
    )


def make_tool_error(agent: str, tool: str, message: str,
                     context: Optional[Dict[str, Any]] = None) -> AgentError:
    ctx = {"tool": tool, **(context or {})}
    return AgentError(
        kind=KIND_TOOL_ERROR,
        agent=agent,
        message=message[:1000],
        retriable=True,
        context=ctx,
    )
