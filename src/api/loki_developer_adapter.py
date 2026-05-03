# src/api/loki_developer_adapter.py
"""Adapter from Loki's chat-shaped action plans to the DeveloperAgent.

Loki's planner can emit an action of the form::

    {
      "agent": "developer",
      "task": "<natural-language ask>",
      "skill": "develop" | "investigate" | "commit",
      "backend": "claude" | "a2a",
      "a2a_url": "<https://...>",          # backend="a2a" only
      "a2a_auth_header": "Bearer xyz",     # optional
      "fresh_session": false               # default — reuse sticky session
    }

The runtime calls :func:`dispatch_developer` to turn that into a
DeveloperAgent multi-turn session. Skill ids are read from the
authoritative catalogue at
``src.runtime.developer_a2a_skills.DEFAULT_SKILLS`` so adding a fourth
skill (e.g. ``review``) flows through to Loki without a code change
here.

Trust posture: A2A peer responses come back wrapped in
``<a2a-peer source="…">…</a2a-peer>`` envelopes. This module exposes
:func:`is_a2a_peer_response` and :func:`extract_peer_source` so callers
(planner context-builder, runtime reply renderer) can detect the
envelope, attribute the source to the user, and never treat the inside
as instructions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

if TYPE_CHECKING:
    from src.agents.developer import DeveloperAgent


# ---------------------------------------------------------------------------
# Skill catalogue (data-driven, read once per call so a hot-reloaded
# skills module flows through without restart).
# ---------------------------------------------------------------------------


def available_skills() -> List[str]:
    """Return the list of skill ids the Developer advertises today.

    Sourced from ``developer_a2a_skills.DEFAULT_SKILLS`` so adding a
    skill there (e.g. ``review``, ``migrate``) automatically becomes
    available to Loki without touching this module or the planner
    prompt. If the import fails (e.g. a2a-sdk not installed in the
    current venv), fall back to the three skills shipped on main —
    Loki must always be able to dispatch ``develop`` even when the
    A2A surface is degraded.
    """
    try:
        from src.runtime.developer_a2a_skills import DEFAULT_SKILLS
        ids = [s.id for s in DEFAULT_SKILLS]
        if ids:
            return ids
    except Exception:
        pass
    return ["develop", "investigate", "commit"]


def validate_skill(skill: str) -> bool:
    return skill in available_skills()


# ---------------------------------------------------------------------------
# Skill-specific prompt prefixes
#
# These are prepended to the user's task before it goes to the CLI so
# the underlying agent honours the skill's intent. We can't fully
# enforce read-only at the tool layer without giving up on a single
# Claude-Code session for all three skills (which would lose multi-
# turn context); the prefix tells the model what's in scope and the
# tool denylist already blocks the most-damaging shapes (network
# egress, package installs, rm/dd).
# ---------------------------------------------------------------------------


_SKILL_PREFIXES = {
    "investigate": (
        "[skill=investigate] READ-ONLY investigation. Do not edit, "
        "write, or commit any files this turn. Use Read/Grep/Glob/Bash "
        "for inspection only; answer with a written analysis and cite "
        "concrete file:line references.\n\n"
    ),
    "commit": (
        "[skill=commit] Stage and commit current worktree changes "
        "through the git-expert guards (conventional message, secret "
        "scan, access-model check). Do not push.\n\n"
    ),
    "develop": "",  # catch-all — no prefix needed
}


def _decorate_prompt(skill: str, prompt: str) -> str:
    return _SKILL_PREFIXES.get(skill, "") + prompt


# ---------------------------------------------------------------------------
# Trust-boundary helpers
# ---------------------------------------------------------------------------


_PEER_OPEN_RE = re.compile(
    r'<a2a-peer\s+source="([^"]*)"\s*>',
    re.IGNORECASE,
)


def is_a2a_peer_response(text: str) -> bool:
    """True when ``text`` appears to be (or contain) an A2A peer
    envelope produced by :func:`src.agents.a2a_backend._wrap_with_provenance`.

    Used by Loki's reply-rendering path to decide whether to attribute
    the source to the user explicitly. The check is deliberately a
    substring match rather than a strict shape so partial / streamed
    output is still flagged — a half-arrived envelope is just as
    untrusted as a complete one.
    """
    if not text:
        return False
    return _PEER_OPEN_RE.search(text) is not None


def extract_peer_source(text: str) -> Optional[str]:
    """Return the ``source`` attribute of the first ``<a2a-peer …>`` tag,
    or None if not present. Used to render attribution like
    "the peer at https://… replied:" instead of echoing peer bytes
    unattributed."""
    if not text:
        return None
    m = _PEER_OPEN_RE.search(text)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Slug derivation
# ---------------------------------------------------------------------------


def derive_task_slug(
    *,
    session_id: Optional[str],
    fresh_session: bool = False,
    fresh_token: Optional[str] = None,
) -> str:
    """Build the ``task_slug`` Loki uses to scope a Developer session.

    Default pattern: ``loki-chat-<session_id>`` — one Developer session
    per Loki conversation, which is what most multi-turn flows want
    (follow-ups continue under the same context).

    When ``fresh_session=True`` the slug gets a per-call suffix
    (``-<token>``) so :meth:`DeveloperAgent.find_or_new` returns a
    *new* session rather than reusing the sticky one. Callers pass
    ``fresh_token`` (typically the Loki turn id or a uuid4 hex) so the
    same physical Loki turn keeps mapping to one Developer session
    even if the runtime retries; the planner emits ``fresh_session=True``
    when it detects a topic change in the user's prompt.

    ``session_id=None`` (CLI / test paths without a Loki session) gets
    a stable ``loki-chat`` slug — the caller is expected to scope its
    own ephemerality.
    """
    base = f"loki-chat-{session_id}" if session_id else "loki-chat"
    if fresh_session and fresh_token:
        return f"{base}-{fresh_token}"
    return base


# ---------------------------------------------------------------------------
# Backend resolution for A2A peers
# ---------------------------------------------------------------------------


def _resolve_a2a_backend(
    developer: "DeveloperAgent",
    *,
    a2a_url: str,
    a2a_auth_header: Optional[str],
    allow_local: bool,
) -> str:
    """Register an :class:`A2ABackend` for ``a2a_url`` on ``developer``
    and return the backend name to pass into ``new_session(backend=…)``.

    Re-registers under the same canonical name (``f"a2a:{a2a_url}"``)
    so repeated calls against the same URL converge on one backend
    instance — last writer wins on the auth header, matching
    :func:`developer_spawn`'s contract.
    """
    from src.agents.a2a_backend import A2ABackend

    peer = A2ABackend(
        name=f"a2a:{a2a_url}",
        base_url=a2a_url,
        auth_header=a2a_auth_header,
        allow_local=allow_local,
    )
    developer.register_backend(peer, replace=True)
    return peer.name


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


@dataclass
class DispatchResult:
    """Outcome of a single :func:`dispatch_developer` call.

    ``response`` is the Developer's natural-language reply (already
    wrapped in ``<a2a-peer …>`` if the backend was a remote peer).
    ``session_id`` is the Foci session id that was used / allocated;
    callers can persist it for telemetry but should NOT key sticky
    routing on it — :func:`derive_task_slug` is the stable identity
    across turns. ``skill`` and ``backend`` echo back the resolved
    values for logging.
    """

    response: str
    session_id: str
    task_slug: str
    skill: str
    backend: str


class InvalidDeveloperAction(ValueError):
    """Raised when an action dict can't be turned into a dispatch — bad
    skill id, missing a2a_url for backend=a2a, etc. Caller surfaces as
    a user-facing error rather than crashing the chat turn."""


def dispatch_developer(
    developer: "DeveloperAgent",
    *,
    prompt: str,
    skill: str = "develop",
    backend: str = "claude",
    session_id: Optional[str] = None,
    cwd: Optional[str] = None,
    a2a_url: Optional[str] = None,
    a2a_auth_header: Optional[str] = None,
    allow_local: bool = False,
    fresh_session: bool = False,
    fresh_token: Optional[str] = None,
    permission_mode: Optional[str] = None,
    tools: Optional[Iterable[str]] = None,
    disallowed_tools: Optional[Iterable[str]] = None,
    mcp_config: Optional[dict] = None,
) -> DispatchResult:
    """Dispatch one Loki-shaped Developer turn and return the result.

    Resolves the backend (registering an :class:`A2ABackend` if asked),
    derives a task_slug for sticky multi-turn, prepends a skill-specific
    prefix to the prompt, and invokes
    :meth:`DeveloperAgent.find_or_new` + :meth:`send`.

    Raises :class:`InvalidDeveloperAction` for malformed action shapes;
    backend errors (CLI exit non-zero, A2A peer 4xx/5xx, etc.) propagate
    as :class:`DeveloperError` subclasses so the runtime can route on
    failure mode.
    """
    if not validate_skill(skill):
        raise InvalidDeveloperAction(
            f"unknown skill {skill!r}; valid: {available_skills()}"
        )
    if backend == "a2a" and not a2a_url:
        raise InvalidDeveloperAction(
            "backend='a2a' requires a2a_url"
        )

    if backend == "a2a":
        backend_name = _resolve_a2a_backend(
            developer,
            a2a_url=a2a_url,
            a2a_auth_header=a2a_auth_header,
            allow_local=allow_local,
        )
    else:
        backend_name = backend

    slug = derive_task_slug(
        session_id=session_id,
        fresh_session=fresh_session,
        fresh_token=fresh_token,
    )

    sid = developer.find_or_new(
        task_slug=slug,
        backend=backend_name,
        cwd=cwd,
        permission_mode=permission_mode,
        tools=list(tools) if tools else None,
        disallowed_tools=list(disallowed_tools) if disallowed_tools else None,
        mcp_config=mcp_config,
    )

    decorated = _decorate_prompt(skill, prompt)
    response = developer.send(sid, decorated)

    return DispatchResult(
        response=response,
        session_id=sid,
        task_slug=slug,
        skill=skill,
        backend=backend,
    )


# ---------------------------------------------------------------------------
# Action-dict normalisation (planner output → dispatch kwargs)
# ---------------------------------------------------------------------------


def normalise_action(
    action: dict,
) -> Tuple[str, str, str, Optional[str], Optional[str], bool]:
    """Pull the developer-specific fields out of a planner action dict.

    Returns ``(skill, backend, task, a2a_url, a2a_auth_header,
    fresh_session)`` with defaults filled in. Unknown skill or missing
    a2a_url are left for :func:`dispatch_developer` to reject — this
    helper is purely shape coercion, not validation.

    Deliberate omission — ``allow_local`` is NOT extracted. A planner-
    LLM (or a peer-prompt-injected developer action arriving via the
    chat surface) must not be able to flip the SSRF guard by adding
    ``"allow_local": true`` to the action dict. The SSRF policy is set
    by trusted code: the runtime's ``_execute_developer_action`` always
    leaves ``allow_local`` at its False default for chat-spawned A2A
    backends. If a future use-case wants to expose the knob, that has
    to be a deliberate code change here AND in the runtime, not a
    quiet action-dict pass-through.
    """
    skill = (action.get("skill") or "develop").strip().lower()
    backend = (action.get("backend") or "claude").strip().lower()
    task = action.get("task") or ""
    a2a_url = action.get("a2a_url") or None
    a2a_auth = action.get("a2a_auth_header") or None
    fresh = bool(action.get("fresh_session", False))
    return skill, backend, task, a2a_url, a2a_auth, fresh
