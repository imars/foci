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
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Tuple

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


_PEER_CLOSE_TAG = "</a2a-peer>"

#: Match any partial `<a2a-peer …>` opening that has been truncated
#: BEFORE the closing `>` (e.g. text ending mid-attribute,
#: `<a2a-peer source="https://exa`). The complete-form `_PEER_OPEN_RE`
#: would not catch these — its regex requires the closing `">`. We
#: strip these partial opens before counting opens/closes; without the
#: strip, a truncated open tag leaves no detectable open (regex 0,
#: count 0) and the seal logic returns the text unchanged, leaking
#: the malformed open into downstream context.
_PEER_PARTIAL_OPEN_RE = re.compile(
    # `<a2a-peer` followed by anything that does NOT contain a `>`
    # all the way to end-of-string. Anchored at end with `\Z` so we
    # only strip the trailing partial, not a complete open earlier
    # in the text.
    r"<a2a-peer\b[^>]*\Z",
    re.IGNORECASE,
)

#: Match any partial close tag (e.g. text ending `</a2a-pe`). Same
#: anchor logic — only catch trailing fragments.
_PEER_PARTIAL_CLOSE_RE = re.compile(
    # Match any prefix of `</a2a-peer>` of length ≥ 2 anchored at
    # end-of-text, but NOT the complete form. Order matters in the
    # alternation so longer prefixes are tried first.
    r"</a2a-peer[^>]*\Z|</a2a-pee?r?\Z|</a2a-pe?\Z|</a2a-?\Z|</a2\Z|</a\Z|</\Z",
    re.IGNORECASE,
)


def seal_envelope_truncation(text: str) -> str:
    """Ensure every ``<a2a-peer source=…>`` opening tag has a matching
    ``</a2a-peer>`` close.

    The trust boundary lives in the envelope's structural marker, not
    in any one byte of peer content — DEVELOPER_GUIDANCE explicitly
    says "the envelope itself is structural — keep it intact". When
    `last_result` gets truncated for storage (`runtime_wrapper`
    `[:1000]`) or display (`loki_planner` `[:800]`), a peer reply
    longer than the cap loses its closing tag. From a parser's
    perspective, every subsequent context section (reflections,
    scheduled jobs, tool results) then renders INSIDE the still-open
    envelope, leaving the LLM with no signal where untrusted region
    ends.

    This helper:
      1. Strips any TRAILING partial open tag (e.g. text ending
         mid-attribute, ``<a2a-peer source="https://exa``) so the
         malformed open is not surfaced to downstream parsers — a
         partial open looks structural to a naive regex but the
         attribute is incomplete and the LLM sees a broken marker.
      2. Strips any TRAILING partial close tag (e.g. ``</a2a-pe``)
         so we don't leave stray bytes after appending a synthetic
         close.
      3. Counts complete open vs close tags. If opens > closes,
         appends one synthetic ``</a2a-peer>`` per stranded opening.

    Idempotent on balanced input. No-op when no envelope is present.
    Cheap — O(text length).
    """
    if not text:
        return text
    # Step 1: strip a trailing partial open. Run BEFORE counting so
    # the count reflects only complete tags.
    text = _PEER_PARTIAL_OPEN_RE.sub("", text)
    # Step 2: strip a trailing partial close (e.g. text ended mid-
    # `</a2a-pe`). Without this, after we append the synthetic close
    # the result reads `…</a2a-pe</a2a-peer>` and a strict parser
    # sees a broken tag prefix.
    text = _PEER_PARTIAL_CLOSE_RE.sub("", text)
    # Step 3: count and balance.
    if "<a2a-peer source=" not in text:
        return text
    opens = len(_PEER_OPEN_RE.findall(text))
    closes = text.count(_PEER_CLOSE_TAG)
    if opens <= closes:
        return text
    # Append one closing tag per stranded opening, on its own line so
    # the wire shape matches `_wrap_with_provenance`'s output (close
    # tag preceded by a newline). Multiple stranded opens is unlikely
    # but the loop costs nothing and keeps the helper robust.
    suffix = ("\n" + _PEER_CLOSE_TAG) * (opens - closes)
    return text + suffix


# ---------------------------------------------------------------------------
# Slug derivation
# ---------------------------------------------------------------------------


def derive_task_slug(
    *,
    session_id: Optional[str],
    backend: str = "claude",
    fresh_session: bool = False,
    fresh_token: Optional[str] = None,
) -> str:
    """Build the ``task_slug`` Loki uses to scope a Developer session.

    Default pattern: ``loki-chat-<session_id>`` for the ``claude``
    backend — one sticky Developer session per Loki conversation,
    which is what most multi-turn flows want (follow-ups continue
    under the same context).

    Backend-encoded forking: when ``backend != "claude"``, the slug
    gets a backend-derived suffix so a switch from claude to a remote
    A2A peer (or vice versa) lands in a SEPARATE session rather than
    silently reusing the prior one with mismatched routing.
    :meth:`DeveloperAgent.find_or_new` matches sessions by exact
    ``task_slug``; without the suffix, ``find_or_new(backend="a2a")``
    on a slug already pinned to a claude session returns the claude
    session and the new ``A2ABackend`` registration becomes a dangling
    side-effect — the peer is never actually reached. Encoding the
    backend in the slug closes that hole automatically and composes
    orthogonally with ``fresh_session``.

    The suffix is a short, stable hash of the backend name so an
    ``a2a:https://peer.example.com/`` backend produces a manageable
    slug shape (``loki-chat-<sid>-b<8 hex chars>``). Hashing avoids
    embedding URL bytes that might contain slashes / colons / spaces
    that downstream paths (`<data_dir>/<slug>/`) can't represent.

    When ``fresh_session=True`` AND a ``fresh_token`` is provided, the
    slug also gets a per-call ``-<token>`` segment so
    ``find_or_new`` returns a NEW session even within the same
    backend — the planner emits ``fresh_session=True`` for clear
    topic shifts.

    ``session_id=None`` (CLI / test paths without a Loki session) gets
    a stable ``loki-chat`` base — the caller is expected to scope its
    own ephemerality.
    """
    import hashlib

    base = f"loki-chat-{session_id}" if session_id else "loki-chat"
    # Default backend has no suffix: keeps the slug shape backwards-
    # compatible with the pre-#483 behavior for the common case.
    if backend and backend != "claude":
        # Short, deterministic suffix. Eight hex chars = 32 bits of
        # entropy, plenty to disambiguate a handful of backend names
        # per Loki conversation without bloating the slug.
        backend_hash = hashlib.sha256(backend.encode("utf-8")).hexdigest()[:8]
        base = f"{base}-b{backend_hash}"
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

    # Pass the RESOLVED backend_name (e.g. "a2a:https://peer.example.com/"
    # for A2A peers, "claude" otherwise) so different peer URLs
    # naturally fork into separate sessions. Same-URL re-dispatches
    # converge on the same backend-suffixed slug → sticky session.
    slug = derive_task_slug(
        session_id=session_id,
        backend=backend_name,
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
    # Coerce every field through str() before .strip()/.lower(): a
    # planner LLM that emits something like {"skill": ["develop"]} or
    # {"backend": 0} would otherwise raise AttributeError on `.strip`,
    # crashing the chat turn with an unhandled 500. The downstream
    # validator (`validate_skill`) catches semantic-level malformations
    # like `skill="['develop']"` cleanly via `InvalidDeveloperAction`,
    # which the runtime surfaces as a user-facing error message.
    def _str_or(default: str, value: Any) -> str:
        if value is None or value == "":
            return default
        return str(value).strip().lower()

    def _str_field_or_none(value: Any) -> Optional[str]:
        if value is None or value == "":
            return None
        return str(value)

    skill = _str_or("develop", action.get("skill"))
    backend = _str_or("claude", action.get("backend"))
    task = "" if action.get("task") in (None, "") else str(action.get("task"))
    a2a_url = _str_field_or_none(action.get("a2a_url"))
    a2a_auth = _str_field_or_none(action.get("a2a_auth_header"))
    fresh = bool(action.get("fresh_session", False))
    return skill, backend, task, a2a_url, a2a_auth, fresh
