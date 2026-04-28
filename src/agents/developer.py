# src/agents/developer.py
"""DeveloperAgent — harness for Claude Code and other Claude-family CLI
agents (OpenClaude, OpenCode, …) with multi-session support.

The agent maintains a registry of named sessions, each backed by a
CLI-managed conversation (the underlying tool persists conversation state
keyed by UUID; this module owns Foci-side metadata and routes the right
flags on each turn).

Public surface:
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="...", cwd="/path/to/repo")
    agent.send(sid, "first user turn")
    agent.send(sid, "follow-up turn")
    agent.list_sessions()
    agent.close_session(sid)

Backwards-compatible one-shot:
    agent.invoke("do a thing")  # ephemeral session; returns stdout, or a
                                # stringified error message on failure.

CLI failures from `send()` raise `DeveloperError` subclasses
(`BackendCalledProcessError`, `BackendTimeoutError`) so an autonomous
caller can route on the failure mode.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DeveloperError(RuntimeError):
    """Base class for DeveloperAgent failures."""


class UnknownSessionError(DeveloperError, KeyError):
    """Raised when a session_id isn't in the registry. Subclasses KeyError
    so callers using `except KeyError` keep working."""


@dataclass
class BackendCalledProcessError(DeveloperError):
    """The CLI exited non-zero. Carries enough context for the caller to
    decide between retry, fallback, or escalation."""

    binary: str
    returncode: int
    stderr: str
    stdout: str
    session_id: Optional[str] = None

    def __str__(self) -> str:  # noqa: D401
        tail = (self.stderr or self.stdout or "").strip()
        return f"{self.binary} exited {self.returncode}: {tail}"


@dataclass
class BackendTimeoutError(DeveloperError):
    """The CLI didn't return within the configured timeout."""

    binary: str
    timeout: float
    session_id: Optional[str] = None

    def __str__(self) -> str:  # noqa: D401
        return f"{self.binary} timed out after {self.timeout}s"


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class Backend(Protocol):
    """Protocol every CLI backend must satisfy.

    A backend translates (session_id, is_first_turn, system_prompt) into a
    concrete argv. DeveloperAgent owns subprocess execution, so backends
    stay easy to swap and to mock. Note that `cwd` is currently routed
    only to subprocess; if a backend ever needs to surface it as an argv
    flag (e.g. `--workdir`), extend this signature.
    """

    name: str

    def build_argv(
        self,
        session_id: str,
        is_first_turn: bool,
        system_prompt: Optional[str],
    ) -> List[str]: ...


@dataclass
class ClaudeFamilyBackend:
    """Backend for Claude Code and its compatible siblings (Claude Code,
    OpenClaude, …) — anything that accepts `--session-id <uuid>` /
    `--resume <uuid>` / `-p` with the same flag shape.

    Differs from sibling backends only by binary name; instantiate one
    per binary instead of subclassing.
    """

    name: str
    binary: str

    def build_argv(
        self,
        session_id: str,
        is_first_turn: bool,
        system_prompt: Optional[str],
    ) -> List[str]:
        argv: List[str] = [self.binary, "-p"]
        if is_first_turn:
            argv += ["--session-id", session_id]
            if system_prompt:
                argv += ["--system-prompt", system_prompt]
        else:
            argv += ["--resume", session_id]
        return argv


@dataclass
class OpenCodeBackend:
    """Stub for the OpenCode CLI. Flag shape differs from Claude-family;
    flesh out when wired."""

    name: str = "opencode"
    binary: str = "opencode"

    def build_argv(
        self,
        session_id: str,
        is_first_turn: bool,
        system_prompt: Optional[str],
    ) -> List[str]:
        raise NotImplementedError(
            "OpenCodeBackend.build_argv is not implemented yet — "
            "add CLI flag mapping when integrating."
        )


_DEFAULT_BACKENDS: Dict[str, Backend] = {
    "claude": ClaudeFamilyBackend(name="claude", binary="claude"),
    "openclaude": ClaudeFamilyBackend(name="openclaude", binary="openclaude"),
    "opencode": OpenCodeBackend(),
}


# ---------------------------------------------------------------------------
# Session model
# ---------------------------------------------------------------------------


@dataclass
class Session:
    id: str
    backend: str
    cwd: Optional[str] = None
    system_prompt: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    turn_count: int = 0
    metadata: Dict[str, object] = field(default_factory=dict)
    # Strictly increasing per-agent counter, set by DeveloperAgent on each
    # turn. Used for ordering when wall-clock timestamps tie.
    _seq: int = 0


# ---------------------------------------------------------------------------
# DeveloperAgent
# ---------------------------------------------------------------------------


class DeveloperAgent:
    """Multi-session harness for Claude-family CLI agents.

    Sessions are kept in an in-process registry; the underlying CLI persists
    the actual conversation state via its own session store. Pass a custom
    `backends` mapping to inject mocks or alternative binaries in tests.
    """

    def __init__(
        self,
        backends: Optional[Dict[str, Backend]] = None,
        default_backend: str = "claude",
        timeout: Optional[float] = 300.0,
    ) -> None:
        self._backends: Dict[str, Backend] = dict(backends or _DEFAULT_BACKENDS)
        if default_backend not in self._backends:
            raise ValueError(
                f"default_backend {default_backend!r} not in backends "
                f"{sorted(self._backends)}"
            )
        self._default_backend = default_backend
        self._timeout = timeout
        self._sessions: Dict[str, Session] = {}
        self._turn_seq: int = 0

    # -- session lifecycle -------------------------------------------------

    def new_session(
        self,
        system_prompt: Optional[str] = None,
        cwd: Optional[str] = None,
        backend: Optional[str] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> str:
        """Allocate a new session and return its id."""
        backend_name = backend or self._default_backend
        if backend_name not in self._backends:
            raise ValueError(f"unknown backend: {backend_name}")
        sid = str(uuid.uuid4())
        self._sessions[sid] = Session(
            id=sid,
            backend=backend_name,
            cwd=cwd,
            system_prompt=system_prompt,
            metadata=dict(metadata or {}),
        )
        return sid

    def get_session(self, session_id: str) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise UnknownSessionError(
                f"unknown session_id: {session_id}"
            ) from None

    def list_sessions(self) -> List[Session]:
        """Return sessions ordered by most-recently-used first.

        Ordering uses a strictly increasing per-agent counter (`_seq`) so
        sessions touched in the same wall-clock tick still order
        deterministically. Untouched sessions sort by creation order.
        """
        return sorted(
            self._sessions.values(),
            key=lambda s: (s._seq, s.created_at),
            reverse=True,
        )

    def close_session(self, session_id: str) -> None:
        """Drop a session from the local registry. Backend state on disk is
        left intact so the conversation can still be resumed manually if
        needed."""
        self._sessions.pop(session_id, None)

    # -- conversation ------------------------------------------------------

    def send(self, session_id: str, prompt: str) -> str:
        """Send a turn to an existing session and return its stdout.

        Raises `BackendCalledProcessError` on non-zero CLI exit, or
        `BackendTimeoutError` if the CLI doesn't return within the
        configured timeout.
        """
        sess = self.get_session(session_id)
        backend = self._backends[sess.backend]
        is_first = sess.turn_count == 0
        argv = backend.build_argv(
            session_id=sess.id,
            is_first_turn=is_first,
            system_prompt=sess.system_prompt,
        )
        out = self._run(argv, prompt, cwd=sess.cwd, session_id=sess.id)
        sess.turn_count += 1
        sess.last_used_at = time.time()
        self._turn_seq += 1
        sess._seq = self._turn_seq
        return out

    def invoke(self, prompt: str) -> str:
        """One-shot convenience: spin up an ephemeral session, send one turn,
        and forget it. Catches CLI failures and returns them as a string so
        callers that don't want to handle exceptions still work."""
        sid = self.new_session()
        try:
            return self.send(sid, prompt)
        except DeveloperError as e:
            return f"[{type(e).__name__}] {e}"
        finally:
            self.close_session(sid)

    # -- internals ---------------------------------------------------------

    def _run(
        self,
        argv: List[str],
        stdin: str,
        cwd: Optional[str],
        session_id: Optional[str],
    ) -> str:
        try:
            result = subprocess.run(
                argv,
                input=stdin,
                text=True,
                capture_output=True,
                check=True,
                cwd=cwd,
                timeout=self._timeout,
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            raise BackendCalledProcessError(
                binary=argv[0],
                returncode=e.returncode,
                stderr=e.stderr or "",
                stdout=e.stdout or "",
                session_id=session_id,
            ) from e
        except subprocess.TimeoutExpired as e:
            raise BackendTimeoutError(
                binary=argv[0],
                timeout=float(e.timeout) if e.timeout is not None else 0.0,
                session_id=session_id,
            ) from e

    def __repr__(self) -> str:
        return (
            f"<DeveloperAgent version=0.2.0 "
            f"backends={sorted(self._backends)} "
            f"sessions={len(self._sessions)}>"
        )
