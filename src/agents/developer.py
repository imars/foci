# src/agents/developer.py
"""DeveloperAgent — harness for Claude-family CLI agents (Claude Code,
OpenClaude, OpenCode, …) with multi-session support.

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
    agent.invoke("do a thing")  # ephemeral session, returns final stdout
"""

from __future__ import annotations

import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class Backend(Protocol):
    """Protocol every CLI backend must satisfy.

    A backend translates (session_id, prompt, is_first_turn) into a concrete
    CLI invocation. Returning the argv lets DeveloperAgent own subprocess
    execution, so backends stay easy to swap and to mock in tests.
    """

    name: str

    def build_argv(
        self,
        session_id: str,
        is_first_turn: bool,
        system_prompt: Optional[str],
    ) -> List[str]: ...


@dataclass
class OpenClaudeBackend:
    """Backend for the `openclaude` / `claude` CLIs (Claude Code family).

    Both binaries accept the same flags: `--session-id <uuid>` to start a
    new persisted session, `--resume <uuid>` to continue one, and `-p` for
    non-interactive print mode.
    """

    name: str = "openclaude"
    binary: str = "openclaude"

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
class ClaudeBackend(OpenClaudeBackend):
    """Backend for upstream `claude` (Anthropic Claude Code). Same flags."""

    name: str = "claude"
    binary: str = "claude"


@dataclass
class OpenCodeBackend:
    """Stub for the OpenCode CLI. Flag shape differs; flesh out when wired."""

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
    "openclaude": OpenClaudeBackend(),
    "claude": ClaudeBackend(),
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
        default_backend: str = "openclaude",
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
            raise KeyError(f"unknown session_id: {session_id}") from None

    def list_sessions(self) -> List[Session]:
        """Return sessions ordered by most-recently-used first."""
        return sorted(
            self._sessions.values(),
            key=lambda s: s.last_used_at,
            reverse=True,
        )

    def close_session(self, session_id: str) -> None:
        """Drop a session from the local registry. Backend state on disk is
        left intact so the conversation can still be resumed manually if
        needed."""
        self._sessions.pop(session_id, None)

    # -- conversation ------------------------------------------------------

    def send(self, session_id: str, prompt: str) -> str:
        """Send a turn to an existing session and return its stdout."""
        sess = self.get_session(session_id)
        backend = self._backends[sess.backend]
        is_first = sess.turn_count == 0
        argv = backend.build_argv(
            session_id=sess.id,
            is_first_turn=is_first,
            system_prompt=sess.system_prompt,
        )
        out = self._run(argv, prompt, cwd=sess.cwd)
        sess.turn_count += 1
        sess.last_used_at = time.time()
        return out

    def invoke(self, prompt: str) -> str:
        """One-shot convenience: spin up an ephemeral session, send one turn,
        and forget it. Preserves the original single-call semantics."""
        sid = self.new_session()
        try:
            return self.send(sid, prompt)
        finally:
            self.close_session(sid)

    # -- internals ---------------------------------------------------------

    def _run(self, argv: List[str], stdin: str, cwd: Optional[str]) -> str:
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
            return f"[{argv[0]} error] {e.stderr or e.stdout}"
        except subprocess.TimeoutExpired as e:
            return f"[{argv[0]} timeout after {e.timeout}s]"

    def __repr__(self) -> str:
        return (
            f"<DeveloperAgent version=0.2.0 "
            f"backends={sorted(self._backends)} "
            f"sessions={len(self._sessions)}>"
        )
