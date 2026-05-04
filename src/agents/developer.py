# src/agents/developer.py
"""DeveloperAgent — harness for Claude Code and other Claude-family CLI
agents (OpenClaude, OpenCode, …) with multi-session support.

The agent maintains a registry of named sessions, each backed by a
CLI-managed conversation (the underlying tool persists conversation state
keyed by UUID; this module owns Foci-side metadata and routes the right
flags on each turn).

Public surface:
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="...", cwd="/path/to/repo",
                            task_slug="rubiks-cube")
    agent.send(sid, "first user turn")
    agent.send(sid, "follow-up turn")
    agent.list_sessions()
    agent.close_session(sid)

Backwards-compatible one-shot:
    agent.invoke("do a thing")  # ephemeral session; returns stdout, or a
                                # stringified error message on failure.
                                # **kwargs are forwarded to new_session().

CLI failures from `send()` raise `DeveloperError` subclasses
(`BackendCalledProcessError`, `BackendTimeoutError`,
`BackendCancelledError`) so an autonomous caller can route on the
failure mode.

Optional disk persistence: pass `data_dir=...` to persist sessions under
`<data_dir>/<task_slug>/<session-id>.json`. Sessions without a task_slug
land in `<data_dir>/_no_task/`. Closed sessions move to `_archive/`
rather than being deleted (per Foci's session-retention rule).
"""

from __future__ import annotations

import asyncio
import inspect as _inspect
import itertools
import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
)

from src.runtime.sandbox import NullSandbox, Sandbox


# Closure handed to a backend's `send()` so it can run an argv against
# the agent's sandbox/timeout/env without depending on DeveloperAgent
# directly. Signature: (argv, stdin) -> stdout. Sandbox wrapping, cwd,
# env_extra (FOCI_DEVELOPER_NESTING_DEPTH), and timeout are all baked
# into the closure by `DeveloperAgent.send` per turn. Backends that
# don't run subprocesses (e.g. A2ABackend) simply ignore this argument.
RunArgvFn = Callable[[List[str], str], str]


# Streaming sibling of `RunArgvFn`. Spawns the sandbox-wrapped argv via
# `asyncio.create_subprocess_exec` and yields stdout chunks as they
# arrive. Same sandbox/env/cwd contract as `RunArgvFn` — the closure
# baked by `DeveloperAgent.send_stream` shares its argv-wrap + env-build
# helper with `_run`, so streaming and sync turns inherit identical
# sandbox semantics. Raises `BackendCalledProcessError` on rc != 0
# (with stderr buffered to process exit) and `BackendTimeoutError` on
# timeout (with explicit child reap). Backends that don't model their
# work as a subprocess (e.g. `A2ABackend`) ignore this argument.
RunArgvStreamFn = Callable[[List[str], str], AsyncIterator[str]]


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


@dataclass
class BackendCancelledError(DeveloperError):
    """The CLI was killed because `DeveloperAgent.cancel(session_id)`
    was invoked (e.g. by the A2A executor's `cancel()` hook). Distinct
    from `BackendCalledProcessError` so the executor can distinguish
    operator-initiated cancellation from a legitimate non-zero exit:
    the cancel path already emitted a CANCELED status update on the
    wire, so swallowing this exception in the executor avoids a
    double-status (CANCELED + FAILED) for the same task."""

    binary: str
    session_id: Optional[str] = None

    def __str__(self) -> str:  # noqa: D401
        return f"{self.binary} cancelled"


#: Grace period (seconds) given to a child after SIGTERM before SIGKILL,
#: and after SIGKILL before we move on. Two seconds covers any well-
#: behaved CLI flushing stdout and exiting; past that the OS reaps
#: eventually. Used by both `cancel()` (signal path) and `_run`'s
#: timeout path (to reap the child after kill). Single constant so a
#: future tuning of the grace doesn't drift across three call sites.
_CHILD_REAP_GRACE_S: float = 2.0


class _SpawningSentinel:
    """Placeholder registered in `_inflight[session_id]` while a
    subprocess is being spawned (between `_run`/`_run_stream`'s
    `_inflight[sid] = SENTINEL` and the actual `Popen()` /
    `await create_subprocess_exec(...)` returning). A `cancel()` call
    arriving during the spawn window finds the sentinel rather than a
    bare `None`, sets `_cancelled[sid]=True`, and returns True. The
    runner re-checks the flag immediately after spawn completes and
    SIGTERMs the just-spawned proc instead of running it to
    completion. Closes the soundness gap where pre-streaming
    `cancel(sid) is False` meant "no work in flight" but post-
    streaming could mean "child PID exists but isn't visible to me
    yet" — a 10-100ms window during `create_subprocess_exec` on
    macOS.
    """

    __slots__ = ()


#: Singleton sentinel — no per-call allocation, identity comparison
#: works (`proc is _SPAWNING`).
_SPAWNING: _SpawningSentinel = _SpawningSentinel()


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """One streaming chunk from a Developer turn.

    Phase 1 (this PR) yields exactly one Chunk per turn — the full sync
    response, lifted into the Chunk type. Phase 2 (CLI streaming) and
    Phase 4 (A2A streaming) replace per-backend with real incremental
    yield. `kind` is a forward-compat hatch for future event types
    (tool_use, status, …); today every chunk is "text".
    """

    text: str
    kind: str = "text"


async def default_send_stream(
    backend: "Backend",
    session: "Session",
    prompt: str,
    run_argv: RunArgvFn,
) -> AsyncIterator[str]:
    """Phase-1 fallback shared by every concrete backend's `send_stream`.

    Runs the backend's sync `send` on a worker thread (so the event loop
    stays free) and yields the full result as one chunk. The point is
    zero behavioural change between sync `send` and `[c async for c in
    send_stream(...)]` joined together — Phase 1 just lands the protocol
    surface so per-backend streaming overrides in later phases are
    purely additive.

    Phase 2 replaces this for `ClaudeFamilyBackend`; Phase 4 replaces
    it for `A2ABackend`. Backends that don't implement their own
    streaming yet (e.g. `OpenCodeBackend`) keep delegating here.
    """
    text = await asyncio.to_thread(backend.send, session, prompt, run_argv)
    yield text


class Backend(Protocol):
    """Protocol every Developer backend must satisfy.

    The canonical contract is `send(session, prompt, run_argv) -> str`:
    the backend takes a per-turn snapshot of session state plus the
    user prompt, does whatever it needs to do (spawn a CLI, hit an
    HTTP endpoint, …), and returns the response text.

    `send_stream(session, prompt, run_argv, run_argv_stream) ->
    AsyncIterator[str]` is the streaming sibling. Phase 2:
    `ClaudeFamilyBackend` overrides to drive `run_argv_stream` for
    real CLI-stdout streaming. Phase 4: `A2ABackend` overrides to
    forward `artifact_update` chunks live. Backends that haven't
    implemented their own streaming yet delegate to
    `default_send_stream(self, session, prompt, run_argv)` — the
    sync runner is what the fallback uses, the streaming runner is
    ignored.

    Both runners are passed to `send_stream` so each backend can pick
    which to use without renegotiating the agent surface. CLI-shaped
    backends use `run_argv_stream`; backends that don't model their
    work as a subprocess (`A2ABackend`) ignore both.

    `run_argv` and `run_argv_stream` are closures provided by
    `DeveloperAgent.send` / `.send_stream` that encapsulate *its*
    concerns: sandbox wrapping, cwd, the
    `FOCI_DEVELOPER_NESTING_DEPTH` env var, and the configured
    timeout. Both share the same `_wrap_argv_and_env` helper so
    sandbox parity between sync and streaming is mechanical.

    `build_argv` is an *optional* helper carried on CLI-shaped
    backends. It's still public so callers (and tests) can
    introspect what argv the backend would emit, but it's no
    longer the agent-facing contract — `send()` is. New backends
    that don't model their work as an argv (HTTP RPC, gRPC, …)
    don't need to implement it at all.

    Distinction worth keeping straight (Claude Code's flag semantics):
    - `tools`              → `--tools`              (toolset restriction:
                              what the model can see at all)
    - `disallowed_tools`   → `--disallowedTools`    (pattern-level deny;
                              enforced even under bypassPermissions)
    - `allowed_tools`      → `--allowedTools`       (auto-approval for
                              prompts; only relevant in `default` mode)
    - `mcp_config`         → `--mcp-config`         (registers MCP
                              servers as additional tools; `dict` is
                              JSON-serialized at the boundary)
    """

    name: str

    def send(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
    ) -> str: ...

    def send_stream(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
        run_argv_stream: RunArgvStreamFn,
    ) -> AsyncIterator[str]: ...


@dataclass
class ClaudeFamilyBackend:
    """Backend for Claude Code and its compatible siblings (Claude Code,
    OpenClaude, …) — anything that accepts `--session-id <uuid>` /
    `--resume <uuid>` / `-p` with the same flag shape.

    Differs from sibling backends only by binary name; instantiate one
    per binary instead of subclassing.

    Flag mappings:
    - `permission_mode`    → `--permission-mode`
    - `tools`              → `--tools`            (sandbox / toolset
                              restriction; Claude reports only these
                              tools as available)
    - `disallowed_tools`   → `--disallowedTools`  (pattern-level deny;
                              enforced even under `bypassPermissions`)
    - `allowed_tools`      → `--allowedTools`    (auto-approval for
                              `default` mode prompts; redundant under
                              `bypassPermissions` but harmless)
    - `mcp_config`         → `--mcp-config <json>` (registers MCP
                              servers; the dict is JSON-serialized
                              into a single argv string)

    All flags are emitted on every turn, including resumes — Claude
    Code's own session store doesn't persist these between invocations.

    Variadic flags (`--tools`, `--allowedTools`, `--disallowedTools`)
    each capture positional args until the next `-flag`. They can
    safely coexist; the only constraint is that one of them ends up
    last in argv, where it has no terminator. We emit them in
    consistent order so adding more flags later doesn't break older
    sessions.

    Invariant for future maintainers: any new variadic flag added to
    this argv MUST come after `--disallowedTools`, becoming the new
    "last variadic". `--disallowedTools` then gains a terminator (the
    new flag), which is still safe — the constraint is just that
    *some* variadic ends up last with nothing after it. Non-variadic
    flags (like `--mcp-config <json>`) can go anywhere and don't
    interact with variadic termination.
    """

    name: str
    binary: str

    def build_argv(
        self,
        session_id: str,
        is_first_turn: bool,
        system_prompt: Optional[str],
        permission_mode: Optional[str] = None,
        allowed_tools: Optional[List[str]] = None,
        tools: Optional[List[str]] = None,
        disallowed_tools: Optional[List[str]] = None,
        mcp_config: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        argv: List[str] = [self.binary, "-p"]
        if is_first_turn:
            argv += ["--session-id", session_id]
            if system_prompt:
                argv += ["--system-prompt", system_prompt]
        else:
            argv += ["--resume", session_id]
        if permission_mode:
            argv += ["--permission-mode", permission_mode]
        if mcp_config:
            argv += ["--mcp-config", json.dumps(mcp_config)]
        # Variadic flags emit each pattern as a discrete argv arg so
        # patterns with internal spaces (e.g. `Bash(grep -rn foo)`)
        # survive. Each is terminated by the next flag in argv; the
        # final one (--disallowedTools) has no terminator, which is
        # fine because nothing follows it.
        if tools:
            argv += ["--tools", *tools]
        if allowed_tools:
            argv += ["--allowedTools", *allowed_tools]
        if disallowed_tools:
            argv += ["--disallowedTools", *disallowed_tools]
        return argv

    def send(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
    ) -> str:
        """Build the CLI argv from session state and hand it to the
        agent-supplied runner. `is_first_turn` is derived from
        `turn_count == 0`; that matches the historical contract
        (DeveloperAgent.send used to compute it the same way before
        the refactor)."""
        argv = self.build_argv(
            session_id=session.id,
            is_first_turn=session.turn_count == 0,
            system_prompt=session.system_prompt,
            permission_mode=session.permission_mode,
            allowed_tools=session.allowed_tools,
            tools=session.tools,
            disallowed_tools=session.disallowed_tools,
            mcp_config=session.mcp_config,
        )
        return run_argv(argv, prompt)

    async def send_stream(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
        run_argv_stream: RunArgvStreamFn,
    ) -> AsyncIterator[str]:
        """Build the CLI argv and drive `run_argv_stream` — yielding
        stdout line-by-line as the subprocess produces it. This is
        what makes Phase 3's PA Runtime UI streaming and Phase 4's
        A2A executor chunk forwarding actually streaming.

        Same `build_argv` call as sync `send` — argv shape doesn't
        differ between the two paths, only how stdout is consumed.
        Sync `run_argv` is unused at this layer; pass-through
        compatibility for backends that share the protocol surface
        but don't stream.
        """
        del run_argv  # unused — streaming path drives run_argv_stream
        argv = self.build_argv(
            session_id=session.id,
            is_first_turn=session.turn_count == 0,
            system_prompt=session.system_prompt,
            permission_mode=session.permission_mode,
            allowed_tools=session.allowed_tools,
            tools=session.tools,
            disallowed_tools=session.disallowed_tools,
            mcp_config=session.mcp_config,
        )
        async for chunk in run_argv_stream(argv, prompt):
            yield chunk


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
        permission_mode: Optional[str] = None,
        allowed_tools: Optional[List[str]] = None,
        tools: Optional[List[str]] = None,
        disallowed_tools: Optional[List[str]] = None,
        mcp_config: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        raise NotImplementedError(
            "OpenCodeBackend.build_argv is not implemented yet — "
            "add CLI flag mapping when integrating."
        )

    def send(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
    ) -> str:
        # Delegates to build_argv so the not-implemented signal
        # surfaces through both the protocol method and the legacy
        # one. Callers that hit `send()` get the same NotImplementedError
        # they used to get from `build_argv()` directly.
        argv = self.build_argv(
            session_id=session.id,
            is_first_turn=session.turn_count == 0,
            system_prompt=session.system_prompt,
            permission_mode=session.permission_mode,
            allowed_tools=session.allowed_tools,
            tools=session.tools,
            disallowed_tools=session.disallowed_tools,
            mcp_config=session.mcp_config,
        )
        return run_argv(argv, prompt)

    async def send_stream(
        self,
        session: "Session",
        prompt: str,
        run_argv: RunArgvFn,
        run_argv_stream: RunArgvStreamFn,
    ) -> AsyncIterator[str]:
        """Stub matches `send` — the not-implemented signal still surfaces
        because `default_send_stream` runs `send` on a worker thread.
        `run_argv_stream` is unused; if/when this backend is wired,
        flip to using the streaming runner directly like
        `ClaudeFamilyBackend.send_stream`."""
        del run_argv_stream  # not wired yet
        async for s in default_send_stream(self, session, prompt, run_argv):
            yield s


_DEFAULT_BACKENDS: Dict[str, Backend] = {
    "claude": ClaudeFamilyBackend(name="claude", binary="claude"),
    "openclaude": ClaudeFamilyBackend(name="openclaude", binary="openclaude"),
    "opencode": OpenCodeBackend(),
}


# ---------------------------------------------------------------------------
# Session model
# ---------------------------------------------------------------------------


_NO_TASK_DIR = "_no_task"
_ARCHIVE_DIR = "_archive"


@dataclass
class Session:
    id: str
    backend: str
    cwd: Optional[str] = None
    system_prompt: Optional[str] = None
    task_slug: Optional[str] = None
    # Permission mode forwarded to the backend each turn (e.g.
    # "bypassPermissions", "dontAsk", "acceptEdits"). None ⇒ use the
    # backend's own default. Note: Claude Code's `default` mode
    # triggers a workspace-trust prompt that has nowhere to go in
    # `-p`; `dontAsk`, `acceptEdits`, and `bypassPermissions` all run
    # cleanly through pipes (they differ in whether/which tool uses
    # are auto-approved or denied). Probed empirically — see #427's
    # PR description for the receipts.
    permission_mode: Optional[str] = None
    # Auto-approval list forwarded as `--allowedTools` on each turn
    # (e.g. ["Read", "Edit", "Bash(git:*)"]). Only relevant in
    # `default` permission mode; redundant under `bypassPermissions`
    # (but harmless). For sandboxing, use `tools` / `disallowed_tools`
    # below instead. Empty list `[]` ≡ None.
    allowed_tools: Optional[List[str]] = None
    # Toolset restriction forwarded as `--tools` (e.g.
    # ["Read", "Edit", "Write", "Bash"]). Claude reports only these
    # tools as available — anything outside this set isn't even
    # offered to the model. Tool *names*, not patterns; pattern-level
    # restriction lives in `disallowed_tools`. Empty list `[]` ≡ None.
    # (Limitation: Claude Code's CLI accepts `--tools ""` as the
    # "disable all tools" sentinel; the current API can't express
    # that — `tools=[]` becomes "no opinion → unrestricted". Add a
    # separate knob if/when a text-only Developer is needed.)
    tools: Optional[List[str]] = None
    # Pattern-level deny list forwarded as `--disallowedTools` (e.g.
    # ["Bash(curl:*)", "Bash(rm:*)"]). Enforced even under
    # `bypassPermissions` — denials surface as clean tool errors and
    # the session continues. Empty list `[]` ≡ None.
    disallowed_tools: Optional[List[str]] = None
    # MCP server config forwarded as `--mcp-config <json>` on each
    # turn. Shape mirrors Claude Code's expectation: a dict whose
    # values are server-config dicts (e.g.
    # {"foci": {"command": "python", "args": ["-m", "..."]}}).
    # Persisted as a dict; serialized to JSON only at the argv
    # boundary. None ⇒ no MCP servers registered.
    mcp_config: Optional[Dict[str, Any]] = None
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    turn_count: int = 0
    # How many Developer-spawn levels deep this session sits. Top-level
    # sessions started by PARuntime are 0; a peer spawned via the
    # `developer_spawn` MCP tool from a depth-N parent gets depth N+1.
    # Plumbed through to the CLI subprocess as
    # `FOCI_DEVELOPER_NESTING_DEPTH=<depth>` so the MCP server inside
    # that session can refuse further mcp-enabled spawns past the
    # configured maximum.
    nesting_depth: int = 0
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
    the actual conversation transcript via its own session store. Pass a
    custom `backends` mapping to inject mocks or alternative binaries in
    tests.

    Disk persistence (optional): pass `data_dir=Path(...)` to persist
    Foci-side session metadata under `<data_dir>/<task_slug>/<sid>.json`.
    Sessions are rehydrated from disk on `__init__`, so a process restart
    can pick up in-flight sessions (assuming the underlying CLI's session
    store is intact). Closed sessions move to `_archive/` instead of being
    deleted, matching Foci's session-retention rule.
    """

    def __init__(
        self,
        backends: Optional[Dict[str, Backend]] = None,
        default_backend: str = "claude",
        timeout: Optional[float] = 300.0,
        data_dir: Optional[Union[str, Path]] = None,
        sandbox: Optional[Sandbox] = None,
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
        # `_turn_seq_counter` is the actual seq issuer used in `send()`:
        # `itertools.count(1).__next__` is atomic under the GIL, so it's
        # safe even for concurrent `send()` calls hitting DIFFERENT
        # sessions (where the per-session lock doesn't apply). The plain
        # `_turn_seq` field is the rehydrate baseline — `_rehydrate`
        # writes the max persisted `_seq` into it, then `__init__`
        # rebuilds the counter to start above that max. After
        # construction the counter is the source of truth; `_turn_seq`
        # is not kept in sync (see `send()`, which doesn't write back).
        self._turn_seq: int = 0
        self._turn_seq_counter: Callable[[], int] = itertools.count(1).__next__
        self._sandbox: Sandbox = sandbox if sandbox is not None else NullSandbox()
        # Per-Session lock for `send()` so two concurrent turns
        # against the same Session id (e.g. two A2A clients sharing
        # a context_id) serialise their CLI invocations. Without it,
        # both threads spawn [claude, "--resume", session.id, ...]
        # against the same Claude Code session-store JSONL —
        # interleaved writes corrupt the transcript. The map itself
        # is guarded by `_locks_guard` so allocation of a new lock
        # is also thread-safe.
        self._session_locks: Dict[str, threading.Lock] = {}
        self._locks_guard: threading.Lock = threading.Lock()

        # In-flight Popen registry for `cancel()`. `_inflight` maps
        # session_id → live Popen so cancel() can SIGTERM/SIGKILL the
        # subprocess from a different thread than `_run`. `_cancelled`
        # records "cancel() killed this turn" so `_run` can convert
        # the resulting non-zero exit into `BackendCancelledError`
        # instead of `BackendCalledProcessError`. Both maps are guarded
        # by `_inflight_lock` — a SEPARATE lock from the per-session
        # `send()` lock above. Sharing them would deadlock cancel()
        # against the very `send()` it's trying to interrupt.
        self._inflight: Dict[str, "subprocess.Popen[str]"] = {}
        self._cancelled: Dict[str, bool] = {}
        self._inflight_lock: threading.Lock = threading.Lock()

        self._data_dir: Optional[Path] = Path(data_dir) if data_dir else None
        if self._data_dir is not None:
            self._data_dir.mkdir(parents=True, exist_ok=True)
            self._rehydrate()
            # Rebuild the counter to start above the highest seq seen
            # on disk, so rehydrated sessions don't get out-of-order
            # successors.
            self._turn_seq_counter = itertools.count(self._turn_seq + 1).__next__

    # -- session lifecycle -------------------------------------------------

    def new_session(
        self,
        system_prompt: Optional[str] = None,
        cwd: Optional[str] = None,
        backend: Optional[str] = None,
        metadata: Optional[Dict[str, object]] = None,
        task_slug: Optional[str] = None,
        permission_mode: Optional[str] = None,
        allowed_tools: Optional[List[str]] = None,
        tools: Optional[List[str]] = None,
        disallowed_tools: Optional[List[str]] = None,
        mcp_config: Optional[Dict[str, Any]] = None,
        nesting_depth: int = 0,
        session_id: Optional[str] = None,
    ) -> str:
        """Allocate a new session and return its id.

        `session_id` is normally generated here as a fresh UUID. The
        A2A server passes the externally-allocated A2A `task.id`
        instead, so the foci Session and the A2A Task share an
        identity (both UUID-shaped). Collisions raise; callers that
        need find-or-new semantics should use `find_or_new`.
        """
        backend_name = backend or self._default_backend
        if backend_name not in self._backends:
            raise ValueError(f"unknown backend: {backend_name}")
        if session_id is None:
            sid = str(uuid.uuid4())
        else:
            if session_id in self._sessions:
                raise ValueError(
                    f"session_id {session_id!r} already exists; "
                    f"use a fresh id or look up the existing session"
                )
            sid = session_id
        sess = Session(
            id=sid,
            backend=backend_name,
            cwd=cwd,
            system_prompt=system_prompt,
            task_slug=task_slug,
            permission_mode=permission_mode,
            allowed_tools=list(allowed_tools) if allowed_tools else None,
            tools=list(tools) if tools else None,
            disallowed_tools=list(disallowed_tools) if disallowed_tools else None,
            mcp_config=dict(mcp_config) if mcp_config else None,
            nesting_depth=nesting_depth,
            metadata=dict(metadata or {}),
        )
        self._sessions[sid] = sess
        self._persist(sess)
        return sid

    def get_session(self, session_id: str) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise UnknownSessionError(
                f"unknown session_id: {session_id}"
            ) from None

    def find_or_new(
        self,
        task_slug: Optional[str],
        **session_kwargs: Any,
    ) -> str:
        """Return an existing session id for `task_slug`, or create one.

        Sticky semantics: if any active session has the matching
        `task_slug`, its id is returned and `session_kwargs` are ignored
        (the existing session keeps its original system_prompt, cwd,
        etc.). When the caller explicitly passes a kwarg that differs
        from the existing session's value, a warning is logged so a
        silent dir/prompt mismatch doesn't masquerade as success. To
        force fresh settings, `close_session` first.

        `task_slug=None` always creates a new session — there's no
        identity to match on, and we don't want unrelated dispatches to
        share a session.
        """
        if task_slug is not None:
            for sess in self._sessions.values():
                if sess.task_slug == task_slug:
                    self._warn_kwarg_mismatch(task_slug, sess, session_kwargs)
                    return sess.id
        return self.new_session(task_slug=task_slug, **session_kwargs)

    @staticmethod
    def _warn_kwarg_mismatch(
        task_slug: str,
        sess: Session,
        requested: Dict[str, Any],
    ) -> None:
        """Log a warning when find_or_new reuses a session but the caller
        passed kwargs that differ from the existing session. None on the
        requested side counts as 'no opinion' — only flag explicit
        differences."""
        for key in (
            "cwd",
            "system_prompt",
            "backend",
            "permission_mode",
            "allowed_tools",
            "tools",
            "disallowed_tools",
            "mcp_config",
        ):
            if key not in requested:
                continue
            new_value = requested[key]
            if new_value is None:
                continue
            existing = getattr(sess, key)
            if new_value != existing:
                print(
                    f"⚠️ DeveloperAgent: reusing session for task_slug="
                    f"{task_slug!r} with {key}={existing!r}; ignoring "
                    f"requested {key}={new_value!r}"
                )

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
        """Drop a session from the local registry. When `data_dir` is
        configured, the session's JSON moves to the per-task `_archive/`
        directory rather than being deleted, so postmortem trails stay
        intact (Foci session-retention rule)."""
        sess = self._sessions.pop(session_id, None)
        if sess is not None:
            self._archive(sess)

    # -- conversation ------------------------------------------------------

    def _lock_for(self, session_id: str) -> threading.Lock:
        """Return (lazily allocating) the per-Session lock used to
        serialise concurrent `send()` turns against the same id.

        The map itself is guarded so two threads racing on the first
        turn of the same session don't double-allocate. After
        allocation, the per-session lock is sticky until the agent
        is dropped — the cost is one Lock object per active session,
        which is negligible.
        """
        with self._locks_guard:
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._session_locks[session_id] = lock
            return lock

    def send(self, session_id: str, prompt: str) -> str:
        """Send a turn to an existing session and return its response.

        For CLI backends this is the CLI's stdout; for HTTP backends
        (e.g. A2ABackend) it's whatever the backend extracts from the
        wire response.

        Raises `BackendCalledProcessError` on non-zero CLI exit,
        `BackendTimeoutError` if the CLI doesn't return within the
        configured timeout, or `BackendCancelledError` if a concurrent
        `cancel(session_id)` call SIGTERM/SIGKILL'd the in-flight
        subprocess. Non-CLI backends raise their own subclasses of
        `DeveloperError`.

        Thread-safety: holds a per-Session lock for the duration of
        the backend call + bookkeeping. Two concurrent calls with the
        same `session_id` serialise; concurrent calls with different
        ids run in parallel. Required because CLI backends spawn a
        single-writer subprocess against a session-store JSONL keyed
        by `session.id` (Claude Code) — interleaved `--resume <UUID>`
        invocations from two threads would corrupt the transcript.
        HTTP backends (A2ABackend) don't share that constraint but
        the lock still serialises bookkeeping and the per-session
        context_id cache, which is the right behaviour. Surfaces
        under the A2A server, which dispatches via
        `asyncio.to_thread` so two clients sharing a `context_id`
        would otherwise race here.
        """
        sess = self.get_session(session_id)
        with self._lock_for(sess.id):
            backend = self._backends[sess.backend]
            # Build a per-turn runner closure that captures the
            # session's cwd and the agent's sandbox/timeout. Backends
            # call it with whatever argv they want to execute; backends
            # that don't run subprocesses ignore it. Tell the spawned
            # CLI's MCP server (if any) what depth its process sits at
            # via FOCI_DEVELOPER_NESTING_DEPTH, so a
            # `developer_spawn(mcp_enabled=True)` call inside that
            # session can refuse further nesting past the configured
            # maximum. Always set — the MCP server reads it as 0 by
            # default, but being explicit avoids a stale env value
            # leaking in from whatever started this Python process.
            env_extra = {
                "FOCI_DEVELOPER_NESTING_DEPTH": str(sess.nesting_depth),
            }

            def _run_argv(argv: List[str], stdin: str) -> str:
                return self._run(
                    argv, stdin, cwd=sess.cwd,
                    session_id=sess.id, env_extra=env_extra,
                )

            out = backend.send(sess, prompt, _run_argv)
            sess.turn_count += 1
            sess.last_used_at = time.time()
            # itertools.count.__next__ is atomic under the GIL, so
            # concurrent `send()` calls on DIFFERENT session ids (which
            # don't share the per-session lock at the start of this
            # method) still get unique, strictly-increasing values. A
            # plain `self._turn_seq += 1` here would race: read-modify-
            # write on a Python int isn't atomic across threads.
            sess._seq = self._turn_seq_counter()
            self._persist(sess)
            return out

    async def send_stream(
        self, session_id: str, prompt: str,
    ) -> AsyncIterator[Chunk]:
        """Streaming variant of `send`. Yields `Chunk`s as the backend
        produces output, then runs the same per-turn bookkeeping as `send`.

        Phase 2: `ClaudeFamilyBackend.send_stream` drives `run_argv_stream`
        for real CLI-stdout streaming via `asyncio.create_subprocess_exec`.
        Phase 4 will replace `A2ABackend.send_stream` to forward
        `artifact_update` chunks live. Backends that haven't gained their
        own streaming impl delegate to `default_send_stream` and yield
        one chunk carrying the full sync response.

        Thread-safety: holds the *same* per-Session lock as sync `send` —
        concurrent `send` and `send_stream` calls against the same
        `session_id` serialise, which is what we want (Claude Code's
        session-store JSONL is single-writer; A2A peers' `context_id`
        cache is also per-Session). The lock is acquired on a worker
        thread via `asyncio.to_thread` so a contested acquire doesn't
        block the event loop. Released in a `finally` so a consumer
        that abandons the iterator (breaks out, raises) doesn't strand
        the lock.

        Bookkeeping (`turn_count`, `last_used_at`, `_seq`, `_persist`)
        runs only after the stream completes successfully — same as
        sync `send`, where bookkeeping doesn't fire on exception. A
        partial-then-error stream (e.g. `BackendCalledProcessError`
        mid-yield) propagates the exception and skips bookkeeping; the
        chunks already yielded stay yielded (consumer's choice what to
        do with them).
        """
        sess = self.get_session(session_id)
        backend = self._backends[sess.backend]
        env_extra = {
            "FOCI_DEVELOPER_NESTING_DEPTH": str(sess.nesting_depth),
        }

        def _run_argv(argv: List[str], stdin: str) -> str:
            return self._run(
                argv, stdin, cwd=sess.cwd,
                session_id=sess.id, env_extra=env_extra,
            )

        async def _run_argv_stream(
            argv: List[str], stdin: str,
        ) -> AsyncIterator[str]:
            # Same sandbox-wrap + env-build as `_run_argv` (both runners
            # share `_wrap_argv_and_env`), so streaming and sync turns
            # cannot diverge on sandbox config — sandbox parity is
            # mechanical, not by convention. Design doc §4.3 invariant 5.
            async for chunk in self._run_stream(
                argv, stdin, cwd=sess.cwd,
                session_id=sess.id, env_extra=env_extra,
            ):
                yield chunk

        lock = self._lock_for(sess.id)
        await asyncio.to_thread(lock.acquire)
        try:
            async for chunk_text in backend.send_stream(
                sess, prompt, _run_argv, _run_argv_stream,
            ):
                yield Chunk(text=chunk_text)
            sess.turn_count += 1
            sess.last_used_at = time.time()
            sess._seq = self._turn_seq_counter()
            self._persist(sess)
        finally:
            lock.release()

    def register_backend(self, backend: Backend, replace: bool = False) -> None:
        """Add a backend to this agent's registry.

        Used to register A2A peer endpoints dynamically — when a
        Developer calls `developer_spawn(backend='a2a', url=...)`, the
        MCP tool builds an `A2ABackend` for that URL and registers it
        here under a `name` it can pass to `new_session(backend=...)`.

        Re-registering a non-default name is allowed (last writer wins).
        That keeps spawn ergonomics simple — the same URL maps to the
        same backend.name — without needing the caller to dedupe.

        Re-registering a *default* name (`claude`, `openclaude`,
        `opencode`) is refused unless `replace=True` is passed
        explicitly. Without this guard, a caller (or an attacker-
        steered prompt that exposes a `name=...` knob) could register
        a malicious `ClaudeFamilyBackend(name="claude", binary=...)`
        that silently shadows the built-in default — every subsequent
        `new_session()` without an explicit backend kwarg would route
        to the attacker's binary. Forcing `replace=True` makes the
        replacement intentional and greppable.
        """
        if backend.name in _DEFAULT_BACKENDS and not replace:
            raise ValueError(
                f"backend name {backend.name!r} matches a default backend "
                f"({type(_DEFAULT_BACKENDS[backend.name]).__name__}); pass "
                f"replace=True to override the built-in. Default-name "
                f"shadowing is refused by default to prevent silent "
                f"replacement of the built-in CLI handlers."
            )
        self._backends[backend.name] = backend

    def invoke(self, prompt: str, **session_kwargs: Any) -> str:
        """One-shot convenience: spin up an ephemeral session, send one turn,
        and forget it. Catches CLI failures and returns them as a string so
        callers that don't want to handle exceptions still work.

        `session_kwargs` are forwarded to `new_session()` — pass
        `task_slug=...`, `metadata=...`, etc. to scope the ephemeral
        session.
        """
        sid = self.new_session(**session_kwargs)
        try:
            return self.send(sid, prompt)
        except DeveloperError as e:
            return f"[{type(e).__name__}] {e}"
        finally:
            self.close_session(sid)

    # -- persistence -------------------------------------------------------

    def _session_path(self, sess: Session) -> Path:
        assert self._data_dir is not None
        slug = sess.task_slug or _NO_TASK_DIR
        return self._data_dir / slug / f"{sess.id}.json"

    def _archive_path(self, sess: Session) -> Path:
        assert self._data_dir is not None
        slug = sess.task_slug or _NO_TASK_DIR
        return self._data_dir / slug / _ARCHIVE_DIR / f"{sess.id}.json"

    def _persist(self, sess: Session) -> None:
        if self._data_dir is None:
            return
        try:
            path = self._session_path(sess)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_session_to_dict(sess), indent=2))
        except OSError as e:
            print(f"⚠️ DeveloperAgent: failed to persist session {sess.id}: {e}")

    def _archive(self, sess: Session) -> None:
        if self._data_dir is None:
            return
        try:
            active = self._session_path(sess)
            archive = self._archive_path(sess)
            archive.parent.mkdir(parents=True, exist_ok=True)
            if active.exists():
                active.replace(archive)
            else:
                # close called before any persist landed (or persist failed) —
                # write the archive copy directly so we don't lose the record.
                archive.write_text(json.dumps(_session_to_dict(sess), indent=2))
        except OSError as e:
            print(f"⚠️ DeveloperAgent: failed to archive session {sess.id}: {e}")

    def _rehydrate(self) -> None:
        """Load active (non-archived) sessions from disk into the registry.

        Files under `_archive/` are skipped. Malformed JSON is logged and
        skipped — one corrupt file shouldn't block a process from
        starting.
        """
        assert self._data_dir is not None
        if not self._data_dir.exists():
            return
        for json_file in self._data_dir.glob("*/*.json"):
            if _ARCHIVE_DIR in json_file.parts:
                continue
            try:
                data = json.loads(json_file.read_text())
                sess = _dict_to_session(data)
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as e:
                print(
                    f"⚠️ DeveloperAgent: skipping unreadable session "
                    f"{json_file}: {e}"
                )
                continue
            self._sessions[sess.id] = sess
            if sess._seq > self._turn_seq:
                self._turn_seq = sess._seq

    # -- internals ---------------------------------------------------------

    def _wrap_argv_and_env(
        self,
        argv: List[str],
        cwd: Optional[str],
        env_extra: Optional[Dict[str, str]],
    ) -> Tuple[List[str], Optional[Dict[str, str]]]:
        """Sandbox-wrap argv and build the env dict — shared by sync `_run`
        and async `_run_stream` so sandbox parity between the two paths
        is mechanical, not by convention.

        Returns (wrapped_argv, env). `env=None` when env_extra is empty,
        which preserves the historical "inherit parent's env" behaviour
        that bit-identically matches Phase 1's sync code path.

        Per-Sandbox SIGINT/fd/timeout semantics still need confirmation
        — argv-wrap shape compatibility is given (both `subprocess.run`
        and `asyncio.create_subprocess_exec` accept argv lists), but
        the runtime semantics on signal/fd inheritance differ between
        sync and async subprocess APIs and need per-impl validation.
        See design doc §3.3.
        """
        # NullSandbox is identity; real sandboxes prepend their runner
        # (e.g. `sandbox-exec -p ...`). `argv[0]` is preserved separately
        # so error messages still report the actual CLI binary, not the
        # sandbox wrapper.
        wrapped = self._sandbox.wrap_argv(argv, cwd=cwd)
        env: Optional[Dict[str, str]] = None
        if env_extra:
            env = dict(os.environ)
            env.update(env_extra)
        return wrapped, env

    def _run(
        self,
        argv: List[str],
        stdin: str,
        cwd: Optional[str],
        session_id: Optional[str],
        env_extra: Optional[Dict[str, str]] = None,
    ) -> str:
        """Spawn the CLI subprocess, stream stdin in, wait with timeout,
        and return stdout.

        Implementation note: uses `subprocess.Popen` (not the higher-
        level `subprocess.run`) so the live process handle can be
        registered in `self._inflight[session_id]` and torn down by
        `cancel()` from another thread. `subprocess.run` doesn't
        expose its underlying Popen, which is why a SIGTERM hook
        wasn't possible before this refactor. Sandbox-wrapping +
        env-building is delegated to `_wrap_argv_and_env` so streaming
        and sync paths share identical sandbox semantics.

        Failure modes (preserved from the pre-refactor contract):
        - non-zero exit  → `BackendCalledProcessError`
        - timeout        → `BackendTimeoutError`
        - cancel() ran   → `BackendCancelledError` (new); takes
          precedence over the non-zero exit that SIGKILL produces, so
          the executor doesn't double-emit CANCELED + FAILED.
        """
        wrapped, env = self._wrap_argv_and_env(argv, cwd, env_extra)

        # Eager-flag protocol — see `_SpawningSentinel`. Sentinel
        # registration, the Popen call, and the post-spawn terminate
        # ALL live inside this try/except so that any non-cleanup
        # exception (FileNotFoundError, KeyboardInterrupt, OSError,
        # PermissionError from terminate, ...) drops both `_inflight`
        # and `_cancelled` for `session_id`. Without this scope, a
        # KeyboardInterrupt between sentinel-register and the spawn
        # would leak the sentinel forever, and a non-ProcessLookup
        # error from terminate would leak both the real Popen and
        # the cancel flag — poisoning the next legitimate turn for
        # this session. Only ONE turn per session_id can be live at
        # any moment (per-Session lock in `send()` enforces it), so
        # we always overwrite cleanly.
        proc: Optional[subprocess.Popen] = None
        try:
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight[session_id] = _SPAWNING

            proc = subprocess.Popen(
                wrapped,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                env=env,
            )

            # Replace the sentinel with the real Popen and capture
            # any cancel flag that landed during the spawn window in
            # the same critical section.
            cancelled_during_spawn = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight[session_id] = proc
                    cancelled_during_spawn = self._cancelled.get(
                        session_id, False,
                    )
            if cancelled_during_spawn:
                # cancel() landed during Popen() — terminate the proc
                # immediately. The communicate() below returns quickly
                # with a SIGTERM exit; the outer finally pops the
                # flag and `_run` raises BackendCancelledError.
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
        except BaseException:
            # Spawn or post-spawn terminate failed (FileNotFoundError,
            # OSError, KeyboardInterrupt, PermissionError, ...). Drop
            # the sentinel-or-proc and any cancel flag so stale state
            # doesn't poison the next turn for this session. If a proc
            # was successfully spawned, also try to reap it so we
            # don't leak a child.
            #
            # Cancel takes precedence over a spawn failure: if cancel()
            # set the flag during the spawn window, the user's cancel
            # intent surfaces as `BackendCancelledError` instead of the
            # underlying spawn error. Keeps the executor's CANCELED-on-
            # the-wire consistent with what `send()` raises (the
            # alternative would surface FAILED + CANCELED for one
            # cancelled task).
            cancelled_during_spawn = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight.pop(session_id, None)
                    cancelled_during_spawn = self._cancelled.pop(
                        session_id, False,
                    )
            if proc is not None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                except Exception:  # noqa: BLE001 — defensive cleanup
                    pass
            if cancelled_during_spawn:
                # User pressed cancel during spawn — surface as
                # cancellation, not as the underlying spawn error.
                raise BackendCancelledError(
                    binary=argv[0], session_id=session_id,
                )
            raise

        try:
            try:
                stdout, stderr = proc.communicate(
                    input=stdin, timeout=self._timeout,
                )
            except subprocess.TimeoutExpired as e:
                # Reap the child so we don't leave a zombie around.
                # Best-effort: `_CHILD_REAP_GRACE_S` covers well-behaved
                # children; past that we move on (the OS will clean up
                # eventually).
                proc.kill()
                try:
                    proc.wait(timeout=_CHILD_REAP_GRACE_S)
                except subprocess.TimeoutExpired:
                    pass
                raise BackendTimeoutError(
                    binary=argv[0],
                    timeout=(
                        float(e.timeout) if e.timeout is not None else 0.0
                    ),
                    session_id=session_id,
                ) from e
        finally:
            # Always unregister + read+clear the cancelled flag under
            # the lock — even on the timeout path. The cancelled flag
            # gates the BackendCalledProcessError-vs-BackendCancelled
            # decision below; reading it inside the same critical
            # section that pops `_inflight` avoids a race with a
            # cancel() that arrives after communicate returned but
            # before we finalize.
            cancelled = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight.pop(session_id, None)
                    cancelled = self._cancelled.pop(session_id, False)

        if cancelled:
            # cancel() SIGTERM/SIGKILL'd the proc; the non-zero exit
            # below is its consequence, not an organic CLI failure.
            # Surface the dedicated exception so the A2A executor
            # knows to NOT emit FAILED (it already emitted CANCELED).
            raise BackendCancelledError(
                binary=argv[0], session_id=session_id,
            )
        if proc.returncode != 0:
            raise BackendCalledProcessError(
                binary=argv[0],
                returncode=proc.returncode,
                stderr=stderr or "",
                stdout=stdout or "",
                session_id=session_id,
            )
        return stdout

    # -- cancellation ------------------------------------------------------

    def cancel(self, session_id: str) -> bool:
        """Interrupt an in-flight `send()` or `send_stream()` for
        `session_id`.

        Returns True if a child process was found and signalled; False
        if no turn is currently running for that id. Idempotent — a
        second cancel against the same finished turn is a no-op.

        Threading: holds `_inflight_lock` only long enough to look up
        the proc and set the cancelled-flag. Signalling and the wait
        happen OUTSIDE the lock — otherwise a long SIGTERM-grace would
        block other sessions' bookkeeping. This method must NOT
        acquire the per-Session `_lock_for(session_id)` lock — that
        lock is held by the very `send()` call we're trying to
        interrupt, so taking it here would deadlock.

        Two child types live in `_inflight`:
        - `subprocess.Popen` from sync `_run`. We SIGTERM, sync-wait
          up to `_CHILD_REAP_GRACE_S`, SIGKILL if still alive.
        - `asyncio.subprocess.Process` from streaming `_run_stream`.
          We SIGTERM only — the streaming `_run_stream` finally-block
          handles the actual reap (it's already running on the
          right event loop). cancel() is sync and called from another
          thread, so we can't `await proc.wait()` here.

        The killed child's exit then surfaces via `_run` /
        `_run_stream` as `BackendCancelledError` (gated by the
        `_cancelled` flag we just set), which the A2A executor catches
        silently — CANCELED was already emitted on the wire by its
        own cancel() handler.

        Spawn-window race (closed via `_SPAWNING` sentinel): a cancel
        arriving between subprocess creation and `_inflight`
        registration used to observe no entry and return False —
        soundness regression on the streaming path where
        `await asyncio.create_subprocess_exec(...)` is 10-100ms wide.
        Now the runner registers `_SPAWNING` BEFORE the spawn;
        cancel() sees the sentinel, sets `_cancelled[sid]=True`,
        returns True. After spawn the runner re-checks the flag and
        terminates the just-spawned proc immediately. The runner's
        finally always pops `_cancelled[sid]`, and the spawn-failure
        path (FileNotFoundError, EAGAIN, ...) raises
        `BackendCancelledError` instead of the underlying error
        when the flag fired (cancel intent dominates spawn errors).

        Remaining narrow window (NOT closed by the sentinel): cancel
        arriving during `_wrap_argv_and_env` — sandbox argv build +
        env construction — runs BEFORE the sentinel registration,
        so cancel() finds nothing and returns False. The window is
        small (microseconds for sandbox-noop, sub-millisecond
        otherwise) but real. Closing it would require either moving
        sentinel registration up to `send()` / `send_stream()` (which
        breaks the non-CLI backend path that doesn't spawn) or an
        eager-flag-without-proc semantics with stale-flag GC.
        Callers that need guaranteed cancellation should retry until
        True or the task reaches a terminal state.
        """
        with self._inflight_lock:
            proc = self._inflight.get(session_id)
            if proc is None:
                return False
            # Spawn-in-progress: the runner has registered the
            # sentinel but the underlying Popen / asyncio Process
            # hasn't been created yet. Set the cancelled flag and
            # return True; the runner re-checks the flag right after
            # spawn completes and terminates the just-spawned proc.
            # This closes the cancel-before-registration race that
            # was wider on the streaming path (10-100ms during
            # `create_subprocess_exec`).
            if proc is _SPAWNING:
                self._cancelled[session_id] = True
                return True
            # Short-circuit: proc already exited but the runner's
            # finally hasn't taken the lock yet to unregister.
            # Without this check, cancel() would set _cancelled=True,
            # the finally would read it, and BackendCancelledError
            # would surface OVER A COMPLETED TURN — the consumer
            # already received the full output but sees a spurious
            # cancellation exception. `proc.returncode is not None`
            # is reliable here: we hold `_inflight_lock` so the
            # finally hasn't unregistered yet, and returncode is
            # write-once.
            if proc.returncode is not None:
                return False
            # Setting the flag here (under the lock) ensures the
            # `_run` / `_run_stream` finally-block sees it before
            # returning. Only the runner that owns the proc clears it.
            self._cancelled[session_id] = True

        # SIGTERM works the same way on both Popen and
        # asyncio.subprocess.Process (it's a sync method on each).
        # ProcessLookupError can fire if the child raced past
        # terminate (already exited); that's a benign success — proc
        # is gone.
        try:
            proc.terminate()
        except ProcessLookupError:
            return True

        # Streaming procs (`asyncio.subprocess.Process`) own an event
        # loop we don't have access to from this thread; the
        # streaming `_run_stream` finally-block does the actual
        # `await proc.wait()` reap. All we needed was the SIGTERM
        # to wake `readline()` with EOF — let the runner clean up.
        #
        # Two-step type check: isinstance covers the production case
        # cleanly (fast, no introspection edge cases), and
        # iscoroutinefunction is the fallback for tests that monkey-
        # patch `subprocess.Popen` to a fake (where isinstance would
        # match against the patched fake-class but the production
        # code still wants Popen semantics). `getattr(type(proc),
        # "wait", None)` instead of `type(proc).wait` so a proxy
        # object without a real `.wait` doesn't crash cancel() with
        # AttributeError.
        if isinstance(proc, asyncio.subprocess.Process):
            return True
        wait_fn = getattr(type(proc), "wait", None)
        if wait_fn is not None and _inspect.iscoroutinefunction(wait_fn):
            return True

        # Sync Popen path: we own the wait. `_CHILD_REAP_GRACE_S` for
        # SIGTERM is enough for any well-behaved CLI to flush stdout
        # and exit; past that we SIGKILL and the kernel reaps shortly
        # after.
        try:
            proc.wait(timeout=_CHILD_REAP_GRACE_S)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except ProcessLookupError:
                return True
            try:
                proc.wait(timeout=_CHILD_REAP_GRACE_S)
            except subprocess.TimeoutExpired:
                # Stuck in uninterruptible sleep (rare — usually
                # happens against a wedged kernel driver). The
                # process will still die eventually; we just don't
                # block this thread forever waiting.
                pass
        return True

    def session_for_slug(self, task_slug: str) -> Optional[str]:
        """Return the active Session id for `task_slug`, or None.

        Read-only counterpart to `find_or_new` — used by the A2A
        executor's `cancel()` path so a cancel against an unknown
        context_id doesn't accidentally allocate a fresh session as
        a side effect of the lookup.
        """
        for sess in self._sessions.values():
            if sess.task_slug == task_slug:
                return sess.id
        return None

    async def _run_stream(
        self,
        argv: List[str],
        stdin: str,
        cwd: Optional[str],
        session_id: Optional[str],
        env_extra: Optional[Dict[str, str]] = None,
    ) -> AsyncIterator[str]:
        """Async streaming sibling of `_run`. Spawns the sandbox-wrapped
        argv via `asyncio.create_subprocess_exec`, yields stdout
        line-by-line as the subprocess produces it.

        Three semantics decisions baked in (see design doc §3.3):
        - **stderr**: buffered until process exit, attached to the
          `BackendCalledProcessError` raised on `rc != 0`. Never
          yielded as chunks — keeps the model's visible output free
          of stderr noise and gives consumers the same error shape
          as sync `send`.
        - **timeout cleanup**: `asyncio.wait_for` cancels the coroutine
          but doesn't kill the child. We `terminate()` → 2s grace →
          `kill()` to reap explicitly so we don't leak zombies.
        - **partial-then-error**: chunks already yielded stay yielded;
          the iterator raises after the last good chunk. A2A artifacts
          are append-only (the executor consumer's contract), so
          partial output stays visible to the client and FAILED is a
          clean state transition.
        """
        wrapped, env = self._wrap_argv_and_env(argv, cwd, env_extra)

        # Eager-flag protocol — see `_SpawningSentinel`. Sentinel
        # registration, the spawn await, and the post-spawn terminate
        # ALL live inside this try/except so any non-cleanup
        # exception (FileNotFoundError, asyncio.CancelledError,
        # OSError, RuntimeError from a closing transport,
        # PermissionError from terminate, ...) drops both `_inflight`
        # and `_cancelled` for `session_id`. Without this scope an
        # asyncio CancelledError between sentinel-register and the
        # spawn await would leak the sentinel forever, and a non-
        # ProcessLookupError from terminate would leak both the real
        # Process and the cancel flag, poisoning the next legitimate
        # streaming turn.
        proc: Optional[asyncio.subprocess.Process] = None
        try:
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight[session_id] = _SPAWNING

            proc = await asyncio.create_subprocess_exec(
                *wrapped,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
            )

            # Replace the sentinel with the real Process and capture
            # any cancel flag that landed during the spawn await in
            # the same critical section. Both `subprocess.Popen` and
            # `asyncio.subprocess.Process` expose a sync `terminate()`,
            # so `cancel()` works against either — see `cancel()` for
            # the wait/reap-difference branching.
            cancelled_during_spawn = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight[session_id] = proc
                    cancelled_during_spawn = self._cancelled.get(
                        session_id, False,
                    )
            if cancelled_during_spawn:
                # cancel() landed during the spawn await — terminate
                # the just-spawned proc immediately. The yield loop's
                # first readline() will see EOF, the loop exits, the
                # finally reads the flag, and BackendCancelledError
                # raises.
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
        except BaseException:
            # Spawn or post-spawn terminate failed. Drop sentinel-or-
            # proc and any cancel flag so stale state can't poison
            # the next streaming turn. If a Process was spawned, also
            # try to kill it so we don't leak a child.
            #
            # Cancel takes precedence over a spawn failure (matches
            # `_run`'s contract): if cancel() set the flag during the
            # spawn window, surface as `BackendCancelledError` so the
            # executor's CANCELED-on-the-wire stays consistent.
            cancelled_during_spawn = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight.pop(session_id, None)
                    cancelled_during_spawn = self._cancelled.pop(
                        session_id, False,
                    )
            if proc is not None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                except Exception:  # noqa: BLE001 — defensive cleanup
                    pass
            if cancelled_during_spawn:
                raise BackendCancelledError(
                    binary=argv[0], session_id=session_id,
                )
            raise
        # Always close stdin after (optionally) writing — even when
        # `stdin` is empty. Sync `_run` uses `subprocess.run(input=stdin)`
        # which closes stdin via `communicate()` regardless of whether
        # input is empty; we mirror that here. Without the close, a
        # child that reads stdin (e.g. `claude -p` with an empty prompt
        # passed via stdin) would block forever waiting for input that
        # never arrives.
        if proc.stdin is not None:
            if stdin:
                proc.stdin.write(stdin.encode())
                try:
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    # Child died before consuming all stdin; the wait()
                    # below will surface the actual exit reason. Don't
                    # mask it here.
                    pass
            proc.stdin.close()

        # Compute a single deadline for the whole turn, then bound each
        # `readline()` by the remaining budget. Bounding only the final
        # `proc.wait()` would let a child that produces no output sit
        # forever — the line-read never completes, so the wait_for that
        # follows never starts.
        loop = asyncio.get_event_loop()
        deadline: Optional[float] = (
            loop.time() + self._timeout if self._timeout is not None else None
        )
        timeout_hit = False
        rc: Optional[int] = None
        try:
            try:
                assert proc.stdout is not None
                while True:
                    if deadline is not None:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        line = await asyncio.wait_for(
                            proc.stdout.readline(), timeout=remaining,
                        )
                    else:
                        line = await proc.stdout.readline()
                    if not line:
                        break
                    yield line.decode("utf-8", errors="replace")
                if deadline is not None:
                    remaining = max(deadline - loop.time(), 0.0)
                    rc = await asyncio.wait_for(
                        proc.wait(), timeout=remaining,
                    )
                else:
                    rc = await proc.wait()
            except asyncio.TimeoutError:
                timeout_hit = True
        finally:
            # Always reap if the child is still alive. Catches three
            # paths: (a) timeout (timeout_hit=True), (b) the consumer
            # aclose'd / broke out of the iterator mid-stream
            # (GeneratorExit propagates through this finally), and
            # (c) any other exception escaped the inner try without
            # killing the child. Without this finally, an abandoned
            # stream would leak the subprocess as a zombie.
            if proc.returncode is None:
                # `returncode is None` is racy: the SIGCHLD watcher may
                # not have fired yet even though the proc exited. The
                # subsequent `terminate()` then raises
                # `ProcessLookupError` (asyncio's Process.terminate
                # propagates it, unlike subprocess.Popen which swallows
                # it on POSIX). Without this guard the finally crashes,
                # leaking the cancelled-flag check below and causing
                # spurious BackendCalledProcessError instead of
                # BackendCancelledError on the cancelled-during-cleanup
                # race.
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                else:
                    try:
                        await asyncio.wait_for(
                            proc.wait(), timeout=_CHILD_REAP_GRACE_S,
                        )
                    except asyncio.TimeoutError:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                        else:
                            await proc.wait()
            # Unregister + check cancelled flag in the same critical
            # section that pops `_inflight`. Mirrors `_run`'s contract:
            # if `cancel(session_id)` ran during the stream, surface
            # `BackendCancelledError` instead of mapping the SIGTERM
            # exit onto `BackendCalledProcessError`. The executor's
            # cancel arm catches the cancelled exception silently
            # (CANCELED was already emitted on the wire by its
            # cancel() handler).
            cancelled = False
            if session_id is not None:
                with self._inflight_lock:
                    self._inflight.pop(session_id, None)
                    cancelled = self._cancelled.pop(session_id, False)

        if cancelled:
            raise BackendCancelledError(
                binary=argv[0], session_id=session_id,
            )
        if timeout_hit:
            raise BackendTimeoutError(
                binary=argv[0],
                timeout=float(self._timeout) if self._timeout is not None else 0.0,
                session_id=session_id,
            )

        if rc is not None and rc != 0:
            stderr_bytes = b""
            if proc.stderr is not None:
                stderr_bytes = await proc.stderr.read()
            raise BackendCalledProcessError(
                binary=argv[0],
                returncode=rc,
                stderr=stderr_bytes.decode("utf-8", errors="replace"),
                stdout="",  # already streamed; consumer kept what it kept
                session_id=session_id,
            )

    def __repr__(self) -> str:
        suffix = f" data_dir={self._data_dir}" if self._data_dir else ""
        return (
            f"<DeveloperAgent version=0.5.0 "
            f"backends={sorted(self._backends)} "
            f"sandbox={self._sandbox.name} "
            f"sessions={len(self._sessions)}{suffix}>"
        )


# ---------------------------------------------------------------------------
# (de)serialization helpers
# ---------------------------------------------------------------------------


def _session_to_dict(sess: Session) -> Dict[str, Any]:
    return {
        "id": sess.id,
        "backend": sess.backend,
        "cwd": sess.cwd,
        "system_prompt": sess.system_prompt,
        "task_slug": sess.task_slug,
        "permission_mode": sess.permission_mode,
        "allowed_tools": list(sess.allowed_tools) if sess.allowed_tools else None,
        "tools": list(sess.tools) if sess.tools else None,
        "disallowed_tools": (
            list(sess.disallowed_tools) if sess.disallowed_tools else None
        ),
        "mcp_config": dict(sess.mcp_config) if sess.mcp_config else None,
        "created_at": sess.created_at,
        "last_used_at": sess.last_used_at,
        "turn_count": sess.turn_count,
        "nesting_depth": sess.nesting_depth,
        "metadata": sess.metadata,
        "_seq": sess._seq,
    }


def _dict_to_session(data: Dict[str, Any]) -> Session:
    allowed = data.get("allowed_tools")
    tools = data.get("tools")
    disallowed = data.get("disallowed_tools")
    mcp = data.get("mcp_config")
    return Session(
        id=data["id"],
        backend=data["backend"],
        cwd=data.get("cwd"),
        system_prompt=data.get("system_prompt"),
        task_slug=data.get("task_slug"),
        permission_mode=data.get("permission_mode"),
        allowed_tools=list(allowed) if allowed else None,
        tools=list(tools) if tools else None,
        disallowed_tools=list(disallowed) if disallowed else None,
        mcp_config=dict(mcp) if mcp else None,
        created_at=data.get("created_at", time.time()),
        last_used_at=data.get("last_used_at", time.time()),
        turn_count=data.get("turn_count", 0),
        nesting_depth=data.get("nesting_depth", 0),
        metadata=data.get("metadata") or {},
        _seq=data.get("_seq", 0),
    )
