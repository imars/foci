"""Tests for the MCP server's shutdown hook that archives sub-sessions
before the subprocess exits.

Two layers:
- Unit: `_close_all_sub_sessions()` archives every session, is
  idempotent, tolerates `_sub_developer is None`, and continues past
  per-session failures.
- Integration: the real MCP server subprocess archives its sessions on
  both clean stdin-EOF exit and SIGTERM.

Without this hook, sub-sessions accumulate forever in
`data/developer-sub/<task_slug>/` whenever the model forgets to call
`developer_close`. The hook walks the registry and applies the same
archive-on-close contract used by every other code path.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys

import pytest

from src.runtime import developer_mcp_server


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.Popen so spawn/send don't try to invoke a real CLI.

    Same shape as the fixture in test_developer_mcp.py — duplicated here
    rather than imported because pytest doesn't make fixtures from one
    test module visible to another by default. Mocks `Popen` because
    `_run` switched to explicit Popen for cancellation support.
    """
    calls = []

    def fake_popen(cmd, *args, **kwargs):
        record = {"argv": list(cmd), "stdin": None}
        calls.append(record)

        class _FakePopen:
            returncode = 0

            def communicate(self, input=None, timeout=None):
                record["stdin"] = input
                return f"reply#{len(calls)}", ""

            def poll(self):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        return _FakePopen()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return calls


@pytest.fixture
def isolated_sub_developer(tmp_path):
    """Replace the module-level sub-Developer singleton with one
    pointing at an isolated tmp data_dir, so shutdown-hook tests don't
    pollute the real registry. Yields the data_dir for assertions."""
    from src.agents.developer import DeveloperAgent

    data_dir = tmp_path / "developer-sub-test"
    developer_mcp_server._sub_developer = DeveloperAgent(data_dir=data_dir)
    yield data_dir
    developer_mcp_server._sub_developer = None


# ── Unit tests for _close_all_sub_sessions ────────────────────────────────


def test_close_all_archives_active_sessions(captured, isolated_sub_developer):
    """Active session JSONs move to per-task `_archive/` directories,
    matching the contract used by `developer_close`."""
    data_dir = isolated_sub_developer
    spawn_a = developer_mcp_server.developer_spawn(task_slug="alpha")
    spawn_b = developer_mcp_server.developer_spawn(task_slug="beta")
    assert spawn_a["ok"] and spawn_b["ok"]

    sid_a = spawn_a["session_id"]
    sid_b = spawn_b["session_id"]

    # Sanity: active JSONs landed on disk before we close.
    assert (data_dir / "alpha" / f"{sid_a}.json").exists()
    assert (data_dir / "beta" / f"{sid_b}.json").exists()

    closed = developer_mcp_server._close_all_sub_sessions()
    assert closed == 2

    # Active gone, archive present.
    assert not (data_dir / "alpha" / f"{sid_a}.json").exists()
    assert (data_dir / "alpha" / "_archive" / f"{sid_a}.json").exists()
    assert not (data_dir / "beta" / f"{sid_b}.json").exists()
    assert (data_dir / "beta" / "_archive" / f"{sid_b}.json").exists()


def test_close_all_drops_session_from_registry(
    captured, isolated_sub_developer,
):
    """The in-memory registry must be empty after the hook runs, so
    a second call on the same agent is a no-op (and a follow-up
    `developer_list` returns empty)."""
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")
    assert spawn["ok"]

    developer_mcp_server._close_all_sub_sessions()
    assert developer_mcp_server._sub_developer.list_sessions() == []


def test_close_all_idempotent(captured, isolated_sub_developer):
    """Second call sees an empty registry and reports 0 — important
    because both main's finally and atexit may run for the same exit."""
    developer_mcp_server.developer_spawn(task_slug="alpha")
    assert developer_mcp_server._close_all_sub_sessions() == 1
    assert developer_mcp_server._close_all_sub_sessions() == 0


def test_close_all_tolerates_uninitialized_sub_developer(monkeypatch):
    """If no MCP tool ever fired in this subprocess, `_sub_developer`
    is still None. The hook must not crash on an empty subprocess."""
    monkeypatch.setattr(developer_mcp_server, "_sub_developer", None)
    assert developer_mcp_server._close_all_sub_sessions() == 0


def test_close_all_continues_past_per_session_failures(
    captured, isolated_sub_developer, monkeypatch, capsys,
):
    """One bad session shouldn't strand the rest. Each close runs in
    its own try/except; failures get logged to stderr but don't halt
    the loop. Best-effort cleanup is the right shape for shutdown."""
    spawn_a = developer_mcp_server.developer_spawn(task_slug="alpha")
    spawn_b = developer_mcp_server.developer_spawn(task_slug="beta")

    agent = developer_mcp_server._sub_developer
    real_close = agent.close_session
    bad_id = spawn_a["session_id"]

    def selectively_fail(sid):
        if sid == bad_id:
            raise RuntimeError("simulated archive failure")
        return real_close(sid)

    monkeypatch.setattr(agent, "close_session", selectively_fail)

    closed = developer_mcp_server._close_all_sub_sessions()
    assert closed == 1  # only beta succeeded

    err = capsys.readouterr().err
    assert "[foci-mcp] shutdown_close" in err
    assert bad_id in err
    assert "simulated archive failure" in err


# ── Unit tests for shutdown-hook installation ─────────────────────────────


def test_install_shutdown_hooks_registers_atexit(monkeypatch):
    """The hook must be wired via atexit so interpreter teardown (after
    SystemExit, unhandled exceptions, or normal exit) still archives
    sessions."""
    registered = []
    monkeypatch.setattr(
        "atexit.register", lambda fn, *a, **kw: registered.append(fn),
    )
    monkeypatch.setattr("signal.signal", lambda *a, **kw: None)

    developer_mcp_server._install_shutdown_hooks()
    assert developer_mcp_server._close_all_sub_sessions in registered


def test_install_shutdown_hooks_installs_sigterm_handler(monkeypatch):
    """SIGTERM must be wired so the parent (or operator) terminating
    this subprocess politely still triggers archive."""
    handlers = {}

    def fake_signal(signum, handler):
        handlers[signum] = handler

    monkeypatch.setattr("signal.signal", fake_signal)
    monkeypatch.setattr("atexit.register", lambda fn, *a, **kw: None)

    developer_mcp_server._install_shutdown_hooks()
    assert signal.SIGTERM in handlers


def test_sigterm_handler_runs_cleanup_then_os_exit(monkeypatch):
    """The handler must run `_close_all_sub_sessions` synchronously
    and then call `os._exit` directly — NOT `sys.exit`. Why: anyio's
    TaskGroup (which FastMCP's stdio transport uses) catches SystemExit
    inside its machinery and stalls the loop's shutdown, leaving the
    process alive past SIGTERM. os._exit sidesteps that entirely.

    Pinning the contract here so a future "let's just use sys.exit"
    refactor immediately fails the test instead of stalling production
    SIGTERMs.
    """
    captured_handler = []

    def fake_signal(signum, handler):
        if signum == signal.SIGTERM:
            captured_handler.append(handler)

    monkeypatch.setattr("signal.signal", fake_signal)
    monkeypatch.setattr("atexit.register", lambda fn, *a, **kw: None)

    developer_mcp_server._install_shutdown_hooks()
    assert captured_handler, "SIGTERM handler not installed"

    cleanup_calls = []
    monkeypatch.setattr(
        developer_mcp_server,
        "_close_all_sub_sessions",
        lambda: cleanup_calls.append(True),
    )

    exit_codes = []

    def fake_os_exit(code):
        exit_codes.append(code)
        # Simulate process death so the handler returns instead of
        # actually exiting the test runner.
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", fake_os_exit)

    with pytest.raises(SystemExit):
        captured_handler[0](signal.SIGTERM, None)

    assert cleanup_calls, "cleanup must run before os._exit"
    assert exit_codes == [128 + signal.SIGTERM]


def test_sigterm_handler_exits_even_if_cleanup_raises(monkeypatch):
    """If `_close_all_sub_sessions` itself raises (shouldn't, but defense
    in depth), the handler must still call `os._exit` so the process
    actually dies. A SIGTERM that doesn't terminate is worse than one
    that doesn't archive."""
    captured_handler = []

    def fake_signal(signum, handler):
        if signum == signal.SIGTERM:
            captured_handler.append(handler)

    monkeypatch.setattr("signal.signal", fake_signal)
    monkeypatch.setattr("atexit.register", lambda fn, *a, **kw: None)

    developer_mcp_server._install_shutdown_hooks()
    assert captured_handler

    def boom():
        raise RuntimeError("cleanup blew up")

    monkeypatch.setattr(
        developer_mcp_server, "_close_all_sub_sessions", boom,
    )

    exit_codes = []

    def fake_os_exit(code):
        exit_codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", fake_os_exit)

    # The cleanup raises, but the finally runs os._exit (which we've
    # rerouted to SystemExit so we can assert).
    with pytest.raises((RuntimeError, SystemExit)):
        captured_handler[0](signal.SIGTERM, None)

    assert exit_codes == [128 + signal.SIGTERM], (
        "os._exit must run even when cleanup raises"
    )


def test_install_shutdown_hooks_tolerates_signal_unavailable(monkeypatch):
    """On Windows or in restricted contexts (e.g. signal called from a
    non-main thread), signal.signal raises. The hook must still
    register atexit so clean exits at least are covered."""
    registered = []
    monkeypatch.setattr(
        "atexit.register", lambda fn, *a, **kw: registered.append(fn),
    )

    def boom(*args, **kwargs):
        raise ValueError("signal only works in main thread of the main interpreter")

    monkeypatch.setattr("signal.signal", boom)

    # Must not raise.
    developer_mcp_server._install_shutdown_hooks()
    assert developer_mcp_server._close_all_sub_sessions in registered


def test_main_runs_close_all_in_finally(monkeypatch):
    """Even if mcp.run raises, sub-sessions still get archived. The
    re-raise contract is preserved — we don't swallow the underlying
    error."""
    monkeypatch.setattr(developer_mcp_server, "_install_shutdown_hooks", lambda: None)

    def boom(transport):
        raise RuntimeError("simulated mcp.run failure")

    monkeypatch.setattr(developer_mcp_server.mcp, "run", boom)

    closed_calls = []
    monkeypatch.setattr(
        developer_mcp_server,
        "_close_all_sub_sessions",
        lambda: closed_calls.append(True),
    )

    with pytest.raises(RuntimeError, match="simulated mcp.run failure"):
        developer_mcp_server.main()

    assert closed_calls, "close_all_sub_sessions must run before re-raise"


# ── Real-binary integration: subprocess archives on shutdown ──────────────


def _spawn_session_via_jsonrpc(proc, *, task_slug):
    """Drive the MCP subprocess through initialize + tools/call
    `developer_spawn` over JSON-RPC, return the session id.

    Mirrors the handshake used by
    `test_mcp_server_subprocess_developer_lifecycle_round_trip` in
    test_developer_mcp.py.
    """
    request_id = [0]

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv():
        line = proc.stdout.readline()
        return json.loads(line) if line else None

    def call_tool(name, args):
        request_id[0] += 1
        send({
            "jsonrpc": "2.0", "id": request_id[0],
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })
        resp = recv()
        # FastMCP wraps the tool's dict return as a content array of
        # text items; unwrap.
        content = resp["result"]["content"]
        for item in content:
            if item.get("type") == "text":
                return json.loads(item["text"])
        return None

    request_id[0] += 1
    send({
        "jsonrpc": "2.0", "id": request_id[0], "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "foci-test", "version": "0.0"},
        },
    })
    init_resp = recv()
    assert init_resp is not None and "result" in init_resp

    send({
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
        "params": {},
    })

    spawn = call_tool("developer_spawn", {
        "backend": "claude",
        "task_slug": task_slug,
    })
    assert spawn["ok"], f"spawn failed: {spawn}"
    return spawn["session_id"]


def _spawn_mcp_server(tmp_path):
    """Spawn the real MCP server subprocess from `tmp_path` so the
    sub-Developer's relative `data/developer-sub/` lands in tmp_path,
    not in the working tree.

    PYTHONPATH points at the repo root so `python -m
    src.runtime.developer_mcp_server` can still find its imports
    despite cwd being elsewhere.
    """
    repo_root = os.getcwd()
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen(
        [sys.executable, "-m", "src.runtime.developer_mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=str(tmp_path),
        env=env,
    )


@pytest.mark.timeout(30)
def test_subprocess_archives_sessions_on_clean_exit(tmp_path):
    """Clean-exit path: stdin EOF → mcp.run returns → main's finally
    archives sessions → atexit fires (no-op since registry empty)."""
    proc = _spawn_mcp_server(tmp_path)
    try:
        sid = _spawn_session_via_jsonrpc(proc, task_slug="cleanexit")

        # Trigger clean shutdown.
        proc.stdin.close()
        rc = proc.wait(timeout=10)

        active = (
            tmp_path / "data" / "developer-sub" / "cleanexit"
            / f"{sid}.json"
        )
        archive = (
            tmp_path / "data" / "developer-sub" / "cleanexit"
            / "_archive" / f"{sid}.json"
        )
        stderr_text = proc.stderr.read()
        assert archive.exists(), (
            f"session JSON should be archived on clean exit "
            f"(rc={rc}, stderr=\n{stderr_text})"
        )
        assert not active.exists(), (
            "active session JSON should not survive shutdown"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.timeout(30)
@pytest.mark.skipif(
    sys.platform == "win32", reason="SIGTERM semantics differ on Windows",
)
def test_subprocess_archives_sessions_on_sigterm(tmp_path):
    """SIGTERM path: handler converts SIGTERM into SystemExit, main's
    finally + atexit run, sessions get archived. Without the handler
    the default behavior would kill the process without cleanup, so
    this test pins that the hook is actually wired."""
    proc = _spawn_mcp_server(tmp_path)
    try:
        sid = _spawn_session_via_jsonrpc(proc, task_slug="sigtermexit")

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10)

        active = (
            tmp_path / "data" / "developer-sub" / "sigtermexit"
            / f"{sid}.json"
        )
        archive = (
            tmp_path / "data" / "developer-sub" / "sigtermexit"
            / "_archive" / f"{sid}.json"
        )
        stderr_text = proc.stderr.read()
        assert archive.exists(), (
            f"session JSON should be archived after SIGTERM "
            f"(rc={rc}, stderr=\n{stderr_text})"
        )
        assert not active.exists(), (
            "active session JSON should not survive SIGTERM shutdown"
        )
        # Conventional exit code for signal-terminated processes:
        # 128 + SIGTERM (15) = 143 on POSIX.
        assert rc == 128 + signal.SIGTERM, (
            f"expected exit code {128 + signal.SIGTERM}, got {rc}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.timeout(30)
def test_subprocess_archives_multiple_sessions_on_exit(tmp_path):
    """When the model spawned multiple peers across multiple task
    slugs, all of them get archived — not just the most recent. Pins
    that we walk the full registry, not a single slug."""
    proc = _spawn_mcp_server(tmp_path)
    try:
        sid_alpha = _spawn_session_via_jsonrpc(proc, task_slug="multi-alpha")
        sid_beta = _spawn_session_via_jsonrpc(proc, task_slug="multi-beta")
        assert sid_alpha != sid_beta

        proc.stdin.close()
        rc = proc.wait(timeout=10)

        for slug, sid in [("multi-alpha", sid_alpha), ("multi-beta", sid_beta)]:
            archive = (
                tmp_path / "data" / "developer-sub" / slug
                / "_archive" / f"{sid}.json"
            )
            assert archive.exists(), (
                f"session {sid} (slug={slug}) should be archived "
                f"(rc={rc})"
            )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
