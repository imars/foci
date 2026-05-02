"""Tests for nested MCP orchestration via `developer_spawn(mcp_enabled=True)`.

Surface under test:
- `Session.nesting_depth` field, persisted across rehydration.
- `DeveloperAgent.send` plumbs `FOCI_DEVELOPER_NESTING_DEPTH=<depth>`
  into the spawned CLI's environment.
- `developer_mcp_server._current_nesting_depth` reads that env, with
  defensive fallback for missing/malformed values.
- `developer_spawn(mcp_enabled=True)` wires the Foci MCP config into
  the peer's session and refuses spawns past `MAX_NESTING_DEPTH`.
- `developer_spawn(mcp_enabled=False)` (the default) is unaffected.
- Real-binary integration: an `mcp_enabled=True` peer's persisted
  session JSON contains the foci MCP config so the next
  `developer_send` would actually launch the CLI with `--mcp-config`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from src.agents.developer import DeveloperAgent
from src.runtime import developer_mcp_server, developer_policy


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.Popen so spawn/send don't try to invoke a real CLI.

    Captures argv, stdin, AND env so tests can verify the nesting-depth
    env var lands on the subprocess. Mocks `Popen` because `_run`
    switched to explicit Popen for cancellation support.
    """
    calls = []

    def fake_popen(cmd, *args, **kwargs):
        record = {
            "argv": list(cmd),
            "stdin": None,
            "env": kwargs.get("env"),
        }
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
def reset_sub_developer(tmp_path):
    """Replace the module-level sub-Developer singleton with one
    pointing at an isolated tmp data_dir."""
    developer_mcp_server._sub_developer = DeveloperAgent(
        data_dir=tmp_path / "developer-sub-test",
    )
    yield
    developer_mcp_server._sub_developer = None


@pytest.fixture
def clean_depth_env(monkeypatch):
    """Ensure the depth env var starts unset for each test, so tests
    that don't set it don't accidentally inherit the developer's own
    shell env (which is unlikely to have it, but defense in depth)."""
    monkeypatch.delenv("FOCI_DEVELOPER_NESTING_DEPTH", raising=False)


# ── Session.nesting_depth (dataclass + persistence) ───────────────────────


def test_session_defaults_to_depth_zero(tmp_path):
    """Backward compatibility: every existing call site that doesn't
    pass nesting_depth still gets depth 0."""
    agent = DeveloperAgent(data_dir=tmp_path / "d")
    sid = agent.new_session(task_slug="t")
    assert agent.get_session(sid).nesting_depth == 0


def test_session_nesting_depth_kwarg_recorded(tmp_path):
    agent = DeveloperAgent(data_dir=tmp_path / "d")
    sid = agent.new_session(task_slug="t", nesting_depth=2)
    assert agent.get_session(sid).nesting_depth == 2


def test_session_nesting_depth_persists_across_rehydration(tmp_path):
    """JSON written by one agent → second agent rehydrates the field.
    Pins the on-disk contract (a future refactor that drops
    nesting_depth from `_session_to_dict` / `_dict_to_session` would
    silently lose the depth and re-open recursion at depth 0)."""
    data_dir = tmp_path / "d"
    a = DeveloperAgent(data_dir=data_dir)
    sid = a.new_session(task_slug="t", nesting_depth=2)
    del a

    b = DeveloperAgent(data_dir=data_dir)
    rehydrated = b.get_session(sid)
    assert rehydrated.nesting_depth == 2


def test_old_session_json_without_nesting_depth_loads_as_zero(tmp_path):
    """Sessions persisted before this change won't have a
    `nesting_depth` key in their JSON. Rehydration must default to 0
    rather than crashing."""
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    (data_dir / "alpha").mkdir()
    (data_dir / "alpha" / "old-session.json").write_text(json.dumps({
        "id": "old-session",
        "backend": "claude",
        "task_slug": "alpha",
        "created_at": 1.0,
        "last_used_at": 1.0,
        "turn_count": 0,
    }))

    agent = DeveloperAgent(data_dir=data_dir)
    sess = agent.get_session("old-session")
    assert sess.nesting_depth == 0


# ── DeveloperAgent.send: env propagation ──────────────────────────────────


def test_send_passes_nesting_depth_env_var(captured, tmp_path):
    """The spawned CLI gets FOCI_DEVELOPER_NESTING_DEPTH matching the
    session's depth, so the MCP server inside that session can refuse
    further nesting at the right level."""
    agent = DeveloperAgent(data_dir=tmp_path / "d")
    sid = agent.new_session(task_slug="t", nesting_depth=2)
    agent.send(sid, "hi")

    env = captured[0]["env"]
    assert env is not None, "env must be set when nesting_depth is communicated"
    assert env.get("FOCI_DEVELOPER_NESTING_DEPTH") == "2"


def test_send_inherits_parent_env(captured, tmp_path, monkeypatch):
    """The depth env doesn't replace the rest of the env — PATH, HOME,
    PYTHONPATH, etc. must still flow through. Set a sentinel before
    send and verify it survives."""
    monkeypatch.setenv("FOCI_TEST_SENTINEL", "yes")
    agent = DeveloperAgent(data_dir=tmp_path / "d")
    sid = agent.new_session(task_slug="t", nesting_depth=1)
    agent.send(sid, "hi")

    env = captured[0]["env"]
    assert env.get("FOCI_TEST_SENTINEL") == "yes", (
        "send must layer env_extra on top of os.environ, not replace it"
    )


def test_send_at_depth_zero_still_sets_env(captured, tmp_path):
    """Even top-level sessions get the env var (set to '0'), so the
    MCP server inside them reads a deterministic value rather than
    inheriting whatever stale value might be in the operator's shell."""
    agent = DeveloperAgent(data_dir=tmp_path / "d")
    sid = agent.new_session(task_slug="t")  # default depth 0
    agent.send(sid, "hi")

    env = captured[0]["env"]
    assert env.get("FOCI_DEVELOPER_NESTING_DEPTH") == "0"


# ── _current_nesting_depth: env read with defensive fallback ─────────────


def test_current_nesting_depth_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_NESTING_DEPTH", raising=False)
    assert developer_mcp_server._current_nesting_depth() == 0


def test_current_nesting_depth_reads_env(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", "2")
    assert developer_mcp_server._current_nesting_depth() == 2


def test_current_nesting_depth_treats_garbage_as_zero(monkeypatch, capsys):
    """If something injects a non-int into the env, degrade to 0 and
    log loudly. Better to gate aggressively than to silently allow
    unbounded recursion when the parse fails."""
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", "not-an-int")
    assert developer_mcp_server._current_nesting_depth() == 0
    err = capsys.readouterr().err
    assert "[foci-mcp] developer_spawn" in err
    assert "not-an-int" in err


def test_current_nesting_depth_clamps_negative_to_zero(monkeypatch):
    """Defense in depth: a parent that sets a large negative value
    would otherwise extend the effective recursion ceiling by
    `MAX_NESTING_DEPTH - parent_depth` (e.g. -1000 → cap unreachable).
    Clamp so the lower bound is always 0."""
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", "-1000")
    assert developer_mcp_server._current_nesting_depth() == 0


# ── developer_spawn: mcp_enabled flag ────────────────────────────────────


def test_spawn_default_does_not_set_mcp_config(
    captured, reset_sub_developer, clean_depth_env,
):
    """Backward compatibility: every existing call to developer_spawn
    that doesn't pass mcp_enabled keeps the old text-only contract."""
    res = developer_mcp_server.developer_spawn(task_slug="alpha")
    assert res["ok"]
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    assert sess.mcp_config is None


def test_spawn_mcp_enabled_sets_foci_mcp_config(
    captured, reset_sub_developer, clean_depth_env,
):
    """With the flag, the new session carries developer_policy.MCP_CONFIG
    so its CLI invocation will include --mcp-config foci=..."""
    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    assert res["ok"]
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    assert sess.mcp_config == developer_policy.MCP_CONFIG


def test_spawn_mcp_enabled_send_emits_mcp_config_argv(
    captured, reset_sub_developer, clean_depth_env,
):
    """End-to-end on the in-process side: spawn mcp_enabled, then
    invoke send and verify the captured argv carries --mcp-config.
    Closes the loop between 'flag is on' and 'CLI is actually
    launched with the foci MCP server'."""
    spawn = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    res = developer_mcp_server.developer_send(
        session_id=spawn["session_id"], prompt="hi",
    )
    assert res["ok"]
    argv = captured[0]["argv"]
    assert "--mcp-config" in argv
    idx = argv.index("--mcp-config")
    payload = json.loads(argv[idx + 1])
    # Claude CLI's --mcp-config schema requires the top-level
    # mcpServers wrapper.
    assert "mcpServers" in payload
    assert payload["mcpServers"]["foci"]["args"][:2] == [
        "-m", "src.runtime.developer_mcp_server",
    ]


# ── developer_spawn: depth recording + guard ──────────────────────────────


def test_spawn_records_depth_one_at_top_level(
    captured, reset_sub_developer, clean_depth_env,
):
    """With no FOCI_DEVELOPER_NESTING_DEPTH env (i.e. the MCP server
    is hosted by a top-level Developer session at depth 0), the
    spawned peer is at depth 1."""
    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    assert sess.nesting_depth == 1


def test_spawn_records_depth_increments_from_env(
    captured, reset_sub_developer, monkeypatch,
):
    """When the MCP server runs inside a depth-2 Developer's session,
    a spawn produces a depth-3 peer. The env var carries the parent's
    depth into this MCP subprocess."""
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", "2")
    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    assert res["ok"]
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    assert sess.nesting_depth == 3


def test_spawn_refuses_mcp_enabled_past_max_depth(
    captured, reset_sub_developer, monkeypatch, capsys,
):
    """At parent depth = MAX, a new mcp-enabled peer would be at
    MAX+1 — refused with a clear error, no session created, log to
    stderr for the operator."""
    max_depth = developer_mcp_server.MAX_NESTING_DEPTH
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", str(max_depth))

    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    assert res["ok"] is False
    assert res["session_id"] is None
    assert "MAX_NESTING_DEPTH" in res["error"]
    assert str(max_depth) in res["error"]

    err = capsys.readouterr().err
    assert "[foci-mcp] developer_spawn" in err
    assert "refusing mcp-enabled spawn" in err

    # No session should have been registered.
    sub = developer_mcp_server._get_sub_developer()
    assert sub.list_sessions() == []


def test_spawn_allows_text_only_at_max_depth(
    captured, reset_sub_developer, monkeypatch,
):
    """Non-mcp peers are leaves — they cannot call developer_spawn
    themselves, so they don't contribute to runaway recursion. The
    depth guard does NOT apply to them, regardless of how deep we are."""
    monkeypatch.setenv(
        "FOCI_DEVELOPER_NESTING_DEPTH",
        str(developer_mcp_server.MAX_NESTING_DEPTH),
    )

    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=False,
    )
    assert res["ok"]
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    # Depth recorded but mcp_config NOT set.
    assert sess.mcp_config is None
    # Depth still incremented (harmless on a leaf, useful if the
    # session is ever later upgraded — though the API doesn't expose
    # that today).
    assert sess.nesting_depth == developer_mcp_server.MAX_NESTING_DEPTH + 1


def test_spawn_allows_mcp_enabled_just_below_max_depth(
    captured, reset_sub_developer, monkeypatch,
):
    """Boundary check: parent depth = MAX-1 → child at MAX, allowed."""
    max_depth = developer_mcp_server.MAX_NESTING_DEPTH
    monkeypatch.setenv("FOCI_DEVELOPER_NESTING_DEPTH", str(max_depth - 1))

    res = developer_mcp_server.developer_spawn(
        task_slug="alpha", mcp_enabled=True,
    )
    assert res["ok"]
    sess = developer_mcp_server._get_sub_developer().get_session(
        res["session_id"]
    )
    assert sess.nesting_depth == max_depth
    assert sess.mcp_config == developer_policy.MCP_CONFIG


# ── Real-binary integration: mcp_enabled survives JSON-RPC + persistence ──


@pytest.mark.timeout(30)
def test_mcp_server_subprocess_spawns_mcp_enabled_session(tmp_path):
    """Spawn the real MCP server, call developer_spawn(mcp_enabled=True)
    over JSON-RPC, then read the session JSON from disk to confirm
    `mcp_config` was persisted with the foci server entry. Closes the
    loop between the JSON-RPC tool call and what a future
    `developer_send` would actually launch."""
    repo_root = os.getcwd()
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    # Ensure the subprocess starts at depth 0 — independent of whatever
    # value the test runner inherited (CI envs sometimes leak vars).
    env.pop("FOCI_DEVELOPER_NESTING_DEPTH", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "src.runtime.developer_mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=str(tmp_path),
        env=env,
    )

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv():
        line = proc.stdout.readline()
        return json.loads(line) if line else None

    def call_tool(name, args, request_id):
        send({
            "jsonrpc": "2.0", "id": request_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })
        resp = recv()
        for item in resp["result"]["content"]:
            if item.get("type") == "text":
                return json.loads(item["text"])
        return None

    try:
        send({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "foci-test", "version": "0.0"},
            },
        })
        assert recv().get("id") == 1
        send({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        })

        spawn = call_tool(
            "developer_spawn",
            {
                "backend": "claude",
                "task_slug": "nested",
                "mcp_enabled": True,
            },
            request_id=2,
        )
        assert spawn["ok"], f"spawn failed: {spawn}"
        sid = spawn["session_id"]
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # The session JSON is in the archive (shutdown hook from PR #435
    # archives it on clean exit). Read it and verify mcp_config landed.
    archive = (
        tmp_path / "data" / "developer-sub" / "nested"
        / "_archive" / f"{sid}.json"
    )
    assert archive.exists(), (
        f"session JSON should be archived after clean exit; "
        f"stderr=\n{proc.stderr.read()}"
    )
    persisted = json.loads(archive.read_text())
    assert persisted["nesting_depth"] == 1
    assert persisted["mcp_config"] is not None
    # Claude CLI's --mcp-config schema requires the top-level
    # mcpServers wrapper.
    assert "mcpServers" in persisted["mcp_config"]
    assert persisted["mcp_config"]["mcpServers"]["foci"]["args"][:2] == [
        "-m", "src.runtime.developer_mcp_server",
    ]
