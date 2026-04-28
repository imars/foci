"""Tests for MCP integration in the Developer harness.

Three layers:
- Argv emission: ClaudeFamilyBackend serializes mcp_config to JSON and
  emits it as `--mcp-config <json>`.
- Session lifecycle: mcp_config flows through new_session, send,
  persistence, and rehydration.
- Server: the developer_mcp_server module registers `coder_run` as an
  MCP tool — verified two ways: (a) introspecting the server's
  registered tools at the Python level (no subprocess), and (b) a
  real-binary integration test that spawns the server as a subprocess
  and lists tools over MCP stdio.
"""

import asyncio
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src.agents.developer import (
    ClaudeFamilyBackend,
    DeveloperAgent,
    OpenCodeBackend,
)
from src.runtime import developer_mcp_server, developer_policy


# ── Fixture: capture subprocess.run argv ───────────────────────────────────


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.run and record every invocation's argv."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({"argv": list(cmd), "stdin": kwargs.get("input")})
        result = Mock()
        result.stdout = f"reply#{len(calls)}"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


# ── Backend argv emission ──────────────────────────────────────────────────


def test_no_mcp_config_means_no_flag_emitted(captured):
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "hi")
    assert "--mcp-config" not in captured[0]["argv"]


def test_mcp_config_serialized_as_single_json_arg(captured):
    """Claude Code's --mcp-config takes a JSON string. Each call must
    pass the config as one argv arg, not split per server."""
    cfg = {
        "foci": {"command": "python", "args": ["-m", "fooci.mcp"]},
        "other": {"type": "sse", "url": "http://localhost:9999"},
    }
    agent = DeveloperAgent()
    sid = agent.new_session(mcp_config=cfg)
    agent.send(sid, "hi")
    argv = captured[0]["argv"]

    assert "--mcp-config" in argv
    idx = argv.index("--mcp-config")
    payload = argv[idx + 1]
    parsed = json.loads(payload)
    assert parsed == cfg


def test_mcp_config_emitted_on_resume_too(captured):
    """Like the other Claude Code flags — its session store doesn't
    persist mcp_config between invocations, so we re-emit each turn."""
    cfg = {"foci": {"command": "python", "args": ["-m", "x"]}}
    agent = DeveloperAgent()
    sid = agent.new_session(mcp_config=cfg)
    agent.send(sid, "first")
    agent.send(sid, "second")
    for call in captured:
        assert "--mcp-config" in call["argv"]


def test_mcp_config_persisted_and_rehydrated(tmp_path, captured):
    cfg = {"foci": {"command": "python", "args": ["-m", "x"]}}
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.find_or_new(task_slug="alpha", mcp_config=cfg)

    fresh = DeveloperAgent(data_dir=tmp_path)
    sess = fresh.get_session(sid)
    assert sess.mcp_config == cfg

    fresh.send(sid, "after-restart")
    argv = captured[-1]["argv"]
    idx = argv.index("--mcp-config")
    assert json.loads(argv[idx + 1]) == cfg


def test_old_persisted_session_without_mcp_config_rehydrates(tmp_path):
    """Forward-compat: a session JSON written before this PR (no
    mcp_config key) must rehydrate cleanly with mcp_config=None."""
    sid = "fixed-id-cafef00d"
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / f"{sid}.json").write_text(json.dumps({
        "id": sid,
        "backend": "claude",
        "task_slug": "alpha",
        "permission_mode": "bypassPermissions",
        "tools": ["Read", "Edit"],
        "disallowed_tools": ["Bash(curl:*)"],
        "metadata": {},
        "_seq": 0,
    }))
    fresh = DeveloperAgent(data_dir=tmp_path)
    sess = fresh.get_session(sid)
    assert sess.mcp_config is None
    # Other fields untouched.
    assert sess.permission_mode == "bypassPermissions"
    assert sess.tools == ["Read", "Edit"]


def test_find_or_new_warns_on_mcp_config_mismatch(captured, capsys):
    cfg_a = {"foci": {"command": "python", "args": ["-m", "x"]}}
    cfg_b = {"foci": {"command": "python", "args": ["-m", "y"]}}
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", mcp_config=cfg_a)
    agent.find_or_new(task_slug="alpha", mcp_config=cfg_b)
    out = capsys.readouterr().out
    assert "ignoring requested mcp_config" in out


def test_opencode_backend_signature_accepts_mcp_config():
    """Protocol expansion check: OpenCodeBackend.build_argv must accept
    mcp_config even though it just raises."""
    backend = OpenCodeBackend()
    with pytest.raises(NotImplementedError):
        backend.build_argv(
            "sid", True, None,
            mcp_config={"foci": {"command": "x", "args": []}},
        )


def test_claude_family_default_argv_has_no_mcp_flag():
    backend = ClaudeFamilyBackend(name="claude", binary="claude")
    argv = backend.build_argv("sid-1", is_first_turn=True, system_prompt=None)
    assert "--mcp-config" not in argv


# ── Default policy ──────────────────────────────────────────────────────────


def test_default_policy_includes_foci_mcp_server():
    """The shipped MCP_CONFIG must wire the foci server as a stdio
    subprocess with the same Python interpreter PARuntime is running
    under (so deps from the venv are visible to the subprocess)."""
    cfg = developer_policy.MCP_CONFIG
    assert "foci" in cfg
    assert cfg["foci"]["command"] == sys.executable
    assert cfg["foci"]["args"][:2] == ["-m", "src.runtime.developer_mcp_server"]


# ── Server tool registration (Python-level introspection) ──────────────────


def test_server_registers_coder_run_tool():
    """FastMCP exposes registered tools on the server instance. The
    coder_run callable must be there with the expected name."""
    tools_obj = developer_mcp_server.mcp._tool_manager.list_tools()
    # FastMCP returns an iterable of Tool objects; depending on SDK
    # version, may be sync or async. Normalize.
    if asyncio.iscoroutine(tools_obj):
        tools_obj = asyncio.get_event_loop().run_until_complete(tools_obj)
    names = [t.name for t in tools_obj]
    assert "coder_run" in names


def test_server_coder_run_surfaces_init_failure_cleanly(monkeypatch):
    """If runtime initialization throws, the tool returns a structured
    error rather than crashing the server."""
    def boom(*args, **kwargs):
        raise RuntimeError("simulated init failure")

    monkeypatch.setattr(developer_mcp_server, "_get_runtime", boom)

    result = developer_mcp_server.coder_run(prompt="write a fizzbuzz")
    assert result["ok"] is False
    assert "failed to initialize Foci runtime" in result["error"]


def test_server_coder_run_surfaces_executor_failure_cleanly(monkeypatch):
    """If executor.execute throws, the tool reports it without
    crashing — the model can read the error and recover."""
    fake_runtime = Mock()
    fake_runtime.executor.execute.side_effect = RuntimeError("kaboom")
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        lambda: fake_runtime,
    )

    result = developer_mcp_server.coder_run(prompt="write a fizzbuzz")
    assert result["ok"] is False
    assert "Coder execution failed" in result["error"]
    assert "kaboom" in result["error"]


def test_server_coder_run_passes_prompt_to_executor(monkeypatch):
    fake_runtime = Mock()
    fake_runtime.executor.execute.return_value = ("file written", "END")
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        lambda: fake_runtime,
    )

    result = developer_mcp_server.coder_run(
        prompt="write a fizzbuzz",
        target_file="fb.py",
    )
    assert result["ok"] is True
    assert result["output"] == "file written"
    assert result["target_file"] == "fb.py"

    # The state passed to executor includes the prompt as a HumanMessage
    # and the target_file in focus_manifest.
    call_args = fake_runtime.executor.execute.call_args
    state = call_args.args[0]
    manifest = call_args.args[1]
    assert state["messages"][0].content == "write a fizzbuzz"
    assert manifest["target_filename"] == "fb.py"


def test_server_coder_run_uses_caller_task_slug(monkeypatch):
    """Without an explicit task_slug, two MCP coder calls collide on
    out/mcp-coder-call/. Callers must pass the parent task's slug to
    isolate writes."""
    fake_runtime = Mock()
    fake_runtime.executor.execute.return_value = ("ok", "END")
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        lambda: fake_runtime,
    )

    developer_mcp_server.coder_run(prompt="hi", task_slug="parent-task")
    state = fake_runtime.executor.execute.call_args.args[0]
    assert state["task_slug"] == "parent-task"


def test_server_coder_run_falls_back_to_shared_slug_without_caller_slug(monkeypatch):
    """Documented degradation: no task_slug ⇒ everyone shares
    'mcp-coder-call'. We assert the constant explicitly so a future
    rename forces this test to update intentionally."""
    fake_runtime = Mock()
    fake_runtime.executor.execute.return_value = ("ok", "END")
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        lambda: fake_runtime,
    )

    developer_mcp_server.coder_run(prompt="hi")  # no task_slug
    state = fake_runtime.executor.execute.call_args.args[0]
    assert state["task_slug"] == developer_mcp_server._FALLBACK_TASK_SLUG


def test_server_coder_run_logs_init_failure_to_stderr(monkeypatch, capsys):
    """Operators tailing the MCP subprocess's stderr need to see
    failures — the structured `{"ok": False, ...}` only reaches the
    model, not the human."""
    def boom():
        raise RuntimeError("pretend init exploded")

    monkeypatch.setattr(developer_mcp_server, "_get_runtime", boom)
    developer_mcp_server.coder_run(prompt="hi")

    err = capsys.readouterr().err
    assert "[foci-mcp] coder_run" in err
    assert "pretend init exploded" in err


def test_server_coder_run_logs_executor_failure_to_stderr(monkeypatch, capsys):
    fake_runtime = Mock()
    fake_runtime.executor.execute.side_effect = RuntimeError("kaboom")
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        lambda: fake_runtime,
    )

    developer_mcp_server.coder_run(prompt="hi")
    err = capsys.readouterr().err
    assert "[foci-mcp] coder_run" in err
    assert "Coder execution failed" in err
    assert "kaboom" in err


# ── Real-binary integration: server actually starts and lists tools ────────


@pytest.mark.timeout(30)
def test_mcp_server_subprocess_responds_to_tools_list():
    """Spawn the real MCP server as a subprocess and exchange the
    minimum JSON-RPC handshake to enumerate tools. Catches "import
    breaks at boot" / "tool not registered" / "stdio transport
    misconfigured" regressions that the Python-level tests miss.

    The timeout guards CI: if the MCP SDK ever changes how it handles
    stdin EOF (or the handshake stalls for any reason), we'd rather
    fail fast than hang the build for 10 minutes.
    """
    proc = subprocess.Popen(
        [sys.executable, "-m", "src.runtime.developer_mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv():
        line = proc.stdout.readline()
        return json.loads(line) if line else None

    try:
        # Initialize handshake.
        send({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "foci-test", "version": "0.0"},
            },
        })
        init_resp = recv()
        assert init_resp is not None, "server didn't respond to initialize"
        assert init_resp.get("id") == 1
        assert "result" in init_resp

        send({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        })

        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools_resp = recv()
        assert tools_resp is not None
        assert tools_resp.get("id") == 2
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert "coder_run" in tool_names
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
