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
    """Patch subprocess.Popen and record every invocation's argv + env.

    `env` is captured because the nesting-depth contract (set by
    `DeveloperAgent.send` for sub-sessions) is verified by inspecting
    the env that reached the subprocess, not the argv. Mocks `Popen`
    rather than `subprocess.run` because `_run` switched to explicit
    Popen for cancellation support.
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
        "mcpServers": {
            "foci": {"command": "python", "args": ["-m", "fooci.mcp"]},
            "other": {"type": "sse", "url": "http://localhost:9999"},
        },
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
    cfg = {"mcpServers": {"foci": {"command": "python", "args": ["-m", "x"]}}}
    agent = DeveloperAgent()
    sid = agent.new_session(mcp_config=cfg)
    agent.send(sid, "first")
    agent.send(sid, "second")
    for call in captured:
        assert "--mcp-config" in call["argv"]


def test_mcp_config_persisted_and_rehydrated(tmp_path, captured):
    cfg = {"mcpServers": {"foci": {"command": "python", "args": ["-m", "x"]}}}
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
    cfg_a = {"mcpServers": {"foci": {"command": "python", "args": ["-m", "x"]}}}
    cfg_b = {"mcpServers": {"foci": {"command": "python", "args": ["-m", "y"]}}}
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
            mcp_config={"mcpServers": {"foci": {"command": "x", "args": []}}},
        )


def test_claude_family_default_argv_has_no_mcp_flag():
    backend = ClaudeFamilyBackend(name="claude", binary="claude")
    argv = backend.build_argv("sid-1", is_first_turn=True, system_prompt=None)
    assert "--mcp-config" not in argv


# ── Default policy ──────────────────────────────────────────────────────────


def test_default_policy_includes_foci_mcp_server():
    """The shipped MCP_CONFIG must wire the foci server as a stdio
    subprocess with the same Python interpreter PARuntime is running
    under (so deps from the venv are visible to the subprocess), and
    must be wrapped in the top-level `mcpServers` key Claude CLI's
    schema requires."""
    cfg = developer_policy.MCP_CONFIG
    assert "mcpServers" in cfg
    inner = cfg["mcpServers"]
    assert "foci" in inner
    assert inner["foci"]["command"] == sys.executable
    assert inner["foci"]["args"][:2] == ["-m", "src.runtime.developer_mcp_server"]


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


# ── Git tools: registration + behavior ─────────────────────────────────────


def test_server_registers_all_git_tools():
    """The dedicated git tools + the generic dispatch all land
    alongside coder_run."""
    tools_obj = developer_mcp_server.mcp._tool_manager.list_tools()
    if asyncio.iscoroutine(tools_obj):
        tools_obj = asyncio.get_event_loop().run_until_complete(tools_obj)
    names = {t.name for t in tools_obj}
    assert {
        "coder_run",
        "git_status",
        "git_diff",
        "git_commit",
        "git_expert_process",
    } <= names


def test_git_status_returns_raw_and_classified(monkeypatch):
    """Successful path: raw text + classified dict, both surfaced."""
    import src.skills.git_skill as git_skill

    monkeypatch.setattr(
        git_skill, "git_status", lambda repo_path=None: "On branch main",
    )
    monkeypatch.setattr(
        git_skill, "classify_status",
        lambda repo_path=None: {"branch": "main", "dirty": False},
    )
    result = developer_mcp_server.git_status()
    assert result["ok"] is True
    assert result["raw"] == "On branch main"
    assert result["classified"] == {"branch": "main", "dirty": False}
    assert result["error"] is None


def test_git_status_surfaces_failure_cleanly(monkeypatch, capsys):
    import src.skills.git_skill as git_skill

    def boom(repo_path=None):
        raise RuntimeError("not a repo")

    monkeypatch.setattr(git_skill, "git_status", boom)
    result = developer_mcp_server.git_status()
    assert result["ok"] is False
    assert "not a repo" in result["error"]
    assert "[foci-mcp] git_status" in capsys.readouterr().err


def test_git_status_passes_repo_path_through(monkeypatch):
    import src.skills.git_skill as git_skill
    captured = {}

    def fake_status(repo_path=None):
        captured["status_repo"] = repo_path
        return ""

    def fake_classify(repo_path=None):
        captured["classify_repo"] = repo_path
        return {}

    monkeypatch.setattr(git_skill, "git_status", fake_status)
    monkeypatch.setattr(git_skill, "classify_status", fake_classify)
    developer_mcp_server.git_status(repo_path="/some/repo")
    assert captured == {"status_repo": "/some/repo", "classify_repo": "/some/repo"}


def test_git_diff_passes_through_kwargs(monkeypatch):
    import src.skills.git_skill as git_skill
    captured = {}

    def fake_diff(staged=False, paths=None, name_only=False, repo_path=None):
        captured.update({
            "staged": staged, "paths": paths,
            "name_only": name_only, "repo_path": repo_path,
        })
        return "diff --git a/foo b/foo\n"

    monkeypatch.setattr(git_skill, "git_diff", fake_diff)
    result = developer_mcp_server.git_diff(
        staged=True, paths=["a.py"], name_only=False, repo_path="/r",
    )
    assert result["ok"] is True
    assert result["diff"].startswith("diff --git")
    assert captured == {
        "staged": True, "paths": ["a.py"],
        "name_only": False, "repo_path": "/r",
    }


def test_git_diff_surfaces_failure_cleanly(monkeypatch, capsys):
    import src.skills.git_skill as git_skill

    def boom(**kwargs):
        raise RuntimeError("repo gone")

    monkeypatch.setattr(git_skill, "git_diff", boom)
    result = developer_mcp_server.git_diff()
    assert result["ok"] is False
    assert "repo gone" in result["error"]
    assert "[foci-mcp] git_diff" in capsys.readouterr().err


def test_git_commit_routes_through_git_expert(monkeypatch):
    """commit_flow guards (conventional message, secret scan, access
    model) live in GitExpertAgent. The tool must dispatch there with
    execute=True and propagate the structured commit_result back."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.return_value = {
        "ok": True,
        "intent": "commit_flow",
        "commit_result": {
            "ok": True,
            "sha_short": "abc1234",
            "secrets": [],
            "output": "Committed: feat: add X\nCommit: abc1234",
        },
    }
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    result = developer_mcp_server.git_commit(
        message="feat: add foo",
        paths=["foo.py"],
        repo_path="/r",
    )
    assert result == {
        "ok": True, "sha_short": "abc1234", "secrets": [], "error": None,
    }

    call = fake_runtime.git_expert.process.call_args
    assert call.kwargs["execute"] is True
    ctx = call.kwargs["context"]
    assert ctx["message"] == "feat: add foo"
    assert ctx["paths"] == ["foo.py"]
    assert ctx["repo_path"] == "/r"
    # The task prefix must contain a live commit_flow keyword from
    # git_expert.yaml; test_git_commit_smoke_classifies_as_commit_flow
    # locks that contract against the real agent.
    assert "make a commit" in call.kwargs["task"].lower()


def test_git_commit_drops_none_kwargs_from_context(monkeypatch):
    """The commit_flow recipe's `requires` validation checks for
    truthy ctx values. Passing None-keys would shadow that, so we drop
    them — missing args read as missing, not as explicit None."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.return_value = {
        "ok": True,
        "commit_result": {"ok": True, "sha_short": "x"},
    }
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    developer_mcp_server.git_commit(message="docs: y")
    ctx = fake_runtime.git_expert.process.call_args.kwargs["context"]
    assert "paths" not in ctx
    assert "repo_path" not in ctx
    # Booleans with their default False ARE retained — they're a real
    # signal even when False.
    assert ctx.get("skip_secret_scan") is False
    assert ctx.get("allow_empty") is False


def test_git_commit_surfaces_recipe_refusal_cleanly(monkeypatch, capsys):
    """When commit_flow refuses (bad message, secret findings, etc.),
    the recipe's commit_result has ok=False + error. The MCP tool
    must surface that, log to stderr, and return ok=False."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.return_value = {
        "ok": True,
        "commit_result": {
            "ok": False,
            "error": "commit message must use conventional format",
            "secrets": [],
        },
    }
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    result = developer_mcp_server.git_commit(message="random words here")
    assert result["ok"] is False
    assert "conventional format" in result["error"]
    assert "[foci-mcp] git_commit" in capsys.readouterr().err


def test_git_commit_surfaces_runtime_init_failure(monkeypatch, capsys):
    def boom():
        raise RuntimeError("LLM provider missing")

    monkeypatch.setattr(developer_mcp_server, "_get_runtime", boom)
    result = developer_mcp_server.git_commit(message="feat: x")
    assert result["ok"] is False
    assert "LLM provider missing" in result["error"]
    assert "[foci-mcp] git_commit" in capsys.readouterr().err


# ── Smoke tests against the REAL GitExpertAgent (no mocking) ───────────────


def test_git_commit_smoke_classifies_as_commit_flow():
    """Lock-in for the load-bearing task prefix.

    The MCP tool builds task=f"make a commit: {message}". That prefix
    must contain a keyword registered for `commit_flow` in
    git_expert.yaml — otherwise the keyword classifier silently falls
    through to `inspect` and the commit_flow recipe never runs.

    This test instantiates a real GitExpertAgent (no LLM, so keyword
    fallback wins) and asserts that the prefix the tool uses actually
    classifies the way we expect. A future yaml refactor that drops
    the matching keyword fails this test loudly.
    """
    from src.agents.git_expert import GitExpertAgent

    agent = GitExpertAgent(llm=None, llm_provider=None)  # keyword classifier only
    # Mirror the exact prefix the MCP tool builds.
    task = "make a commit: feat: add hello"
    assert agent.classify_intent(task) == "commit_flow"


def test_git_commit_smoke_produces_commit_result_key(tmp_path):
    """Lock-in for the report shape the MCP tool reads.

    git_commit reads `report["commit_result"]` to extract sha_short,
    secrets, and the recipe's ok/error. That key is set by
    GitExpertAgent._commit and attached via the `post_process: commit`
    recipe directive. A refactor that renames the key would silently
    break the MCP tool's extraction (it'd fall through to the
    recipe-level `ok`, which is True even on commit refusal).

    This test runs an actual commit_flow against a temp git repo with
    no LLM and asserts the report has the expected structure.
    """
    import subprocess as _sp

    from src.agents.git_expert import GitExpertAgent

    repo = tmp_path / "smoke-repo"
    repo.mkdir()
    # Configure git just enough to make a commit. --local keeps it
    # scoped to this repo so the test doesn't leak into the user's
    # global config.
    _sp.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    _sp.run(
        ["git", "config", "--local", "user.email", "smoke@foci.test"],
        cwd=repo, check=True,
    )
    _sp.run(
        ["git", "config", "--local", "user.name", "Smoke Test"],
        cwd=repo, check=True,
    )
    # Establish the main ref with an initial commit so classify_status
    # (one of the commit_flow recipe's steps) doesn't trip on a missing
    # branch reference. The MCP tool's real-world callers will be
    # operating on an existing repo, so this matches reality.
    (repo / ".gitkeep").write_text("")
    _sp.run(["git", "add", ".gitkeep"], cwd=repo, check=True)
    _sp.run(
        ["git", "commit", "-q", "-m", "initial: bootstrap"],
        cwd=repo, check=True,
    )
    (repo / "hello.txt").write_text("hello\n")

    agent = GitExpertAgent(llm=None, llm_provider=None)
    report = agent.process(
        task="make a commit: feat: smoke test",
        context={
            "message": "feat: smoke test",
            "paths": ["hello.txt"],
            "repo_path": str(repo),
        },
        execute=True,
    )

    # The contracts the MCP tool depends on:
    assert report["intent"] == "commit_flow"
    assert "commit_result" in report, (
        "GitExpertAgent must populate report['commit_result'] for the "
        "MCP git_commit tool to extract sha_short / secrets / error"
    )
    cr = report["commit_result"]
    assert cr.get("ok") is True
    assert cr.get("sha_short")  # non-empty short sha
    assert "secrets" in cr  # always present (empty list when none found)


# ── git_expert_process: generic dispatch ───────────────────────────────────


def test_git_expert_process_routes_through_agent(monkeypatch):
    """The tool is a thin pass-through to git_expert.process — same
    args land on the agent, the agent's report is returned verbatim."""
    fake_runtime = Mock()
    sentinel_report = {
        "ok": True,
        "intent": "merge_readiness",
        "blockers": [],
        "next_actions": ["no blockers — PR is ready to merge"],
    }
    fake_runtime.git_expert.process.return_value = sentinel_report
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    result = developer_mcp_server.git_expert_process(
        task="check merge readiness for PR 42",
        context={"pr_number": 42},
        execute=False,
    )
    assert result is sentinel_report

    call = fake_runtime.git_expert.process.call_args
    assert call.kwargs["task"] == "check merge readiness for PR 42"
    assert call.kwargs["context"] == {"pr_number": 42}
    assert call.kwargs["execute"] is False


def test_git_expert_process_defaults_execute_to_false(monkeypatch):
    """Destructive intents (pr_merge, commit_flow) only act when
    execute=True. The default must be safe — dry-run."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.return_value = {"ok": True, "dry_run": True}
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    developer_mcp_server.git_expert_process(task="anything")
    assert fake_runtime.git_expert.process.call_args.kwargs["execute"] is False


def test_git_expert_process_passes_empty_context_when_none(monkeypatch):
    """None context becomes {} so the agent's recipe-arg resolution
    sees a real dict."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.return_value = {"ok": True}
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    developer_mcp_server.git_expert_process(task="inspect")
    assert fake_runtime.git_expert.process.call_args.kwargs["context"] == {}


def test_git_expert_process_surfaces_runtime_init_failure(monkeypatch, capsys):
    def boom():
        raise RuntimeError("runtime broken")

    monkeypatch.setattr(developer_mcp_server, "_get_runtime", boom)
    result = developer_mcp_server.git_expert_process(task="inspect")
    assert result["ok"] is False
    assert "runtime broken" in result["error"]
    assert "[foci-mcp] git_expert_process" in capsys.readouterr().err


def test_git_expert_process_surfaces_dispatch_failure(monkeypatch, capsys):
    """Exception inside agent.process() must not crash the tool —
    return ok=False, log to stderr."""
    fake_runtime = Mock()
    fake_runtime.git_expert.process.side_effect = RuntimeError("yaml broken")
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_runtime,
    )

    result = developer_mcp_server.git_expert_process(task="inspect")
    assert result["ok"] is False
    assert "git_expert dispatch failed" in result["error"]
    assert "yaml broken" in result["error"]
    assert "[foci-mcp] git_expert_process" in capsys.readouterr().err


# ── Multi-backend orchestration (developer_spawn / send / list / close) ───


@pytest.fixture(autouse=False)
def reset_sub_developer(tmp_path):
    """Replace the module-level sub-Developer singleton with one
    pointing at an isolated tmp data_dir, so tests don't rehydrate
    sessions from prior runs OR pollute the real on-disk registry."""
    from src.agents.developer import DeveloperAgent
    developer_mcp_server._sub_developer = DeveloperAgent(
        data_dir=tmp_path / "developer-sub-test",
    )
    yield
    developer_mcp_server._sub_developer = None


def test_developer_tools_registered_in_server():
    tools_obj = developer_mcp_server.mcp._tool_manager.list_tools()
    if asyncio.iscoroutine(tools_obj):
        tools_obj = asyncio.get_event_loop().run_until_complete(tools_obj)
    names = {t.name for t in tools_obj}
    assert {
        "developer_spawn", "developer_send",
        "developer_list", "developer_close",
    } <= names


def test_developer_spawn_creates_session_with_unique_id(
    captured, reset_sub_developer,
):
    """Always-fresh semantics: two spawns with the same task_slug
    produce two distinct session_ids, NOT a single sticky session."""
    a = developer_mcp_server.developer_spawn(
        backend="claude", task_slug="alpha",
    )
    b = developer_mcp_server.developer_spawn(
        backend="claude", task_slug="alpha",
    )
    assert a["ok"] and b["ok"]
    assert a["session_id"] and b["session_id"]
    assert a["session_id"] != b["session_id"], (
        "spawn must always create a fresh session, never sticky-dedupe"
    )


def test_developer_spawn_routes_backend_kwarg(captured, reset_sub_developer):
    """The backend kwarg picks which CLI gets invoked. We don't actually
    spawn a CLI here — captured fixture intercepts subprocess.run — but
    we do verify the spawned session has the right backend recorded."""
    res = developer_mcp_server.developer_spawn(backend="openclaude")
    assert res["ok"]
    agent = developer_mcp_server._get_sub_developer()
    sess = agent.get_session(res["session_id"])
    assert sess.backend == "openclaude"


def test_developer_spawn_unknown_backend_returns_error(
    captured, reset_sub_developer, capsys,
):
    res = developer_mcp_server.developer_spawn(backend="nonexistent")
    assert res["ok"] is False
    assert res["session_id"] is None
    assert "unknown backend" in res["error"].lower()
    assert "[foci-mcp] developer_spawn" in capsys.readouterr().err


def test_developer_send_dispatches_to_session(captured, reset_sub_developer):
    """send returns the CLI's stdout. The captured fixture stubs
    subprocess.run to return reply#N, so send should produce that."""
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")
    res = developer_mcp_server.developer_send(
        session_id=spawn["session_id"], prompt="hello peer",
    )
    assert res["ok"]
    assert res["response"].startswith("reply#")
    assert res["error"] is None


def test_developer_send_unknown_session_returns_error(
    captured, reset_sub_developer, capsys,
):
    res = developer_mcp_server.developer_send(
        session_id="not-a-real-id", prompt="x",
    )
    assert res["ok"] is False
    assert res["response"] == ""
    assert "unknown session" in res["error"].lower()
    assert "[foci-mcp] developer_send" in capsys.readouterr().err


def test_developer_send_surfaces_backend_error_cleanly(
    captured, reset_sub_developer, monkeypatch, capsys,
):
    """When the CLI raises BackendCalledProcessError mid-conversation,
    the MCP tool surfaces it as ok=False without crashing the server."""
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")

    # Re-patch subprocess.Popen for THIS call only — the captured
    # fixture set a happy-path Popen earlier; we override to a Popen
    # whose communicate returns a non-zero exit (the post-refactor
    # equivalent of CalledProcessError).
    class _BoomPopen:
        returncode = 2

        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, input=None, timeout=None):
            return "", "bad turn"

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 2

    monkeypatch.setattr(subprocess, "Popen", _BoomPopen)
    res = developer_mcp_server.developer_send(
        session_id=spawn["session_id"], prompt="x",
    )
    assert res["ok"] is False
    assert "BackendCalledProcessError" in res["error"]
    assert "[foci-mcp] developer_send" in capsys.readouterr().err


def test_developer_send_surfaces_backend_timeout_cleanly(
    captured, reset_sub_developer, monkeypatch, capsys,
):
    """Timeout is the other DeveloperError subclass send() can raise.
    Symmetric coverage with the CalledProcessError path above — both
    must surface as ok=False without crashing the server."""
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")

    class _TimeoutPopen:
        returncode = None

        def __init__(self, cmd, *args, **kwargs):
            self._cmd = cmd

        def communicate(self, input=None, timeout=None):
            raise subprocess.TimeoutExpired(cmd=self._cmd, timeout=timeout)

        def kill(self):
            pass

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(subprocess, "Popen", _TimeoutPopen)
    res = developer_mcp_server.developer_send(
        session_id=spawn["session_id"], prompt="x",
    )
    assert res["ok"] is False
    assert "BackendTimeoutError" in res["error"]
    assert "[foci-mcp] developer_send" in capsys.readouterr().err


def test_developer_list_returns_active_sessions(captured, reset_sub_developer):
    a = developer_mcp_server.developer_spawn(
        backend="claude", task_slug="alpha",
    )
    b = developer_mcp_server.developer_spawn(
        backend="openclaude", task_slug="beta",
    )

    res = developer_mcp_server.developer_list()
    assert res["ok"]
    ids = {s["session_id"] for s in res["sessions"]}
    assert ids == {a["session_id"], b["session_id"]}
    by_id = {s["session_id"]: s for s in res["sessions"]}
    assert by_id[a["session_id"]]["backend"] == "claude"
    assert by_id[a["session_id"]]["task_slug"] == "alpha"
    assert by_id[b["session_id"]]["backend"] == "openclaude"


def test_developer_list_empty_when_nothing_spawned(
    captured, reset_sub_developer,
):
    res = developer_mcp_server.developer_list()
    assert res["ok"]
    assert res["sessions"] == []


def test_developer_close_archives_session(captured, reset_sub_developer):
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")
    sid = spawn["session_id"]

    close = developer_mcp_server.developer_close(session_id=sid)
    assert close["ok"]
    assert close["closed"] is True

    listing = developer_mcp_server.developer_list()
    assert sid not in {s["session_id"] for s in listing["sessions"]}


def test_developer_close_is_idempotent(captured, reset_sub_developer):
    """Closing an unknown id reports closed=False but ok=True — a
    polite no-op the model can call without checking first."""
    res = developer_mcp_server.developer_close(session_id="never-spawned")
    assert res["ok"]
    assert res["closed"] is False


def test_sub_developer_is_isolated_from_runtime_developer(
    captured, reset_sub_developer, tmp_path,
):
    """The MCP-level sub-Developer is a separate instance from
    `runtime.developer`. Sub-sessions never appear in PARuntime's
    session registry, and vice versa. Locks in the architectural
    separation — if a future refactor accidentally collapses the two
    data_dirs (e.g. drops the '-sub' suffix), this test fails."""
    from src.agents.developer import DeveloperAgent

    sub = developer_mcp_server._get_sub_developer()
    spawn = developer_mcp_server.developer_spawn(task_slug="alpha")
    sid = spawn["session_id"]
    # Sub-developer sees it.
    assert any(s.id == sid for s in sub.list_sessions())

    # And a separate runtime-style DeveloperAgent against a *different*
    # data_dir does NOT see the sub-session — proving the on-disk
    # separation is real and rehydration won't bleed across the boundary.
    runtime_style = DeveloperAgent(
        data_dir=tmp_path / "developer-runtime-mock",
    )
    assert all(s.id != sid for s in runtime_style.list_sessions()), (
        "sub-sessions must NOT appear in a runtime-style DeveloperAgent "
        "with a different data_dir"
    )


def test_sub_developer_uses_separate_data_dir(monkeypatch, tmp_path):
    """Sub-sessions persist under data/developer-sub/, not
    data/developer/. The path layout is part of the contract:
    operators distinguish parent-task sessions from peer sessions
    purely by directory.

    We don't use reset_sub_developer here because it overrides the
    data_dir for test isolation. Instead, we clear the singleton,
    chdir into a tmp path so the relative 'data/developer-sub' lands
    in tmp_path (not in the working tree), and let _get_sub_developer
    build the production-default agent.
    """
    import os
    from pathlib import Path

    monkeypatch.setattr(developer_mcp_server, "_sub_developer", None)
    monkeypatch.chdir(tmp_path)
    agent = developer_mcp_server._get_sub_developer()
    expected = Path("data") / "developer-sub"
    assert agent._data_dir == expected
    assert (tmp_path / "data" / "developer-sub").is_dir()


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
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {
            "coder_run",
            "git_status",
            "git_diff",
            "git_commit",
            "git_expert_process",
            "researcher_research",
            "architect_process",
            "tester_validate",
            "developer_spawn",
            "developer_send",
            "developer_list",
            "developer_close",
        } <= tool_names
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest.mark.timeout(30)
def test_mcp_server_subprocess_developer_lifecycle_round_trip(tmp_path):
    """Spawn the real MCP server as a subprocess and exercise the
    full multi-backend lifecycle over JSON-RPC: spawn → list → close.

    We can't actually `developer_send` against a real CLI in a
    hermetic test (would hit the network or require claude/openclaude
    on PATH), so we cover the lifecycle that doesn't require a CLI:
    create a session, see it in list, close it, see it gone.

    The real-binary test for `developer_send` is left to manual
    verification — the unit tests with mocked subprocess cover the
    Python-level wiring; this test catches regressions in the MCP
    surface itself (tool registration, JSON-RPC marshaling, return
    shape).

    Use a tmp data_dir so we don't pollute the real on-disk registry.
    """
    import os as _os

    # Run the subprocess from tmp_path so the agent's relative
    # `data/developer-sub` lands in tmp_path, not in the working tree.
    # But `python -m src.runtime.developer_mcp_server` needs to import
    # `src.*` — when cwd is tmp_path, Python's import machinery doesn't
    # find Foci's source. PYTHONPATH bridges that: point at the
    # repo root (cwd of pytest, which we capture before chdir'ing).
    repo_root = _os.getcwd()
    env = dict(_os.environ)
    env["PYTHONPATH"] = (
        repo_root + _os.pathsep + env.get("PYTHONPATH", "")
    )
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
        return recv()

    def parse_tool_result(resp):
        """tools/call wraps the tool's return value in a content array;
        unwrap to the actual dict the tool returned."""
        content = resp["result"]["content"]
        # Tool returns dicts; FastMCP serializes as text JSON.
        for item in content:
            if item.get("type") == "text":
                return json.loads(item["text"])
        return None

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
        assert recv().get("id") == 1
        send({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        })

        # Spawn a peer.
        spawn_resp = call_tool(
            "developer_spawn",
            {"backend": "claude", "task_slug": "round-trip"},
            request_id=2,
        )
        spawn = parse_tool_result(spawn_resp)
        assert spawn["ok"], f"spawn failed: {spawn}"
        sid = spawn["session_id"]
        assert sid

        # List — must contain the new session.
        list_resp = call_tool("developer_list", {}, request_id=3)
        listing = parse_tool_result(list_resp)
        assert listing["ok"]
        assert any(s["session_id"] == sid for s in listing["sessions"])

        # Close — closed=True since the session existed.
        close_resp = call_tool(
            "developer_close", {"session_id": sid}, request_id=4,
        )
        close = parse_tool_result(close_resp)
        assert close["ok"]
        assert close["closed"] is True

        # List again — session is gone.
        list2_resp = call_tool("developer_list", {}, request_id=5)
        listing2 = parse_tool_result(list2_resp)
        assert all(s["session_id"] != sid for s in listing2["sessions"])

        # Closing again is idempotent — closed=False, ok=True.
        close2_resp = call_tool(
            "developer_close", {"session_id": sid}, request_id=6,
        )
        close2 = parse_tool_result(close2_resp)
        assert close2["ok"]
        assert close2["closed"] is False
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# ── developer_spawn(backend="a2a"): SSRF guard ──────────────────────────────


def test_a2a_spawn_rejects_loopback_url(reset_sub_developer, capsys):
    """An attacker-steered prompt that drives the Developer to call
    developer_spawn(backend='a2a', a2a_url='http://127.0.0.1:9999/')
    must be refused. Without the SSRF guard, the A2A backend would
    happily fetch /.well-known/agent-card.json from whatever's listening
    on that port (internal services, dev tools, …) and feed the response
    back as agent text."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://127.0.0.1:9999/",
    )
    assert res["ok"] is False
    assert res["session_id"] is None
    assert "private/loopback/link-local" in res["error"]
    assert "[foci-mcp] developer_spawn" in capsys.readouterr().err


def test_a2a_spawn_rejects_aws_metadata_url(reset_sub_developer):
    """The classic SSRF target: AWS IMDS at 169.254.169.254 (link-local
    range, 169.254.0.0/16). Reaching it from an EC2-hosted Foci instance
    leaks IAM role credentials."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://169.254.169.254/latest/meta-data/",
    )
    assert res["ok"] is False
    assert "169.254.169.254" in res["error"]


def test_a2a_spawn_rejects_rfc1918_url(reset_sub_developer):
    """Rejects RFC1918 ranges — 10/8, 172.16/12, 192.168/16."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://10.0.0.1/",
    )
    assert res["ok"] is False
    assert "10.0.0.1" in res["error"]

    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://192.168.1.1/",
    )
    assert res["ok"] is False
    assert "192.168.1.1" in res["error"]

    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://172.16.0.1/",
    )
    assert res["ok"] is False
    assert "172.16.0.1" in res["error"]


def test_a2a_spawn_rejects_ipv6_loopback(reset_sub_developer):
    """IPv6 ::1 is the loopback equivalent and must be refused."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://[::1]:9999/",
    )
    assert res["ok"] is False
    assert "::1" in res["error"]


def test_a2a_spawn_rejects_non_http_scheme(reset_sub_developer):
    """`file://`, `gopher://`, `ftp://` etc. are SSRF-adjacent vectors
    even when the host looks public. Refuse on scheme alone."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="file:///etc/passwd",
    )
    assert res["ok"] is False
    assert "scheme" in res["error"].lower()


def test_a2a_spawn_rejects_localhost_hostname(reset_sub_developer):
    """`localhost` resolves to 127.0.0.1 / ::1 — must be refused even
    by name, not just by IP literal."""
    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://localhost:8080/",
    )
    assert res["ok"] is False
    assert "private/loopback/link-local" in res["error"]


def test_a2a_spawn_allow_local_permits_loopback(
    reset_sub_developer, monkeypatch,
):
    """`allow_local=True` is the explicit-intent escape hatch. Tests
    + local dev workflows can opt back into 127.0.0.1 without weakening
    the default policy."""
    # Stub A2ABackend so we don't actually hit the network — we just
    # want to verify the guard didn't refuse before construction.
    from src.agents import a2a_backend as a2a_module

    constructed = []

    class StubA2A:
        def __init__(self, name, base_url, auth_header=None, **_kwargs):
            self.name = name
            self.base_url = base_url
            self.auth_header = auth_header
            constructed.append(self)

        def send(self, session, prompt, run_argv):
            return "stub"

    monkeypatch.setattr(a2a_module, "A2ABackend", StubA2A)

    res = developer_mcp_server.developer_spawn(
        backend="a2a",
        a2a_url="http://127.0.0.1:9999/",
        allow_local=True,
    )
    assert res["ok"] is True
    assert res["session_id"] is not None
    assert len(constructed) == 1
    assert constructed[0].base_url == "http://127.0.0.1:9999/"


def test_a2a_spawn_public_hostname_passes_guard(
    reset_sub_developer, monkeypatch,
):
    """Public hostnames pass the guard. We patch socket.getaddrinfo to
    return a deterministic public IP so the test doesn't depend on
    actually resolving DNS at test time, and stub A2ABackend so we
    don't hit the network. The guard's job is to allow the construction
    to proceed; what happens after is the backend's concern."""
    import socket as _socket
    from src.agents import a2a_backend as a2a_module
    from src.runtime import developer_mcp_server as srv

    def fake_getaddrinfo(host, port, *args, **kwargs):
        # Pretend the host resolves to 93.184.216.34 (example.com's
        # canonical public IP, way out in non-private space).
        return [(
            _socket.AF_INET, _socket.SOCK_STREAM, 0, "",
            ("93.184.216.34", 0),
        )]

    # Patch in the *server* module's namespace, where `socket` was
    # imported.
    monkeypatch.setattr(srv.socket, "getaddrinfo", fake_getaddrinfo)

    constructed = []

    class StubA2A:
        def __init__(self, name, base_url, auth_header=None, **_kwargs):
            self.name = name
            self.base_url = base_url
            constructed.append(self)

        def send(self, session, prompt, run_argv):
            return "stub"

    monkeypatch.setattr(a2a_module, "A2ABackend", StubA2A)

    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="https://peer.example.com/",
    )
    assert res["ok"] is True
    assert res["session_id"] is not None
    assert len(constructed) == 1


def test_a2a_spawn_unresolvable_host_is_refused(reset_sub_developer):
    """If a hostname doesn't resolve at all, refuse it — an attacker
    might rely on resolution failing in our env but succeeding behind
    the firewall (DNS-rebinding / split-horizon attack surface).
    `allow_local=True` is the escape hatch for deliberate cases."""
    # Use a deliberately-bogus TLD that won't exist anywhere.
    res = developer_mcp_server.developer_spawn(
        backend="a2a",
        a2a_url="http://this-host-cannot-resolve.invalid/",
    )
    assert res["ok"] is False
    assert "did not resolve" in res["error"]


def test_ssrf_check_helper_categorizes_each_user_named_range():
    """Direct unit test against the helper for each of the user-stated
    ranges. Useful as a tight pin if anyone refactors the SSRF guard
    without touching the integration tests."""
    helper = developer_mcp_server._ssrf_check_a2a_url
    # All these should be refused with allow_local=False:
    refusal_cases = [
        "http://127.0.0.1/",         # loopback
        "http://10.5.5.5/",           # 10/8
        "http://172.16.0.5/",         # 172.16/12
        "http://192.168.10.10/",      # 192.168/16
        "http://169.254.169.254/",    # link-local
        "http://[::1]/",              # IPv6 loopback
        "http://[fe80::1]/",          # IPv6 link-local
        "http://[fc00::1]/",          # IPv6 ULA
    ]
    for url in refusal_cases:
        err = helper(url, allow_local=False)
        assert err is not None, f"{url} should be refused but wasn't"

    # And every one of them should pass when allow_local=True.
    for url in refusal_cases:
        assert helper(url, allow_local=True) is None, (
            f"{url} should be permitted under allow_local=True"
        )


def test_ssrf_check_allow_local_does_not_relax_scheme_check():
    """`allow_local=True` is documented as relaxing ONLY the IP-range
    gate, not the scheme gate. `file://`, `gopher://`, `ftp://` etc.
    must still be refused even with allow_local=True — those are SSRF-
    adjacent vectors regardless of network-locality intent.

    Pin this contract explicitly: regression on it would silently widen
    the attack surface for any caller that's enabled allow_local for
    legitimate localhost development.
    """
    helper = developer_mcp_server._ssrf_check_a2a_url
    non_http_cases = [
        "file:///etc/passwd",
        "gopher://example.com/",
        "ftp://example.com/",
        "javascript:alert(1)",
    ]
    for url in non_http_cases:
        err = helper(url, allow_local=True)
        assert err is not None, (
            f"{url} should be refused even under allow_local=True "
            f"(scheme check is unconditional)"
        )
        assert "scheme" in err.lower(), (
            f"refusal for {url} should cite scheme; got: {err!r}"
        )


def test_ssrf_check_allow_local_does_not_relax_host_required_check():
    """A URL with no host component (`http:///foo`) is malformed and
    must be refused regardless of allow_local — there's nothing to
    `allow` if the URL has no target."""
    helper = developer_mcp_server._ssrf_check_a2a_url
    err = helper("http:///foo", allow_local=True)
    assert err is not None
    assert "no host" in err.lower()


def test_ssrf_check_dns_rebind_mixed_records_refused(monkeypatch):
    """Hostname resolving to BOTH a public IP AND a private IP must be
    refused — that's the canonical DNS-rebind bypass vector.

    The helper's docstring claims defense against this ('we check every
    record returned and refuse if ANY is private'). Pin it with a test
    that monkeypatches `getaddrinfo` to return mixed records so the
    contract can't silently regress.
    """
    import socket as _socket
    from src.runtime import developer_mcp_server as srv

    def fake_getaddrinfo(host, port, *args, **kwargs):
        # Public IPv4 first, then RFC1918. Real attacker scenario: the
        # remote DNS returns both records and the connecting client
        # picks one — picking the private one is the bypass.
        return [
            (_socket.AF_INET, _socket.SOCK_STREAM, 0, "",
             ("93.184.216.34", 0)),
            (_socket.AF_INET, _socket.SOCK_STREAM, 0, "",
             ("10.0.0.1", 0)),
        ]

    monkeypatch.setattr(srv.socket, "getaddrinfo", fake_getaddrinfo)
    err = developer_mcp_server._ssrf_check_a2a_url(
        "http://attacker-rebind.example.com/", allow_local=False,
    )
    assert err is not None, "mixed public+private DNS records must refuse"
    assert "10.0.0.1" in err, (
        f"refusal must cite the private IP; got: {err!r}"
    )


def test_ssrf_check_alt_ip_encodings_to_loopback_refused():
    """Pin the helper's behavior on alternative IPv4 encodings that
    decode to loopback (127.0.0.0/8). The threat model: if any of
    these slip past the guard but `getaddrinfo` later decodes them
    to 127.0.0.1 inside httpx, that's an SSRF bypass.

    `ipaddress.ip_address()` rejects these (strict dotted-decimal).
    The helper then falls through to `socket.getaddrinfo`, which on
    most Unix platforms accepts and decodes them via `inet_aton`.
    Each of the forms below has been observed to decode to 127.0.0.1
    on this codebase's CI (Linux + macOS). The helper MUST refuse
    them all.

    Notable absence: `0177.0.0.1` (leading-zero "octal" form). On
    glibc `inet_aton` decodes leading-zero octets as octal, so
    0177→127. On macOS's `inet_aton`, leading zeros are silently
    treated as DECIMAL, so 0177→177 (a different public IP, not a
    bypass to loopback). That platform variance means the form isn't
    a reliable cross-platform attack and we don't pin it here. If
    the deployment platform changes, revisit.
    """
    helper = developer_mcp_server._ssrf_check_a2a_url
    encoded_loopback_urls = [
        "http://2130706433/",     # decimal-as-int → 127.0.0.1
        "http://0x7f.0.0.1/",      # hex first octet → 127.0.0.1
        "http://127.1/",           # short form → 127.0.0.1
    ]
    for url in encoded_loopback_urls:
        err = helper(url, allow_local=False)
        assert err is not None, (
            f"{url} bypassed the SSRF guard. getaddrinfo decoded it "
            f"to a private IP but the helper let it through, which "
            f"means a real SSRF can reach loopback through this URL "
            f"shape."
        )
        # Refusal must cite the loopback range so the message is
        # actionable and not just generic "did not resolve".
        assert (
            "127.0.0.1" in err
            or "private/loopback/link-local" in err
        ), (
            f"refusal for {url} should cite the resolved private IP; "
            f"got: {err!r}"
        )


def test_a2a_spawn_allow_local_permits_rfc1918_too(
    reset_sub_developer, monkeypatch,
):
    """`allow_local=True` should relax IP-range checks for RFC1918
    (e.g. 10.0.0.1, 192.168.x.x) and link-local (169.254.x.x), not
    just loopback. Common targets: dev VPNs, Tailscale-style overlays.
    """
    from src.agents import a2a_backend as a2a_module

    constructed = []

    class StubA2A:
        def __init__(self, name, base_url, auth_header=None, **_kwargs):
            self.name = name
            self.base_url = base_url
            constructed.append(self)

        def send(self, session, prompt, run_argv):
            return "stub"

    monkeypatch.setattr(a2a_module, "A2ABackend", StubA2A)

    for url in (
        "http://10.0.0.5/",
        "http://192.168.1.20/",
        "http://169.254.169.254/",
    ):
        res = developer_mcp_server.developer_spawn(
            backend="a2a", a2a_url=url, allow_local=True,
        )
        assert res["ok"] is True, (
            f"allow_local=True should permit {url}; got error: {res.get('error')}"
        )

    assert len(constructed) == 3


def test_a2a_spawn_allow_local_kwarg_propagated_to_helper(
    reset_sub_developer, monkeypatch,
):
    """`developer_spawn(allow_local=True)` must forward the kwarg to
    `_ssrf_check_a2a_url`. A future refactor that drops the forwarding
    (e.g. hardcodes `allow_local=False` at the call site) would break
    the contract silently — the integration test would still pass via
    the public-host code path. Spy on the helper to confirm propagation.
    """
    seen_kwargs = []

    real_helper = developer_mcp_server._ssrf_check_a2a_url

    def spy(url, allow_local):
        seen_kwargs.append({"url": url, "allow_local": allow_local})
        return real_helper(url, allow_local=allow_local)

    monkeypatch.setattr(
        developer_mcp_server, "_ssrf_check_a2a_url", spy,
    )

    # Stub backend so we don't touch the network.
    from src.agents import a2a_backend as a2a_module

    class StubA2A:
        def __init__(self, name, base_url, auth_header=None, **_kwargs):
            self.name, self.base_url = name, base_url

        def send(self, session, prompt, run_argv):
            return "stub"

    monkeypatch.setattr(a2a_module, "A2ABackend", StubA2A)

    developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http://127.0.0.1/", allow_local=True,
    )
    assert seen_kwargs == [
        {"url": "http://127.0.0.1/", "allow_local": True}
    ]


def test_a2a_spawn_unresolvable_host_is_refused_no_network(
    reset_sub_developer, monkeypatch,
):
    """Same intent as test_a2a_spawn_unresolvable_host_is_refused but
    with a monkeypatched resolver — removes the dependency on the
    test environment's DNS behavior (some corporate resolvers / captive
    portals NXDOMAIN-substitute the .invalid TLD)."""
    import socket as _socket
    from src.runtime import developer_mcp_server as srv

    def fake_getaddrinfo(host, port, *args, **kwargs):
        raise _socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr(srv.socket, "getaddrinfo", fake_getaddrinfo)

    res = developer_mcp_server.developer_spawn(
        backend="a2a",
        a2a_url="http://does-not-exist.example/",
    )
    assert res["ok"] is False
    assert "did not resolve" in res["error"]


def test_a2a_spawn_empty_url_string_refused(reset_sub_developer):
    """Empty-string a2a_url falls through the existing `if not a2a_url`
    short-circuit, but a malformed-but-non-empty URL like `http:///`
    (no host) reaches the SSRF helper. Pin both."""
    res = developer_mcp_server.developer_spawn(backend="a2a", a2a_url="")
    assert res["ok"] is False
    assert "requires a2a_url" in res["error"]

    res = developer_mcp_server.developer_spawn(
        backend="a2a", a2a_url="http:///foo",
    )
    assert res["ok"] is False
    assert "no host" in res["error"]
