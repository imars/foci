"""Routing tests for the Developer agent's pipeline integration.

We bypass the heavy PARuntime.__init__ (LLM provider, vector store, etc.)
with PARuntime.__new__ and stub the bits the developer_node touches.
"""

import subprocess
from unittest.mock import MagicMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from src.agents.developer import BackendCalledProcessError, DeveloperAgent
from src.runtime import developer_policy
from src.runtime.pa_runtime import PARuntime


def _policy_kwargs(**overrides):
    """The policy kwargs developer_node forwards on every dispatch.

    Tests use this so they don't have to repeat the policy on every
    assertion AND so any policy change forces a single update here
    rather than fanning out across the file.
    """
    kw = {
        "permission_mode": developer_policy.PERMISSION_MODE,
        "tools": developer_policy.TOOLS,
        "disallowed_tools": developer_policy.DISALLOWED_TOOLS,
        "mcp_config": developer_policy.MCP_CONFIG,
    }
    kw.update(overrides)
    return kw


@pytest.fixture
def runtime():
    """Bare PARuntime with the minimum surface developer_node touches."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6
    return rt


# ── _route_next accepts "developer" ─────────────────────────────────────────


def test_route_next_accepts_developer(runtime):
    assert runtime._route_next({"next_role": "developer", "cycles": 0}) == "developer"


def test_route_next_case_insensitive_developer(runtime):
    assert runtime._route_next({"next_role": "DEVELOPER", "cycles": 0}) == "developer"


def test_route_next_unknown_role_falls_to_end(runtime):
    assert runtime._route_next({"next_role": "carpenter", "cycles": 0}) == END


def test_route_next_max_cycles_overrides_developer(runtime):
    assert runtime._route_next({"next_role": "developer", "cycles": 6}) == END


# ── developer_node: sticky path (task_slug present) ─────────────────────────


def test_developer_node_uses_sticky_session_when_task_slug_present(runtime):
    runtime.developer.find_or_new.return_value = "sid-123"
    runtime.developer.send.return_value = "developer reply"
    state = {
        "messages": [HumanMessage(content="please add a route")],
        "task_slug": "router-fix",
    }
    result = runtime.developer_node(state)

    runtime.developer.find_or_new.assert_called_once_with(
        task_slug="router-fix", cwd=None, **_policy_kwargs()
    )
    runtime.developer.send.assert_called_once_with("sid-123", "please add a route")
    runtime.developer.invoke.assert_not_called()

    assert result["next_role"] == "planner"
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].content == "developer reply"
    assert result["developer_runs"] == 1


def test_sticky_path_catches_developer_error(runtime):
    """A failed send() inside the sticky path is surfaced as a readable
    message and the node still routes cleanly to planner."""
    runtime.developer.find_or_new.return_value = "sid-1"
    runtime.developer.send.side_effect = BackendCalledProcessError(
        binary="claude", returncode=2, stderr="bad flag", stdout=""
    )
    state = {"messages": [HumanMessage(content="hi")], "task_slug": "alpha"}
    result = runtime.developer_node(state)

    assert result["next_role"] == "planner"
    assert "Developer agent failed" in result["messages"][0].content
    assert "bad flag" in result["messages"][0].content


def test_sticky_path_forwards_workspace_root_as_cwd(runtime):
    runtime.developer.find_or_new.return_value = "sid-1"
    runtime.developer.send.return_value = "ok"
    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "alpha",
        "workspace_root": "/repos/widget-co",
    }
    runtime.developer_node(state)
    runtime.developer.find_or_new.assert_called_once_with(
        task_slug="alpha", cwd="/repos/widget-co", **_policy_kwargs()
    )


def test_sticky_path_falls_back_to_self_modify_worktree(runtime):
    """When workspace_root is unset, self_modify_worktree is the next-best
    cwd hint (root-mode self-modify pipelines populate it)."""
    runtime.developer.find_or_new.return_value = "sid-1"
    runtime.developer.send.return_value = "ok"
    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "alpha",
        "self_modify_worktree": "/wt/abc123",
    }
    runtime.developer_node(state)
    runtime.developer.find_or_new.assert_called_once_with(
        task_slug="alpha", cwd="/wt/abc123", **_policy_kwargs()
    )


def test_sticky_path_workspace_root_wins_over_self_modify_worktree(runtime):
    runtime.developer.find_or_new.return_value = "sid-1"
    runtime.developer.send.return_value = "ok"
    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "alpha",
        "workspace_root": "/repos/primary",
        "self_modify_worktree": "/wt/abc123",
    }
    runtime.developer_node(state)
    runtime.developer.find_or_new.assert_called_once_with(
        task_slug="alpha", cwd="/repos/primary", **_policy_kwargs()
    )


# ── developer_node: ephemeral path (no task_slug) ───────────────────────────


def test_developer_node_falls_back_to_invoke_when_no_task_slug(runtime):
    runtime.developer.invoke.return_value = "one-shot reply"
    state = {"messages": [HumanMessage(content="quick check")]}
    result = runtime.developer_node(state)

    runtime.developer.invoke.assert_called_once_with(
        "quick check", cwd=None, **_policy_kwargs()
    )
    runtime.developer.find_or_new.assert_not_called()
    runtime.developer.send.assert_not_called()
    assert result["messages"][0].content == "one-shot reply"
    assert result["next_role"] == "planner"


def test_ephemeral_path_uses_focus_manifest_when_no_messages(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [], "focus_manifest": "build a thing"}
    runtime.developer_node(state)
    runtime.developer.invoke.assert_called_once_with(
        "build a thing", cwd=None, **_policy_kwargs()
    )


def test_ephemeral_path_forwards_workspace_root(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {
        "messages": [HumanMessage(content="hi")],
        "workspace_root": "/repos/x",
    }
    runtime.developer_node(state)
    runtime.developer.invoke.assert_called_once_with(
        "hi", cwd="/repos/x", **_policy_kwargs()
    )


# ── shared behavior ─────────────────────────────────────────────────────────


def test_developer_node_increments_run_counter(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [HumanMessage(content="hi")], "developer_runs": 4}
    result = runtime.developer_node(state)
    assert result["developer_runs"] == 5


# ── integration: sticky session accumulates across ticks ────────────────────


def test_two_ticks_for_same_task_share_one_sticky_session(monkeypatch):
    """The headline behavior of this PR: dispatching to developer_node
    twice with the same task_slug should reuse one underlying session
    (turn_count = 2), and the second CLI invocation must use --resume,
    not --session-id."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        result = Mock()
        result.stdout = f"reply#{len(calls)}"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()  # real agent, mocked subprocess
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    rt.developer_node({
        "messages": [HumanMessage(content="first instruction")],
        "task_slug": "shared-task",
    })
    rt.developer_node({
        "messages": [HumanMessage(content="second instruction")],
        "task_slug": "shared-task",
    })

    sessions = rt.developer.list_sessions()
    assert len(sessions) == 1, "two ticks should reuse one session"
    assert sessions[0].task_slug == "shared-task"
    assert sessions[0].turn_count == 2

    # First call opens the session; second resumes it.
    assert "--session-id" in calls[0] and "--resume" not in calls[0]
    assert "--resume" in calls[1] and "--session-id" not in calls[1]


def test_two_ticks_for_different_tasks_keep_separate_sessions(monkeypatch):
    """Sanity: different task_slugs must not collide on one session."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        result = Mock()
        result.stdout = f"reply#{len(calls)}"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    rt.developer_node({
        "messages": [HumanMessage(content="A")], "task_slug": "alpha",
    })
    rt.developer_node({
        "messages": [HumanMessage(content="B")], "task_slug": "beta",
    })

    sessions = {s.task_slug: s for s in rt.developer.list_sessions()}
    assert set(sessions) == {"alpha", "beta"}
    assert sessions["alpha"].turn_count == 1
    assert sessions["beta"].turn_count == 1


# ── default policy: actually reaches the CLI argv ───────────────────────────


def test_default_policy_lands_in_cli_argv(monkeypatch):
    """End-to-end: a real DeveloperAgent dispatched via developer_node
    must produce an argv that includes --permission-mode bypassPermissions,
    --tools, and --disallowedTools — proving the policy actually fires
    against the binary, not just at the Python boundary."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        result = Mock()
        result.stdout = "ok"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    rt.developer_node({
        "messages": [HumanMessage(content="hi")],
        "task_slug": "alpha",
    })
    argv = calls[0]

    # permission_mode
    assert "--permission-mode" in argv
    pm_idx = argv.index("--permission-mode")
    assert argv[pm_idx + 1] == developer_policy.PERMISSION_MODE

    # tools — variadic, contents match policy
    assert "--tools" in argv
    t_idx = argv.index("--tools")
    assert argv[t_idx + 1 : t_idx + 1 + len(developer_policy.TOOLS)] == \
        developer_policy.TOOLS

    # disallowed_tools — variadic, contents match policy
    assert "--disallowedTools" in argv
    d_idx = argv.index("--disallowedTools")
    assert argv[d_idx + 1 : d_idx + 1 + len(developer_policy.DISALLOWED_TOOLS)] == \
        developer_policy.DISALLOWED_TOOLS


def test_default_policy_applies_to_ephemeral_path_too(monkeypatch):
    """No task_slug → invoke() path → policy must still apply."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        result = Mock()
        result.stdout = "ok"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    rt.developer_node({"messages": [HumanMessage(content="hi")]})  # no task_slug
    argv = calls[0]
    assert "--permission-mode" in argv
    assert "--tools" in argv
    assert "--disallowedTools" in argv


# ── policy module sanity ────────────────────────────────────────────────────


def test_developer_policy_blocks_obvious_dangers():
    """The default deny list must cover the categories we explicitly
    chose to block. Adding/removing a category here forces a deliberate
    update of this test, which is the point."""
    deny = developer_policy.DISALLOWED_TOOLS
    # Network egress
    assert any(p.startswith("Bash(curl") for p in deny)
    assert any(p.startswith("Bash(ssh") for p in deny)
    # Privilege escalation
    assert "Bash(sudo:*)" in deny
    # Package install
    assert any("pip install" in p for p in deny)
    assert any("npm install" in p for p in deny)
    # Filesystem destruction
    assert any(p.startswith("Bash(rm") for p in deny)


def test_developer_policy_permission_mode_avoids_hang():
    """Whatever mode we choose, it must not be `default` — that prompts
    on every tool use and hangs in -p mode."""
    assert developer_policy.PERMISSION_MODE != "default"
    assert developer_policy.PERMISSION_MODE in {
        "bypassPermissions", "dontAsk", "acceptEdits", "auto", "plan",
    }


def test_developer_policy_tools_are_a_proper_subset_of_built_ins():
    """`--tools` accepts tool *names*, not patterns. Policy mistakes
    here would silently turn into runtime errors."""
    for tool in developer_policy.TOOLS:
        assert "(" not in tool, f"{tool!r} looks like a pattern, not a name"
        assert ":" not in tool, f"{tool!r} looks like a pattern, not a name"
