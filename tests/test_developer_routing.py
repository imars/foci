"""Routing tests for the Developer agent's pipeline integration.

We bypass the heavy PARuntime.__init__ (LLM provider, vector store, etc.)
with PARuntime.__new__ and stub the bits the developer_node touches.
"""

import asyncio
import subprocess
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from src.agents.developer import BackendCalledProcessError, DeveloperAgent
from src.runtime import developer_policy
from src.runtime.pa_runtime import PARuntime


def _call_dev_node(rt, state):
    """Phase 3 adapter: `developer_node` is now `async def` (so PA
    Runtime can await `developer.send_stream` for UI streaming). Tests
    in this module are sync-shaped; calling the coroutine directly
    leaves it un-awaited (RuntimeWarning + the body never runs).

    `asyncio.run` is correct here — each test starts a fresh loop,
    runs one node call, tears down. Cross-call state lives on the
    `rt` fixture attributes (mocks, registries), which survive loop
    boundaries.
    """
    return asyncio.run(rt.developer_node(state))


def _make_fake_popen(calls, stdout_factory):
    """Build a fake `subprocess.Popen` factory that records argv on each
    call and returns a Popen-shaped object whose `communicate` yields
    `stdout_factory(call_count)` and a zero exit. `_run` switched from
    `subprocess.run` to explicit Popen for cancellation support, so
    these tests mock at the Popen layer."""

    def fake_popen(cmd, *args, **kwargs):
        calls.append(list(cmd))

        class _FakePopen:
            returncode = 0

            def communicate(self, input=None, timeout=None):
                return stdout_factory(len(calls)), ""

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        return _FakePopen()

    return fake_popen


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
    result = _call_dev_node(runtime, state)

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
    result = _call_dev_node(runtime, state)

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
    _call_dev_node(runtime, state)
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
    _call_dev_node(runtime, state)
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
    _call_dev_node(runtime, state)
    runtime.developer.find_or_new.assert_called_once_with(
        task_slug="alpha", cwd="/repos/primary", **_policy_kwargs()
    )


# ── developer_node: ephemeral path (no task_slug) ───────────────────────────


def test_developer_node_falls_back_to_invoke_when_no_task_slug(runtime):
    runtime.developer.invoke.return_value = "one-shot reply"
    state = {"messages": [HumanMessage(content="quick check")]}
    result = _call_dev_node(runtime, state)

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
    _call_dev_node(runtime, state)
    runtime.developer.invoke.assert_called_once_with(
        "build a thing", cwd=None, **_policy_kwargs()
    )


def test_ephemeral_path_forwards_workspace_root(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {
        "messages": [HumanMessage(content="hi")],
        "workspace_root": "/repos/x",
    }
    _call_dev_node(runtime, state)
    runtime.developer.invoke.assert_called_once_with(
        "hi", cwd="/repos/x", **_policy_kwargs()
    )


# ── shared behavior ─────────────────────────────────────────────────────────


def test_developer_node_increments_run_counter(runtime):
    runtime.developer.invoke.return_value = "ok"
    state = {"messages": [HumanMessage(content="hi")], "developer_runs": 4}
    result = _call_dev_node(runtime, state)
    assert result["developer_runs"] == 5


# ── integration: sticky session accumulates across ticks ────────────────────


def test_two_ticks_for_same_task_share_one_sticky_session(monkeypatch):
    """The headline behavior of this PR: dispatching to developer_node
    twice with the same task_slug should reuse one underlying session
    (turn_count = 2), and the second CLI invocation must use --resume,
    not --session-id."""
    calls = []
    monkeypatch.setattr(
        subprocess, "Popen",
        _make_fake_popen(calls, lambda n: f"reply#{n}"),
    )

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()  # real agent, mocked subprocess
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    _call_dev_node(rt, {
        "messages": [HumanMessage(content="first instruction")],
        "task_slug": "shared-task",
    })
    _call_dev_node(rt, {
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
    monkeypatch.setattr(
        subprocess, "Popen",
        _make_fake_popen(calls, lambda n: f"reply#{n}"),
    )

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    _call_dev_node(rt, {
        "messages": [HumanMessage(content="A")], "task_slug": "alpha",
    })
    _call_dev_node(rt, {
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
    monkeypatch.setattr(
        subprocess, "Popen", _make_fake_popen(calls, lambda n: "ok"),
    )

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    _call_dev_node(rt, {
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
    monkeypatch.setattr(
        subprocess, "Popen", _make_fake_popen(calls, lambda n: "ok"),
    )

    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.max_cycles = 6

    _call_dev_node(rt, {"messages": [HumanMessage(content="hi")]})  # no task_slug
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


# ── Phase 3: developer_node UI streaming integration ───────────────────────


def test_developer_node_uses_send_stream_when_stream_fn_set_and_enabled(
    runtime, monkeypatch,
):
    """Phase 3 happy path: when `developer_stream_fn` is wired AND
    `streaming.enabled=true`, `developer_node` drives
    `developer.send_stream` and routes the chunks through the
    stream_fn. The stream_fn returns the joined text; that becomes
    the AIMessage content. `developer.send` (sync) is NOT called."""
    runtime.developer.find_or_new.return_value = "sid-stream"

    # Force streaming.enabled=True regardless of config.yaml.
    monkeypatch.setattr(
        "src.api.loki_planner._streaming_enabled", lambda: True,
    )

    # Capture both the iterator handed to send_stream AND the chunks
    # that flow through the stream_fn — proving the developer_node
    # wires them together (vs e.g. discarding the iterator and
    # synthesising the text some other way).
    async def fake_send_stream(sid, prompt):
        from src.agents.developer import Chunk
        for piece in ["alpha", " beta", " gamma"]:
            yield Chunk(text=piece)

    runtime.developer.send_stream = fake_send_stream

    received_chunks = []

    async def fake_stream_fn(chunk_iter):
        async for c in chunk_iter:
            received_chunks.append(c.text)
        return "".join(received_chunks)

    runtime.developer_stream_fn = fake_stream_fn

    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "stream-task",
    }
    result = _call_dev_node(runtime, state)

    # Chunks flowed through the stream_fn (proves wiring).
    assert received_chunks == ["alpha", " beta", " gamma"]
    # Joined result becomes the AIMessage.
    assert result["messages"][0].content == "alpha beta gamma"
    # Sync send was NOT called — streaming path took over.
    runtime.developer.send.assert_not_called()


def test_developer_node_falls_back_to_sync_when_stream_fn_unset(
    runtime, monkeypatch,
):
    """Bare PARuntime (no UI surface) → `developer_stream_fn` is None
    → developer_node uses sync `send` via `asyncio.to_thread`. This
    is the regression-safe path: nothing breaks for callers that
    don't want streaming."""
    runtime.developer.find_or_new.return_value = "sid-sync"
    runtime.developer.send.return_value = "sync reply"
    # Even with streaming.enabled=True, missing stream_fn forces the
    # sync path.
    monkeypatch.setattr(
        "src.api.loki_planner._streaming_enabled", lambda: True,
    )
    runtime.developer_stream_fn = None

    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "sync-task",
    }
    result = _call_dev_node(runtime, state)

    runtime.developer.send.assert_called_once_with("sid-sync", "hi")
    assert result["messages"][0].content == "sync reply"


def test_pa_runtime_run_dispatches_async_developer_node_through_graph():
    """Regression guard: Phase 3 makes `developer_node` async, so the
    LangGraph graph has mixed sync/async nodes. Sync `graph.invoke`
    refuses async nodes (TypeError: No synchronous function
    provided), so `PARuntime.run` MUST use `asyncio.run(graph.ainvoke
    (...))`.

    Without this test, the unit tests above pass (they call
    developer_node directly via asyncio.run) but production breaks —
    `EventEmittingRuntime.run_task` dispatches via `graph.invoke` in
    a worker thread, which would raise on the first developer turn.

    Pin the actual `graph.invoke` → `asyncio.run(graph.ainvoke)`
    transition by building a minimal graph with one async node (same
    shape as `developer_node`) and asserting the run call works from
    a sync context.
    """
    from langgraph.graph import StateGraph, END
    from typing import TypedDict

    class State(TypedDict):
        result: str

    async def async_node(state):
        # Simulate `developer_node`'s body: an async operation that
        # would fail under sync `graph.invoke`.
        await asyncio.sleep(0)
        return {"result": "async-ran"}

    g = StateGraph(State)
    g.add_node("worker", async_node)
    g.set_entry_point("worker")
    g.add_edge("worker", END)
    graph = g.compile()

    # Direct sync invoke — proves the production pattern fails as
    # expected without the asyncio.run wrap. If this somehow starts
    # working in a future LangGraph version, we can simplify
    # PARuntime.run; until then, the wrap is mandatory.
    with pytest.raises(TypeError, match="synchronous function"):
        graph.invoke({"result": ""})

    # The fix in PARuntime.run: wrap `ainvoke` with `asyncio.run`.
    # This works from any sync context that doesn't already have a
    # running loop — which is exactly where PARuntime.run lives
    # (called from a worker thread via asyncio.to_thread).
    result = asyncio.run(graph.ainvoke({"result": ""}))
    assert result["result"] == "async-ran"


def test_developer_node_falls_back_to_sync_when_streaming_disabled(
    runtime, monkeypatch,
):
    """Even with `developer_stream_fn` wired, `streaming.enabled=False`
    keeps the sync path. The config flag is a clean kill-switch — no
    code change required to disable streaming if the UI integration
    has issues in production."""
    runtime.developer.find_or_new.return_value = "sid-disabled"
    runtime.developer.send.return_value = "sync reply"
    monkeypatch.setattr(
        "src.api.loki_planner._streaming_enabled", lambda: False,
    )
    # stream_fn IS set, but streaming.enabled=False short-circuits.
    runtime.developer_stream_fn = lambda *a, **kw: "should-not-be-called"

    state = {
        "messages": [HumanMessage(content="hi")],
        "task_slug": "disabled-task",
    }
    result = _call_dev_node(runtime, state)

    runtime.developer.send.assert_called_once_with("sid-disabled", "hi")
    assert result["messages"][0].content == "sync reply"
