"""Tests for the three Foci-agent dispatchers exposed as MCP tools:
`researcher_research`, `architect_process`, `tester_validate`.

Each tool is the same shape as `git_expert_process`: lazy `_get_runtime`,
structured returns, stderr logging on failure. Tests cover:
- Tool registration on the FastMCP server.
- kwarg → agent-call propagation (the right values reach the agent).
- Init failure surfacing (runtime can't boot → ok=False, stderr log).
- Dispatch failure surfacing (agent raises mid-call → ok=False, stderr).
- Result shape (success path returns the right keys).

The agents themselves are mocked — these tests pin the *plumbing*, not
the agents' own logic (covered by their own unit tests).
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, Mock

import pytest

from src.runtime import developer_mcp_server


# ── Tool registration ─────────────────────────────────────────────────────


def test_server_registers_all_three_agent_tools():
    """The three new dispatchers must appear in FastMCP's tool list
    alongside the existing tools."""
    tools_obj = developer_mcp_server.mcp._tool_manager.list_tools()
    if asyncio.iscoroutine(tools_obj):
        tools_obj = asyncio.get_event_loop().run_until_complete(tools_obj)
    names = {t.name for t in tools_obj}
    assert {
        "researcher_research",
        "architect_process",
        "tester_validate",
    } <= names


# ── Researcher ────────────────────────────────────────────────────────────


def test_researcher_research_passes_kwargs(monkeypatch):
    """Verify query / task_slug / prior_research reach the agent
    intact — the model needs each to flow through unchanged."""
    fake_rt = Mock()
    fake_rt.researcher.research.return_value = {
        "summary": "ok",
        "key_findings": ["x"],
    }
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.researcher_research(
        query="what is X",
        task_slug="my-task",
        prior_research="earlier notes",
    )
    assert result["ok"] is True
    assert result["report"] == {"summary": "ok", "key_findings": ["x"]}
    assert result["error"] is None

    call = fake_rt.researcher.research.call_args
    assert call.kwargs["query"] == "what is X"
    assert call.kwargs["task_slug"] == "my-task"
    assert call.kwargs["prior_research"] == "earlier notes"


def test_researcher_research_normalizes_missing_task_slug(monkeypatch):
    """Without a task_slug, the agent receives an empty string (its
    documented default), not None — `if task_slug:` checks inside the
    agent rely on string truthiness."""
    fake_rt = Mock()
    fake_rt.researcher.research.return_value = {"summary": "x"}
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    developer_mcp_server.researcher_research(query="hi")
    call = fake_rt.researcher.research.call_args
    assert call.kwargs["task_slug"] == ""


def test_researcher_research_surfaces_init_failure(monkeypatch, capsys):
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        Mock(side_effect=RuntimeError("init exploded")),
    )

    result = developer_mcp_server.researcher_research(query="x")
    assert result["ok"] is False
    assert result["report"] is None
    assert "failed to initialize Foci runtime" in result["error"]
    assert "init exploded" in result["error"]

    err = capsys.readouterr().err
    assert "[foci-mcp] researcher_research" in err


def test_researcher_research_surfaces_dispatch_failure(monkeypatch, capsys):
    fake_rt = Mock()
    fake_rt.researcher.research.side_effect = RuntimeError("LLM down")
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.researcher_research(query="x")
    assert result["ok"] is False
    assert result["report"] is None
    assert "researcher dispatch failed" in result["error"]
    assert "LLM down" in result["error"]

    err = capsys.readouterr().err
    assert "[foci-mcp] researcher_research" in err


# ── Architect ─────────────────────────────────────────────────────────────


def test_architect_process_passes_kwargs(monkeypatch):
    """target_spec / command / context / research_report all flow
    through to ArchitectAgent.process() unchanged."""
    fake_rt = Mock()
    fake_rt.architect.process.return_value = {
        "generated_focuses": ["focus_x: ..."],
        "decomposition_tree": None,
        "validation_summary": {"total": 1, "valid": 1},
    }
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.architect_process(
        target_spec="build a thing",
        command="upscale",
        context={"existing": "manifest"},
        research_report={"summary": "ctx"},
    )
    assert result["ok"] is True
    assert "generated_focuses" in result["report"]
    assert result["error"] is None

    call = fake_rt.architect.process.call_args
    assert call.kwargs["target_spec"] == "build a thing"
    assert call.kwargs["command"] == "upscale"
    assert call.kwargs["context"] == {"existing": "manifest"}
    assert call.kwargs["research_report"] == {"summary": "ctx"}


def test_architect_process_default_command_is_upscale(monkeypatch):
    """The default command must be 'upscale' — the agent's most-used
    intent. Anyone refactoring this default should fail this test
    intentionally."""
    fake_rt = Mock()
    fake_rt.architect.process.return_value = {}
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    developer_mcp_server.architect_process(target_spec="x")
    call = fake_rt.architect.process.call_args
    assert call.kwargs["command"] == "upscale"


def test_architect_process_normalizes_missing_context(monkeypatch):
    """None context becomes {} — the agent's signature defaults to
    None but the recipe paths read keys off the dict; passing None
    risks a NoneType.get crash inside the agent."""
    fake_rt = Mock()
    fake_rt.architect.process.return_value = {}
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    developer_mcp_server.architect_process(target_spec="x")
    call = fake_rt.architect.process.call_args
    assert call.kwargs["context"] == {}


def test_architect_process_surfaces_init_failure(monkeypatch, capsys):
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        Mock(side_effect=RuntimeError("boom")),
    )

    result = developer_mcp_server.architect_process(target_spec="x")
    assert result["ok"] is False
    assert result["report"] is None
    assert "failed to initialize Foci runtime" in result["error"]
    err = capsys.readouterr().err
    assert "[foci-mcp] architect_process" in err


def test_architect_process_surfaces_dispatch_failure(monkeypatch, capsys):
    fake_rt = Mock()
    fake_rt.architect.process.side_effect = ValueError("bad spec")
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.architect_process(target_spec="x")
    assert result["ok"] is False
    assert "architect dispatch failed" in result["error"]
    assert "bad spec" in result["error"]
    err = capsys.readouterr().err
    assert "[foci-mcp] architect_process" in err


# ── Tester ────────────────────────────────────────────────────────────────


def test_tester_validate_passes_state_to_test(monkeypatch):
    """target_filename / user_query / task_slug land in the state
    dict the tester reads. Verify the tester sees what we promised."""
    fake_rt = Mock()
    fake_rt.tester.test.return_value = (
        "VALIDATION PASSED: foo.html (1234 bytes)\nASSIGNED_ROLE: END",
        "END",
    )
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.tester_validate(
        target_filename="foo.html",
        user_query="render a chart",
        task_slug="my-task",
    )
    assert result["ok"] is True
    assert result["passed"] is True
    assert result["next_role"] == "END"
    assert "VALIDATION PASSED" in result["response"]
    assert result["error"] is None

    call = fake_rt.tester.test.call_args
    state = call.args[0]
    assert state["target_filename"] == "foo.html"
    assert state["user_query"] == "render a chart"
    assert state["task_slug"] == "my-task"


def test_tester_validate_marks_failed_run(monkeypatch):
    """When the tester returns next_role=='coder' (more iteration
    needed), passed must be False so the model knows not to ship."""
    fake_rt = Mock()
    fake_rt.tester.test.return_value = (
        "TESTER FEEDBACK: missing closing </html>\nASSIGNED_ROLE: coder",
        "coder",
    )
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.tester_validate(target_filename="foo.html")
    assert result["ok"] is True
    assert result["passed"] is False
    assert result["next_role"] == "coder"
    assert "TESTER FEEDBACK" in result["response"]


def test_tester_validate_marks_max_iterations_failed(monkeypatch):
    """The tester also returns next_role=='END' for the
    'VALIDATION FAILED (max iterations)' path. That's NOT a pass —
    passed must check the response prefix, not just next_role."""
    fake_rt = Mock()
    fake_rt.tester.test.return_value = (
        "VALIDATION FAILED (max iterations): file missing\n"
        "ASSIGNED_ROLE: END",
        "END",
    )
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.tester_validate(target_filename="foo.html")
    assert result["ok"] is True
    assert result["passed"] is False, (
        "next_role=='END' alone must NOT be treated as a pass — "
        "the failure path also routes to END"
    )
    assert result["next_role"] == "END"


def test_tester_validate_normalizes_missing_task_slug(monkeypatch):
    """Empty string for task_slug, mirroring the researcher contract.
    The tester's path resolver treats empty string and missing the
    same; passing None would crash on `if task_slug:` upstream."""
    fake_rt = Mock()
    fake_rt.tester.test.return_value = ("VALIDATION PASSED: x", "END")
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    developer_mcp_server.tester_validate(target_filename="x.html")
    state = fake_rt.tester.test.call_args.args[0]
    assert state["task_slug"] == ""


def test_tester_validate_surfaces_init_failure(monkeypatch, capsys):
    monkeypatch.setattr(
        developer_mcp_server,
        "_get_runtime",
        Mock(side_effect=RuntimeError("kaboom")),
    )

    result = developer_mcp_server.tester_validate(target_filename="x")
    assert result["ok"] is False
    assert result["passed"] is False
    assert result["next_role"] == ""
    assert "failed to initialize Foci runtime" in result["error"]
    err = capsys.readouterr().err
    assert "[foci-mcp] tester_validate" in err


def test_tester_validate_surfaces_dispatch_failure(monkeypatch, capsys):
    fake_rt = Mock()
    fake_rt.tester.test.side_effect = OSError("disk gone")
    monkeypatch.setattr(
        developer_mcp_server, "_get_runtime", lambda: fake_rt,
    )

    result = developer_mcp_server.tester_validate(target_filename="x")
    assert result["ok"] is False
    assert result["passed"] is False
    assert "tester dispatch failed" in result["error"]
    assert "disk gone" in result["error"]
    err = capsys.readouterr().err
    assert "[foci-mcp] tester_validate" in err
