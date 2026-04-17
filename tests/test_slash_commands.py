"""Tests for slash-command registry (focus_014 increment 1)."""
from unittest.mock import MagicMock

import pytest


# --- manifest + registration ---

def test_builtin_manifest_has_required_three():
    from src.api.commands import list_commands
    names = {m["name"] for m in list_commands()}
    assert {"research", "email", "arc-solve"}.issubset(names), (
        f"focus_014 inc.1 ship criterion requires research, email, "
        f"arc-solve; saw {names}"
    )


def test_manifest_exposes_args_schema():
    from src.api.commands import list_commands
    research = next(m for m in list_commands() if m["name"] == "research")
    assert "query" in research["args_schema"]
    assert research["args_schema"]["query"]["required"] is True
    assert research["description"]


def test_unknown_command_returns_404_help_shape():
    from src.api.commands import unknown_command_help
    help_ = unknown_command_help("bogus")
    assert help_["error"].startswith("Unknown command")
    assert isinstance(help_["available"], list)
    assert "research" in help_["available"]


# --- argument validation ---

def test_missing_required_arg_errors_cleanly(monkeypatch):
    from src.api import commands as cmds
    # Patch researcher so the call would not actually hit the network
    # even if validation accidentally let the handler run.
    monkeypatch.setattr(cmds, "_research", lambda args: {"ok": True})

    out = cmds.invoke("research", {})
    assert out["ok"] is False
    assert "query" in out["error"]


def test_unknown_command_invoke_raises_key_error():
    from src.api.commands import invoke
    with pytest.raises(KeyError):
        invoke("no-such-command", {})


# --- /research handler bypasses the LangGraph pipeline ---

def test_research_handler_invokes_researcher_directly(monkeypatch):
    from src.api import commands as cmds

    recorded = {}

    class FakeResearcher:
        def __init__(self, *args, **kwargs):
            recorded["ctor"] = args
        def research(self, query, task_id="", task_slug="", prior_research=None):
            recorded["query"] = query
            recorded["task_id"] = task_id
            return {
                "summary": "a long " * 300,  # should be truncated to 1200
                "key_findings": [f"finding {i}" * 50 for i in range(20)],
                "confidence": 72,
                "sources": ["big source"] * 100,
            }

    monkeypatch.setattr("src.agents.researcher.ResearcherAgent",
                        FakeResearcher)

    out = cmds.invoke("research", {"query": "langgraph internals"})
    assert out["ok"] is True
    assert recorded["query"] == "langgraph internals"
    # Bounded summary + top-N findings + no raw sources in the response.
    assert len(out["summary"]) <= 1200
    assert len(out["key_findings"]) == 10
    assert "sources" not in out
    assert out["confidence"] == 72


# --- /email handler wraps EmailSkill.send ---

def test_email_handler_validates_and_delegates(monkeypatch):
    from src.api import commands as cmds

    class FakeEmailSkill:
        def __init__(self):
            self.sent = []
        def send(self, to, subject, body, **kwargs):
            self.sent.append({"to": to, "subject": subject, "body": body})
            return {"ok": True, "message_id": "mid-1"}

    skill = FakeEmailSkill()
    monkeypatch.setattr("src.skills.email_skill.get_email_skill",
                        lambda: skill)

    # Missing required fields short-circuits without calling send().
    out = cmds.invoke("email", {"to": "a@b.co"})
    assert out["ok"] is False
    assert skill.sent == []

    # Complete call reaches EmailSkill exactly once.
    out = cmds.invoke("email", {
        "to": "a@b.co", "subject": "hi", "body": "test"
    })
    assert out["ok"] is True
    assert out.get("message_id") == "mid-1"
    assert len(skill.sent) == 1


# --- /arc-solve handler spawns + returns quickly ---

def test_arc_solve_handler_is_non_blocking(monkeypatch):
    from src.api import commands as cmds
    import types

    calls = []

    fake_arc = types.SimpleNamespace(
        _resolve_puzzle=lambda token: f"resolved-{token}",
        _run_solver=lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr("importlib.import_module",
                        lambda name: fake_arc if name == "arc" else __import__(name))

    out = cmds.invoke("arc-solve", {"id": "abc123", "attempts": 2, "tier": "llm"})
    assert out["ok"] is True
    assert out["puzzle_id"] == "resolved-abc123"
    assert out["attempts"] == 2
    assert out["tier"] == "llm"
    assert out["run_id"].startswith("arc-")

    # Give the daemon thread a moment to run.
    import time
    time.sleep(0.1)
    assert len(calls) == 1
    assert calls[0]["ids"] == ["resolved-abc123"]


def test_arc_solve_rejects_unresolvable_puzzle(monkeypatch):
    from src.api import commands as cmds
    import types
    fake_arc = types.SimpleNamespace(
        _resolve_puzzle=lambda _token: None,
        _run_solver=lambda **kwargs: None,
    )
    monkeypatch.setattr("importlib.import_module",
                        lambda name: fake_arc if name == "arc" else __import__(name))
    out = cmds.invoke("arc-solve", {"id": "nonsense"})
    assert out["ok"] is False
    assert "could not resolve" in out["error"]
