"""Tests for the DeveloperAgent multi-session harness.

We mock subprocess so these tests don't require the real openclaude/claude
binaries to be installed or networked. Each fake_run captures the argv the
agent built, which is what we actually want to assert on.
"""

import subprocess
import uuid
from unittest.mock import Mock

import pytest

from src.agents.developer import (
    DeveloperAgent,
    OpenClaudeBackend,
    OpenCodeBackend,
    Session,
)


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.run and record every invocation's argv + stdin."""
    calls = []

    def fake_run(cmd, input=None, text=None, capture_output=None,
                 check=None, cwd=None, timeout=None):
        calls.append({"argv": list(cmd), "stdin": input, "cwd": cwd})
        result = Mock()
        result.stdout = f"reply#{len(calls)}"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


# ── one-shot back-compat ────────────────────────────────────────────────────


def test_invoke_runs_one_shot_and_drops_session(captured):
    agent = DeveloperAgent()
    out = agent.invoke("hello")

    assert out == "reply#1"
    assert len(captured) == 1
    assert captured[0]["argv"][0] == "openclaude"
    assert "-p" in captured[0]["argv"]
    assert "--session-id" in captured[0]["argv"]
    # ephemeral: the session is gone afterwards
    assert agent.list_sessions() == []


# ── multi-session lifecycle ─────────────────────────────────────────────────


def test_new_session_returns_uuid_and_registers(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="be terse", cwd="/tmp")

    uuid.UUID(sid)  # raises if not a valid UUID
    sess = agent.get_session(sid)
    assert sess.cwd == "/tmp"
    assert sess.system_prompt == "be terse"
    assert sess.turn_count == 0
    assert sess.backend == "openclaude"


def test_send_first_turn_uses_session_id_and_system_prompt(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="be terse")
    agent.send(sid, "first")

    argv = captured[0]["argv"]
    assert "--session-id" in argv
    assert sid in argv
    assert "--system-prompt" in argv
    assert "be terse" in argv
    assert "--resume" not in argv
    assert captured[0]["stdin"] == "first"


def test_send_subsequent_turns_use_resume(captured):
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "first")
    agent.send(sid, "second")
    agent.send(sid, "third")

    # turn 1: --session-id
    assert "--session-id" in captured[0]["argv"]
    assert "--resume" not in captured[0]["argv"]
    # turns 2 & 3: --resume <sid>, no --session-id
    for call in captured[1:]:
        assert "--resume" in call["argv"]
        assert sid in call["argv"]
        assert "--session-id" not in call["argv"]

    sess = agent.get_session(sid)
    assert sess.turn_count == 3


def test_two_sessions_dont_cross_talk(captured):
    agent = DeveloperAgent()
    a = agent.new_session(metadata={"role": "frontend"})
    b = agent.new_session(metadata={"role": "backend"})
    agent.send(a, "a1")
    agent.send(b, "b1")
    agent.send(a, "a2")

    # session ids appear in their own calls only
    assert a in captured[0]["argv"] and b not in captured[0]["argv"]
    assert b in captured[1]["argv"] and a not in captured[1]["argv"]
    assert a in captured[2]["argv"] and b not in captured[2]["argv"]

    assert agent.get_session(a).turn_count == 2
    assert agent.get_session(b).turn_count == 1
    assert agent.get_session(a).metadata == {"role": "frontend"}


def test_list_sessions_orders_by_recent_use(captured):
    agent = DeveloperAgent()
    a = agent.new_session()
    b = agent.new_session()
    agent.send(a, "ping")  # bumps a's last_used_at after b's
    listed = [s.id for s in agent.list_sessions()]
    assert listed[0] == a


def test_close_session_drops_from_registry(captured):
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.close_session(sid)

    assert agent.list_sessions() == []
    with pytest.raises(KeyError):
        agent.get_session(sid)


# ── backend selection ───────────────────────────────────────────────────────


def test_unknown_backend_rejected(captured):
    agent = DeveloperAgent()
    with pytest.raises(ValueError):
        agent.new_session(backend="nope")


def test_default_backend_must_exist():
    with pytest.raises(ValueError):
        DeveloperAgent(default_backend="nope")


def test_per_session_backend_overrides_default(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(backend="claude")
    agent.send(sid, "hi")
    assert captured[0]["argv"][0] == "claude"


def test_opencode_backend_is_stubbed():
    backend = OpenCodeBackend()
    with pytest.raises(NotImplementedError):
        backend.build_argv("sid", True, None)


# ── error surfacing ─────────────────────────────────────────────────────────


def test_called_process_error_returned_as_string(monkeypatch):
    def boom(cmd, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2, cmd=cmd, output="", stderr="bad flag"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    agent = DeveloperAgent()
    out = agent.invoke("hi")
    assert "error" in out.lower()
    assert "bad flag" in out


def test_timeout_returned_as_string(monkeypatch):
    def slow(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(subprocess, "run", slow)
    agent = DeveloperAgent(timeout=1.0)
    out = agent.invoke("hi")
    assert "timeout" in out.lower()
