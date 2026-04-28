"""Tests for the DeveloperAgent multi-session harness.

We mock subprocess so these tests don't require the real claude/openclaude
binaries to be installed or networked. Each fake_run captures the argv the
agent built, which is what we actually want to assert on.
"""

import subprocess
import uuid
from unittest.mock import Mock

import pytest

from src.agents.developer import (
    BackendCalledProcessError,
    BackendTimeoutError,
    ClaudeFamilyBackend,
    DeveloperAgent,
    DeveloperError,
    OpenCodeBackend,
    UnknownSessionError,
)


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.run and record every invocation's argv + stdin."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({
            "argv": list(cmd),
            "stdin": kwargs.get("input"),
            "cwd": kwargs.get("cwd"),
        })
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
    assert captured[0]["argv"][0] == "claude"  # default is now Claude Code
    assert "-p" in captured[0]["argv"]
    assert "--session-id" in captured[0]["argv"]
    # ephemeral: the session is gone afterwards
    assert agent.list_sessions() == []


def test_invoke_stringifies_cli_failure(monkeypatch):
    """invoke() preserves its 'always returns a string' contract by
    catching DeveloperError internally."""

    def boom(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2, cmd=cmd, output="", stderr="bad flag"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    agent = DeveloperAgent()
    out = agent.invoke("hi")
    assert "BackendCalledProcessError" in out
    assert "bad flag" in out


# ── multi-session lifecycle ─────────────────────────────────────────────────


def test_new_session_returns_uuid_and_registers(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="be terse", cwd="/tmp")

    uuid.UUID(sid)
    sess = agent.get_session(sid)
    assert sess.cwd == "/tmp"
    assert sess.system_prompt == "be terse"
    assert sess.turn_count == 0
    assert sess.backend == "claude"


def test_send_first_turn_uses_session_id_and_system_prompt(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="be terse")
    agent.send(sid, "first")

    argv = captured[0]["argv"]
    assert argv[0] == "claude"
    assert "--session-id" in argv
    assert sid in argv
    assert "--system-prompt" in argv
    assert "be terse" in argv
    assert "--resume" not in argv
    assert captured[0]["stdin"] == "first"


def test_send_subsequent_turns_use_resume_without_system_prompt(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(system_prompt="be terse")
    agent.send(sid, "first")
    agent.send(sid, "second")
    agent.send(sid, "third")

    # turn 1: --session-id, plus --system-prompt
    assert "--session-id" in captured[0]["argv"]
    assert "--resume" not in captured[0]["argv"]
    assert "--system-prompt" in captured[0]["argv"]
    # turns 2 & 3: --resume <sid>, no --session-id, no --system-prompt
    for call in captured[1:]:
        assert "--resume" in call["argv"]
        assert sid in call["argv"]
        assert "--session-id" not in call["argv"]
        assert "--system-prompt" not in call["argv"]

    sess = agent.get_session(sid)
    assert sess.turn_count == 3


def test_two_sessions_dont_cross_talk(captured):
    agent = DeveloperAgent()
    a = agent.new_session(metadata={"role": "frontend"})
    b = agent.new_session(metadata={"role": "backend"})
    agent.send(a, "a1")
    agent.send(b, "b1")
    agent.send(a, "a2")

    assert a in captured[0]["argv"] and b not in captured[0]["argv"]
    assert b in captured[1]["argv"] and a not in captured[1]["argv"]
    assert a in captured[2]["argv"] and b not in captured[2]["argv"]

    assert agent.get_session(a).turn_count == 2
    assert agent.get_session(b).turn_count == 1
    assert agent.get_session(a).metadata == {"role": "frontend"}


def test_list_sessions_orders_by_recent_use(captured):
    """Recency ordering must flip when the older session is touched."""
    agent = DeveloperAgent()
    a = agent.new_session()
    b = agent.new_session()

    # No turns yet → fall back to creation order; b is newer.
    assert agent.list_sessions()[0].id == b

    agent.send(a, "ping")
    assert agent.list_sessions()[0].id == a

    agent.send(b, "ping")
    assert agent.list_sessions()[0].id == b


def test_close_session_drops_from_registry(captured):
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.close_session(sid)

    assert agent.list_sessions() == []
    with pytest.raises(UnknownSessionError):
        agent.get_session(sid)


def test_unknown_session_error_is_keyerror_subclass():
    """Callers who catch KeyError should still work."""
    agent = DeveloperAgent()
    with pytest.raises(KeyError):
        agent.get_session("does-not-exist")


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
    sid = agent.new_session(backend="openclaude")
    agent.send(sid, "hi")
    assert captured[0]["argv"][0] == "openclaude"


def test_claude_family_backend_is_configurable():
    """One configurable class instead of a subclass per binary."""
    custom = ClaudeFamilyBackend(name="my-fork", binary="my-fork-cli")
    argv = custom.build_argv("sid-1", is_first_turn=True, system_prompt=None)
    assert argv[0] == "my-fork-cli"
    assert "--session-id" in argv and "sid-1" in argv


def test_opencode_backend_is_stubbed():
    backend = OpenCodeBackend()
    with pytest.raises(NotImplementedError):
        backend.build_argv("sid", True, None)


# ── error propagation from send() ───────────────────────────────────────────


def test_send_raises_backend_called_process_error(monkeypatch):
    def boom(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2, cmd=cmd, output="partial", stderr="bad flag"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    agent = DeveloperAgent()
    sid = agent.new_session()

    with pytest.raises(BackendCalledProcessError) as exc_info:
        agent.send(sid, "hi")

    err = exc_info.value
    assert isinstance(err, DeveloperError)
    assert err.binary == "claude"
    assert err.returncode == 2
    assert err.stderr == "bad flag"
    assert err.session_id == sid


def test_send_raises_backend_timeout_error(monkeypatch):
    def slow(cmd, *args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(subprocess, "run", slow)
    agent = DeveloperAgent(timeout=1.0)
    sid = agent.new_session()

    with pytest.raises(BackendTimeoutError) as exc_info:
        agent.send(sid, "hi")

    err = exc_info.value
    assert isinstance(err, DeveloperError)
    assert err.binary == "claude"
    assert err.timeout == 1.0
    assert err.session_id == sid


def test_failed_send_does_not_advance_turn_count(monkeypatch):
    """A failed turn shouldn't be treated as 'first turn done' on retry —
    otherwise the next attempt would skip --session-id / --system-prompt."""

    def boom(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=cmd, output="", stderr="oops"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    agent = DeveloperAgent()
    sid = agent.new_session()
    with pytest.raises(BackendCalledProcessError):
        agent.send(sid, "hi")
    assert agent.get_session(sid).turn_count == 0
