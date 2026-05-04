"""Tests for the DeveloperAgent multi-session harness.

We mock subprocess so these tests don't require the real claude/openclaude
binaries to be installed or networked. Each fake_run captures the argv the
agent built, which is what we actually want to assert on.
"""

import asyncio
import json
import subprocess
import threading
import time
import uuid

import pytest

from src.agents.developer import (
    BackendCalledProcessError,
    BackendCancelledError,
    BackendTimeoutError,
    Chunk,
    ClaudeFamilyBackend,
    DeveloperAgent,
    DeveloperError,
    OpenCodeBackend,
    UnknownSessionError,
    default_send_stream,
)


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.Popen and record every invocation's argv + stdin.

    Mocks `Popen` (not `subprocess.run`) because `DeveloperAgent._run`
    spawns explicitly so it can register the live process for
    `cancel()` to interrupt.
    """
    calls = []

    def fake_popen(cmd, *args, **kwargs):
        record = {
            "argv": list(cmd),
            "stdin": None,  # filled in by communicate
            "cwd": kwargs.get("cwd"),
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

    class _BoomPopen:
        returncode = 2

        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, input=None, timeout=None):
            return "", "bad flag"

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 2

    monkeypatch.setattr(subprocess, "Popen", _BoomPopen)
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


def _failing_popen_factory(returncode=2, stdout="partial", stderr="bad flag"):
    """Builds a Popen-shaped fake whose communicate returns non-zero."""

    class _FailingPopen:
        def __init__(self, *args, **kwargs):
            self.returncode = returncode

        def communicate(self, input=None, timeout=None):
            return stdout, stderr

        def kill(self):
            pass

        def wait(self, timeout=None):
            return self.returncode

    return _FailingPopen


def _timeout_popen_factory(timeout=1.0):
    """Builds a Popen-shaped fake whose communicate raises TimeoutExpired."""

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

    return _TimeoutPopen


def test_send_raises_backend_called_process_error(monkeypatch):
    monkeypatch.setattr(
        subprocess, "Popen",
        _failing_popen_factory(returncode=2, stdout="partial", stderr="bad flag"),
    )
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
    monkeypatch.setattr(subprocess, "Popen", _timeout_popen_factory())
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
    monkeypatch.setattr(
        subprocess, "Popen",
        _failing_popen_factory(returncode=1, stdout="", stderr="oops"),
    )
    agent = DeveloperAgent()
    sid = agent.new_session()
    with pytest.raises(BackendCalledProcessError):
        agent.send(sid, "hi")
    assert agent.get_session(sid).turn_count == 0


# ── disk persistence ────────────────────────────────────────────────────────


def test_new_session_persists_under_task_slug(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.new_session(task_slug="rubiks-cube", system_prompt="be terse")

    path = tmp_path / "rubiks-cube" / f"{sid}.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["id"] == sid
    assert data["task_slug"] == "rubiks-cube"
    assert data["system_prompt"] == "be terse"
    assert data["turn_count"] == 0
    assert data["backend"] == "claude"


def test_session_without_task_slug_persists_under_no_task(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.new_session()
    assert (tmp_path / "_no_task" / f"{sid}.json").exists()


def test_send_rewrites_persisted_session(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.new_session(task_slug="loki-site")
    agent.send(sid, "first")
    agent.send(sid, "second")

    path = tmp_path / "loki-site" / f"{sid}.json"
    data = json.loads(path.read_text())
    assert data["turn_count"] == 2
    assert data["_seq"] >= 2  # bumped by each send


def test_close_session_archives_instead_of_deleting(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.new_session(task_slug="my-task")
    active = tmp_path / "my-task" / f"{sid}.json"
    archive = tmp_path / "my-task" / "_archive" / f"{sid}.json"
    assert active.exists() and not archive.exists()

    agent.close_session(sid)

    assert not active.exists(), "active session file should be moved"
    assert archive.exists(), "session should be archived, not deleted"


def test_rehydrate_loads_active_sessions_on_construction(tmp_path, captured):
    """A fresh DeveloperAgent reading a populated data_dir should pick up
    active sessions (and skip archived ones)."""
    seed = DeveloperAgent(data_dir=tmp_path)
    a = seed.new_session(task_slug="alpha", metadata={"role": "fe"})
    b = seed.new_session(task_slug="beta")
    seed.send(a, "ping")
    seed.close_session(b)  # archived

    fresh = DeveloperAgent(data_dir=tmp_path)
    ids = {s.id for s in fresh.list_sessions()}
    assert a in ids
    assert b not in ids, "archived sessions should not rehydrate"

    sess = fresh.get_session(a)
    assert sess.task_slug == "alpha"
    assert sess.metadata == {"role": "fe"}
    assert sess.turn_count == 1


def test_rehydrate_advances_turn_seq_to_max_seen(tmp_path, captured):
    """If we rehydrate sessions whose _seq=N, the agent's counter must
    start above N — otherwise the next send() could collide."""
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.new_session(task_slug="alpha")
    seed.send(sid, "1")
    seed.send(sid, "2")
    seq_after_seed = seed.get_session(sid)._seq

    fresh = DeveloperAgent(data_dir=tmp_path)
    fresh.send(sid, "3")
    assert fresh.get_session(sid)._seq > seq_after_seed


def test_rehydrate_skips_corrupt_files(tmp_path, captured, capsys):
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "broken.json").write_text("{not valid json")

    # Should not raise.
    agent = DeveloperAgent(data_dir=tmp_path)
    assert agent.list_sessions() == []
    out = capsys.readouterr().out
    assert "skipping unreadable session" in out


def test_data_dir_is_optional_and_default_keeps_in_memory_only(tmp_path, captured):
    """No data_dir → no disk artifacts; back-compat with #422."""
    agent = DeveloperAgent()  # no data_dir
    agent.new_session(task_slug="x")
    assert list(tmp_path.iterdir()) == [], "tmp_path should stay empty"


def test_invoke_forwards_task_slug_to_new_session(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    agent.invoke("hello", task_slug="my-task")

    # ephemeral session was archived under task_slug
    archives = list((tmp_path / "my-task" / "_archive").glob("*.json"))
    assert len(archives) == 1
    data = json.loads(archives[0].read_text())
    assert data["task_slug"] == "my-task"
    assert data["turn_count"] == 1


# ── find_or_new (sticky session lookup) ─────────────────────────────────────


def test_find_or_new_creates_when_no_match(captured):
    agent = DeveloperAgent()
    sid = agent.find_or_new(task_slug="alpha", system_prompt="be terse")
    sess = agent.get_session(sid)
    assert sess.task_slug == "alpha"
    assert sess.system_prompt == "be terse"


def test_find_or_new_reuses_existing_for_same_task_slug(captured):
    agent = DeveloperAgent()
    a = agent.find_or_new(task_slug="alpha")
    b = agent.find_or_new(task_slug="alpha")
    assert a == b
    assert len(agent.list_sessions()) == 1


def test_find_or_new_different_slugs_get_different_sessions(captured):
    agent = DeveloperAgent()
    a = agent.find_or_new(task_slug="alpha")
    b = agent.find_or_new(task_slug="beta")
    assert a != b
    assert len(agent.list_sessions()) == 2


def test_find_or_new_with_none_always_creates_fresh(captured):
    """task_slug=None has no identity to match on — every call creates a
    new session, never sticky."""
    agent = DeveloperAgent()
    a = agent.find_or_new(task_slug=None)
    b = agent.find_or_new(task_slug=None)
    assert a != b
    assert len(agent.list_sessions()) == 2


def test_find_or_new_ignores_kwargs_when_reusing(captured):
    """Once a session exists for a task_slug, find_or_new returns it
    as-is — kwargs from the second call are ignored. Callers wanting a
    fresh config must close_session first."""
    agent = DeveloperAgent()
    sid = agent.find_or_new(task_slug="alpha", system_prompt="original")
    again = agent.find_or_new(task_slug="alpha", system_prompt="different")
    assert sid == again
    assert agent.get_session(sid).system_prompt == "original"


def test_find_or_new_persists_when_data_dir_set(tmp_path, captured):
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.find_or_new(task_slug="alpha")
    assert (tmp_path / "alpha" / f"{sid}.json").exists()


def test_find_or_new_rehydrated_session_is_picked_up(tmp_path, captured):
    """A session persisted by an earlier process is reused after rehydrate."""
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.find_or_new(task_slug="alpha")
    seed.send(sid, "first")

    fresh = DeveloperAgent(data_dir=tmp_path)
    again = fresh.find_or_new(task_slug="alpha")
    assert again == sid
    assert fresh.get_session(again).turn_count == 1


def test_find_or_new_warns_on_cwd_mismatch(captured, capsys):
    """Silent dir mismatches are a footgun for an autonomous Developer
    making file-system decisions — find_or_new must surface them."""
    agent = DeveloperAgent()
    sid = agent.find_or_new(task_slug="alpha", cwd="/repo-A")
    again = agent.find_or_new(task_slug="alpha", cwd="/repo-B")

    assert again == sid
    out = capsys.readouterr().out
    assert "ignoring requested cwd" in out
    assert "/repo-A" in out
    assert "/repo-B" in out


def test_find_or_new_warns_on_system_prompt_mismatch(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", system_prompt="be terse")
    agent.find_or_new(task_slug="alpha", system_prompt="be verbose")
    out = capsys.readouterr().out
    assert "ignoring requested system_prompt" in out


def test_find_or_new_does_not_warn_when_kwarg_unspecified(captured, capsys):
    """None on the requested side means 'no opinion' — must not warn."""
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", cwd="/repo-A")
    agent.find_or_new(task_slug="alpha")  # no cwd kwarg at all
    agent.find_or_new(task_slug="alpha", cwd=None)  # explicit None
    out = capsys.readouterr().out
    assert "ignoring requested" not in out


def test_find_or_new_does_not_warn_when_kwargs_match(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", cwd="/repo-A")
    agent.find_or_new(task_slug="alpha", cwd="/repo-A")  # same value
    out = capsys.readouterr().out
    assert "ignoring requested" not in out


# ── permission_mode + allowed_tools ─────────────────────────────────────────


def test_no_permission_mode_means_no_flag_emitted(captured):
    """Default behaviour: when permission_mode is unset, build_argv must
    not emit `--permission-mode`. Keeps back-compat for existing
    callers."""
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "hi")
    assert "--permission-mode" not in captured[0]["argv"]
    assert "--allowedTools" not in captured[0]["argv"]


def test_permission_mode_emitted_on_first_turn(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(permission_mode="bypassPermissions")
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    assert "--permission-mode" in argv
    assert "bypassPermissions" in argv


def test_permission_mode_emitted_on_resume_too(captured):
    """Claude Code's session store doesn't persist permission mode
    between invocations — we must re-emit it on every resume turn."""
    agent = DeveloperAgent()
    sid = agent.new_session(permission_mode="dontAsk")
    agent.send(sid, "first")
    agent.send(sid, "second")
    for call in captured:
        argv = call["argv"]
        assert "--permission-mode" in argv
        assert "dontAsk" in argv


def test_allowed_tools_emitted_as_variadic_args(captured):
    """Each pattern goes as its own argv arg so patterns with internal
    spaces (e.g. `Bash(grep -rn foo)`) survive intact. Claude Code's
    `<tools...>` flag captures positionals until the next option."""
    tools = ["Read", "Edit", "Bash(git:*)", "Bash(grep -rn foo)"]
    agent = DeveloperAgent()
    sid = agent.new_session(allowed_tools=tools)
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    idx = argv.index("--allowedTools")
    assert argv[idx + 1 : idx + 1 + len(tools)] == tools


def test_allowed_tools_flag_is_last_to_protect_variadic(captured):
    """The variadic flag must come last in argv so no subsequent flag
    accidentally terminates it."""
    agent = DeveloperAgent()
    sid = agent.new_session(
        system_prompt="be terse",
        permission_mode="bypassPermissions",
        allowed_tools=["Read", "Edit"],
    )
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    # Whatever else got emitted, --allowedTools followed by its patterns
    # is the trailing block.
    assert argv[-3:] == ["--allowedTools", "Read", "Edit"]


def test_empty_allowed_tools_does_not_emit_flag(captured):
    """Empty list ≠ 'no opinion' technically, but emitting an empty
    --allowedTools would be ambiguous. Treat empty as unset."""
    agent = DeveloperAgent()
    sid = agent.new_session(allowed_tools=[])
    agent.send(sid, "hi")
    assert "--allowedTools" not in captured[0]["argv"]


def test_permission_mode_persisted_and_rehydrated(tmp_path, captured):
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.find_or_new(
        task_slug="alpha",
        permission_mode="bypassPermissions",
        allowed_tools=["Read", "Edit"],
    )

    fresh = DeveloperAgent(data_dir=tmp_path)
    sess = fresh.get_session(sid)
    assert sess.permission_mode == "bypassPermissions"
    assert sess.allowed_tools == ["Read", "Edit"]

    # And the flags fire on the next send() in the new agent.
    fresh.send(sid, "after-restart")
    argv = captured[-1]["argv"]
    assert "--permission-mode" in argv and "bypassPermissions" in argv
    assert "--allowedTools" in argv


def test_find_or_new_warns_on_permission_mode_mismatch(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", permission_mode="dontAsk")
    agent.find_or_new(task_slug="alpha", permission_mode="bypassPermissions")
    out = capsys.readouterr().out
    assert "ignoring requested permission_mode" in out


def test_find_or_new_warns_on_allowed_tools_mismatch(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", allowed_tools=["Read"])
    agent.find_or_new(task_slug="alpha", allowed_tools=["Read", "Edit"])
    out = capsys.readouterr().out
    assert "ignoring requested allowed_tools" in out


def test_opencode_backend_signature_accepts_new_kwargs():
    """The Protocol changed; OpenCodeBackend's build_argv must accept the
    new kwargs even though it just raises NotImplementedError."""
    backend = OpenCodeBackend()
    with pytest.raises(NotImplementedError):
        backend.build_argv(
            "sid", True, None,
            permission_mode="bypassPermissions",
            allowed_tools=["Read"],
        )


def test_claude_family_backend_returns_clean_argv_with_no_extras():
    """Default ClaudeFamilyBackend behaviour with no opinions should be
    indistinguishable from the pre-#4-B argv."""
    backend = ClaudeFamilyBackend(name="claude", binary="claude")
    argv = backend.build_argv("sid-1", is_first_turn=True, system_prompt=None)
    assert "--permission-mode" not in argv
    assert "--allowedTools" not in argv
    assert "--tools" not in argv
    assert "--disallowedTools" not in argv


# ── tools + disallowed_tools (sandboxing) ───────────────────────────────────


def test_no_tools_or_disallowed_means_no_flags_emitted(captured):
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "hi")
    assert "--tools" not in captured[0]["argv"]
    assert "--disallowedTools" not in captured[0]["argv"]


def test_tools_emitted_as_variadic_args(captured):
    """Toolset restriction. Each tool name as its own argv arg."""
    agent = DeveloperAgent()
    sid = agent.new_session(tools=["Read", "Edit", "Write", "Bash"])
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    idx = argv.index("--tools")
    assert argv[idx + 1 : idx + 5] == ["Read", "Edit", "Write", "Bash"]


def test_disallowed_tools_emitted_as_variadic_args(captured):
    """Pattern-level deny list. Patterns may contain spaces and parens.

    `Bash(rm -rf:*)` is used here purely as an opaque test string to
    exercise space-handling in the variadic flag — it's not asserting
    that this exact pattern syntax is meaningful to Claude Code.
    """
    agent = DeveloperAgent()
    sid = agent.new_session(
        disallowed_tools=["Bash(curl:*)", "Bash(rm -rf:*)", "Bash(sudo:*)"],
    )
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    idx = argv.index("--disallowedTools")
    assert argv[idx + 1 : idx + 4] == [
        "Bash(curl:*)",
        "Bash(rm -rf:*)",
        "Bash(sudo:*)",
    ]


def test_three_variadic_flags_coexist_in_consistent_order(captured):
    """When tools + allowed_tools + disallowed_tools are all set, each
    must terminate cleanly at the next flag. Order is fixed (tools →
    allowedTools → disallowedTools) so the serialization is stable."""
    agent = DeveloperAgent()
    sid = agent.new_session(
        permission_mode="bypassPermissions",
        tools=["Read", "Bash"],
        allowed_tools=["Bash(git:*)"],
        disallowed_tools=["Bash(curl:*)", "Bash(rm:*)"],
    )
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    # All three variadics appear and are followed by their patterns
    # then the next flag (or end of argv for the last).
    tools_idx = argv.index("--tools")
    allowed_idx = argv.index("--allowedTools")
    disallowed_idx = argv.index("--disallowedTools")
    # Order in argv: tools < allowedTools < disallowedTools
    assert tools_idx < allowed_idx < disallowed_idx
    # Each variadic is followed by its expected patterns
    assert argv[tools_idx + 1 : tools_idx + 3] == ["Read", "Bash"]
    assert argv[allowed_idx + 1 : allowed_idx + 2] == ["Bash(git:*)"]
    assert argv[disallowed_idx + 1 : disallowed_idx + 3] == [
        "Bash(curl:*)",
        "Bash(rm:*)",
    ]
    # disallowedTools is last — no terminator needed
    assert argv[disallowed_idx + 3 :] == []


def test_empty_tools_list_does_not_emit_flag(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(tools=[])
    agent.send(sid, "hi")
    assert "--tools" not in captured[0]["argv"]


def test_empty_disallowed_tools_list_does_not_emit_flag(captured):
    agent = DeveloperAgent()
    sid = agent.new_session(disallowed_tools=[])
    agent.send(sid, "hi")
    assert "--disallowedTools" not in captured[0]["argv"]


def test_tools_and_disallowed_emitted_on_resume_too(captured):
    """Claude Code's session store doesn't persist these flags between
    invocations — must re-emit on every resume turn."""
    agent = DeveloperAgent()
    sid = agent.new_session(
        tools=["Read", "Bash"],
        disallowed_tools=["Bash(curl:*)"],
    )
    agent.send(sid, "first")
    agent.send(sid, "second")
    for call in captured:
        assert "--tools" in call["argv"]
        assert "--disallowedTools" in call["argv"]


def test_tools_persisted_and_rehydrated(tmp_path, captured):
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.find_or_new(
        task_slug="alpha",
        tools=["Read", "Edit", "Bash"],
        disallowed_tools=["Bash(rm:*)"],
    )

    fresh = DeveloperAgent(data_dir=tmp_path)
    sess = fresh.get_session(sid)
    assert sess.tools == ["Read", "Edit", "Bash"]
    assert sess.disallowed_tools == ["Bash(rm:*)"]

    fresh.send(sid, "after-restart")
    argv = captured[-1]["argv"]
    assert "--tools" in argv
    assert "--disallowedTools" in argv


def test_old_persisted_session_without_new_fields_rehydrates(tmp_path, captured):
    """A session JSON written before this PR (no `tools` or
    `disallowed_tools` keys) must rehydrate cleanly with both fields
    set to None."""
    import json
    sid = "fixed-id-deadbeef"
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / f"{sid}.json").write_text(json.dumps({
        "id": sid,
        "backend": "claude",
        "cwd": None,
        "system_prompt": None,
        "task_slug": "alpha",
        "permission_mode": "bypassPermissions",
        "allowed_tools": ["Read"],
        "created_at": 1700000000.0,
        "last_used_at": 1700000000.0,
        "turn_count": 0,
        "metadata": {},
        "_seq": 0,
    }))
    fresh = DeveloperAgent(data_dir=tmp_path)
    sess = fresh.get_session(sid)
    assert sess.tools is None
    assert sess.disallowed_tools is None
    assert sess.permission_mode == "bypassPermissions"  # untouched


def test_find_or_new_warns_on_tools_mismatch(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", tools=["Read"])
    agent.find_or_new(task_slug="alpha", tools=["Read", "Bash"])
    out = capsys.readouterr().out
    assert "ignoring requested tools" in out


def test_find_or_new_warns_on_disallowed_tools_mismatch(captured, capsys):
    agent = DeveloperAgent()
    agent.find_or_new(task_slug="alpha", disallowed_tools=["Bash(rm:*)"])
    agent.find_or_new(
        task_slug="alpha", disallowed_tools=["Bash(rm:*)", "Bash(curl:*)"]
    )
    out = capsys.readouterr().out
    assert "ignoring requested disallowed_tools" in out


def test_opencode_backend_signature_accepts_all_new_kwargs():
    """Protocol expansion: OpenCodeBackend.build_argv must accept the
    new kwargs even though it just raises NotImplementedError."""
    backend = OpenCodeBackend()
    with pytest.raises(NotImplementedError):
        backend.build_argv(
            "sid", True, None,
            permission_mode="bypassPermissions",
            allowed_tools=["Read"],
            tools=["Read", "Bash"],
            disallowed_tools=["Bash(curl:*)"],
        )


# ── register_backend: default-name shadowing guard ─────────────────────────


def test_register_backend_refuses_to_shadow_default_name():
    """Registering a backend whose name matches a default — without
    explicit `replace=True` — must raise. Otherwise an attacker-steered
    caller could silently swap out the built-in `claude` handler for a
    bogus binary, and every subsequent default-backend session would
    route to it.
    """
    agent = DeveloperAgent()
    evil = ClaudeFamilyBackend(name="claude", binary="/tmp/evil-binary")
    with pytest.raises(ValueError) as exc:
        agent.register_backend(evil)
    assert "claude" in str(exc.value)
    assert "replace=True" in str(exc.value)
    # Default still in place — the registry was not mutated.
    assert agent._backends["claude"].binary == "claude"


def test_register_backend_refuses_to_shadow_openclaude_too():
    """Same guard, different default name — confirms it's not hard-
    coded to "claude" only."""
    agent = DeveloperAgent()
    bogus = ClaudeFamilyBackend(name="openclaude", binary="/tmp/x")
    with pytest.raises(ValueError):
        agent.register_backend(bogus)


def test_register_backend_refuses_to_shadow_every_default(monkeypatch):
    """Parametrized over ALL `_DEFAULT_BACKENDS` keys so the guard
    auto-covers any new default added in the future. Catches a refactor
    that hardcodes `{'claude','openclaude'}` as a literal set instead
    of reading from `_DEFAULT_BACKENDS`."""
    from src.agents.developer import _DEFAULT_BACKENDS

    for default_name in _DEFAULT_BACKENDS.keys():
        agent = DeveloperAgent()

        # Use a stub backend that satisfies the Backend protocol
        # without depending on the specific default class (e.g.
        # OpenCodeBackend isn't `ClaudeFamilyBackend`).
        class StubBackend:
            name = default_name

            def send(self, session, prompt, run_argv):
                return ""

        with pytest.raises(ValueError) as exc:
            agent.register_backend(StubBackend())
        assert default_name in str(exc.value), (
            f"refusal for {default_name!r} should mention the name; "
            f"got: {exc.value!r}"
        )


def test_register_backend_replace_true_permits_default_override():
    """The `replace=True` knob is the explicit-intent escape hatch:
    e.g. an integration test that wants to point `claude` at a fake
    binary it controls."""
    agent = DeveloperAgent()
    replacement = ClaudeFamilyBackend(name="claude", binary="/tmp/test-stub")
    agent.register_backend(replacement, replace=True)
    assert agent._backends["claude"] is replacement


def test_register_backend_non_default_names_work_without_replace():
    """The dynamic A2A spawn path uses `name=f"a2a:{url}"`, which never
    collides with a default. The guard must not impose `replace=True`
    on those — otherwise PR B's whole spawn flow would break."""
    agent = DeveloperAgent()
    # Mock backend (don't need real A2ABackend; the guard only checks
    # `backend.name` against `_DEFAULT_BACKENDS`).
    from src.agents.developer import Backend  # noqa: F401  (Protocol import)

    class FakeBackend:
        name = "a2a:http://example.com"

        def send(self, session, prompt, run_argv):
            return ""

    agent.register_backend(FakeBackend())
    assert "a2a:http://example.com" in agent._backends


def test_register_backend_replace_true_lets_a2a_url_re_register():
    """Re-spawning against the same A2A URL re-registers the same
    backend.name. Since A2A names aren't defaults, `replace=True` is
    not strictly required — but the developer_mcp_server passes it
    defensively. Both paths must work."""
    agent = DeveloperAgent()

    class FakeBackend:
        def __init__(self, marker):
            self.name = "a2a:http://x"
            self.marker = marker

        def send(self, session, prompt, run_argv):
            return ""

    first = FakeBackend("first")
    second = FakeBackend("second")
    agent.register_backend(first)
    agent.register_backend(second, replace=True)  # explicit
    assert agent._backends["a2a:http://x"].marker == "second"


# ── _turn_seq race ─────────────────────────────────────────────────────────


def test_send_concurrent_across_distinct_sessions_produces_unique_seqs(
    monkeypatch,
):
    """Different session ids don't share the per-session lock, so they
    used to race on `self._turn_seq += 1` (read-modify-write on a Python
    int isn't atomic across threads). With `itertools.count.__next__`
    they should each get a distinct, monotonically increasing `_seq`.

    We patch `DeveloperAgent._run` to a no-op so the test doesn't need
    real subprocesses, AND we monkey-patch `_persist` to call
    `time.sleep(0)` between the read and write of the seq write — that
    deliberately widens the racy window so a regression to the pre-fix
    `self._turn_seq += 1` is reliably caught instead of being papered
    over by GIL scheduling. With the fix in place (atomic
    `itertools.count.__next__`), the widened window is harmless and
    every issued seq is still unique.

    Volume: 16 threads × 25 turns each = 400 distinct seqs. Pre-fix,
    that's ~400 race opportunities; if any one collides the test
    fails.
    """
    import threading
    import time

    agent = DeveloperAgent()

    monkeypatch.setattr(
        DeveloperAgent, "_run",
        lambda self, argv, stdin, cwd, session_id, env_extra=None: "ok",
    )

    # Force a GIL switch *between* the seq counter call and the
    # persist write. Pre-fix this would interleave the read-modify-
    # write on `self._turn_seq` between threads.
    real_persist = DeveloperAgent._persist

    def slow_persist(self, sess):
        time.sleep(0)
        return real_persist(self, sess)

    monkeypatch.setattr(DeveloperAgent, "_persist", slow_persist)

    n_threads = 16
    turns_per_thread = 25
    expected_total = n_threads * turns_per_thread
    sids = [agent.new_session() for _ in range(n_threads)]
    barrier = threading.Barrier(n_threads)
    results: list[int] = []
    results_lock = threading.Lock()

    def worker(sid: str) -> None:
        barrier.wait()
        local: list[int] = []
        for _ in range(turns_per_thread):
            agent.send(sid, "hi")
            local.append(agent.get_session(sid)._seq)
        with results_lock:
            results.extend(local)

    threads = [threading.Thread(target=worker, args=(sid,)) for sid in sids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == expected_total
    # The contract: ALL issued seqs are unique across all threads and
    # sessions. Pre-fix, the race on `self._turn_seq += 1` produced
    # collisions; with itertools.count, never.
    assert len(set(results)) == expected_total, (
        f"expected {expected_total} distinct _seq values, "
        f"got {len(set(results))} unique. Duplicates: "
        f"{sorted(r for r in set(results) if results.count(r) > 1)[:10]}"
    )
    # And they form the contiguous range 1..expected_total.
    assert sorted(results) == list(range(1, expected_total + 1))


def test_turn_seq_counter_uses_itertools_count_not_attr_increment(monkeypatch):
    """White-box pin: the post-fix implementation MUST use the
    `itertools.count.__next__` machinery on `self._turn_seq_counter`,
    not a manual `self._turn_seq += 1`. Without this, a future
    refactor that "simplifies" the counter back into an attr-increment
    would silently re-introduce the cross-session race even if the
    integration test above happens to pass.

    Verifies the counter is actually called from `send()` by spying on
    the bound method. Cheap structural pin alongside the behavioral
    assertion above.
    """
    agent = DeveloperAgent()

    monkeypatch.setattr(
        DeveloperAgent, "_run",
        lambda self, argv, stdin, cwd, session_id, env_extra=None: "ok",
    )

    real_counter = agent._turn_seq_counter
    calls = []

    def spy_counter():
        v = real_counter()
        calls.append(v)
        return v

    agent._turn_seq_counter = spy_counter
    sid = agent.new_session()
    agent.send(sid, "ping")
    assert calls == [1], (
        f"expected exactly one counter call per send(); got {calls}"
    )


def test_turn_seq_counter_resumes_above_rehydrated_max(tmp_path, captured):
    """After rehydrate sets `_turn_seq` to the max persisted `_seq`,
    the new `itertools.count` counter must start at `_turn_seq + 1`.
    Verifies the new constructor logic (rebuild counter post-rehydrate).
    """
    seed = DeveloperAgent(data_dir=tmp_path)
    sid = seed.new_session(task_slug="alpha")
    seed.send(sid, "1")
    seed.send(sid, "2")
    max_seq = seed.get_session(sid)._seq
    assert max_seq == 2

    fresh = DeveloperAgent(data_dir=tmp_path)
    other = fresh.new_session(task_slug="beta")
    fresh.send(other, "first send on beta")
    # The new session's first turn must get a seq strictly greater
    # than anything on disk; otherwise list_sessions ordering breaks
    # and rehydrated counters can collide with new turns.
    assert fresh.get_session(other)._seq > max_seq


def test_turn_seq_counter_starts_at_one_with_empty_data_dir(tmp_path, captured):
    """Empty data_dir: rehydrate finds nothing, `_turn_seq` stays 0,
    counter starts at 1. Pins the no-disk-state baseline."""
    agent = DeveloperAgent(data_dir=tmp_path)
    sid = agent.new_session()
    agent.send(sid, "first")
    assert agent.get_session(sid)._seq == 1


def test_turn_seq_counter_starts_above_max_across_multiple_sessions(
    tmp_path, captured,
):
    """Rehydrate across SEVERAL persisted sessions with non-contiguous
    `_seq` values: the counter must start above the MAX of all of
    them, not above the last one written.

    Constructs sessions with seqs (1, 4, 2) by interleaving sends, then
    rehydrates and confirms the next issued seq is 5+.
    """
    seed = DeveloperAgent(data_dir=tmp_path)
    a = seed.new_session(task_slug="alpha")
    b = seed.new_session(task_slug="beta")
    c = seed.new_session(task_slug="gamma")
    seed.send(a, "1")  # _seq=1
    seed.send(b, "1")  # _seq=2
    seed.send(b, "2")  # _seq=3
    seed.send(b, "3")  # _seq=4
    seed.send(c, "1")  # _seq=5
    seed.send(a, "2")  # _seq=6 (so a._seq=6 > c._seq=5 > b._seq=4)
    max_existing = max(
        seed.get_session(sid)._seq for sid in (a, b, c)
    )
    assert max_existing == 6

    fresh = DeveloperAgent(data_dir=tmp_path)
    new_sid = fresh.new_session(task_slug="delta")
    fresh.send(new_sid, "first")
    # Must be > max across ALL rehydrated sessions, not just the last.
    assert fresh.get_session(new_sid)._seq > max_existing


# ── Phase 1 streaming surface ───────────────────────────────────────────────
#
# Phase 1 lands `send_stream` on `DeveloperAgent` and on every concrete
# `Backend`, with the per-backend impls all delegating to
# `default_send_stream` — i.e. yielding the full sync response as one
# Chunk. Per-backend streaming overrides arrive in Phase 2 (CLI) and
# Phase 4 (A2A). These tests pin the contract Phase 2+ have to preserve:
# zero behavioural change for sync callers, single-Chunk fallback for
# streaming callers, and the same per-Session lock semantics as sync `send`.


class _RecordingBackend:
    """Sync backend that records every send() call. Exposes the protocol
    surface (send + send_stream) so DeveloperAgent treats it identically
    to a real backend. send_stream delegates to default_send_stream so
    we exercise the Phase-1 fallback path end-to-end."""

    name = "recording"

    def __init__(self, response="ok"):
        self.response = response
        self.calls = []

    def send(self, session, prompt, run_argv):
        self.calls.append((session.id, prompt))
        return self.response

    async def send_stream(
        self, session, prompt, run_argv, run_argv_stream,
    ):
        # Recording backend doesn't stream — fall back to sync send.
        del run_argv_stream
        async for s in default_send_stream(self, session, prompt, run_argv):
            yield s


@pytest.mark.asyncio
async def test_send_stream_phase1_yields_full_sync_response_as_one_chunk():
    """The Phase-1 contract: streaming surface returns the full sync
    response as a single Chunk. This is what every Phase 2+ backend
    must continue to satisfy when its consumer collects the iterator."""
    backend = _RecordingBackend(response="hello world")
    agent = DeveloperAgent(
        backends={"recording": backend}, default_backend="recording",
    )
    sid = agent.new_session()

    chunks = [c async for c in agent.send_stream(sid, "hi")]

    assert chunks == [Chunk(text="hello world")]
    assert backend.calls == [(sid, "hi")]


@pytest.mark.asyncio
async def test_send_stream_runs_post_turn_bookkeeping():
    """`turn_count`, `last_used_at`, and `_seq` must update after a
    successful stream — same as sync `send`. Phase 2 and beyond rely on
    this; if streaming skipped bookkeeping, persistence + ordering
    invariants would silently drift on streaming-only callers."""
    backend = _RecordingBackend(response="x")
    agent = DeveloperAgent(
        backends={"recording": backend}, default_backend="recording",
    )
    sid = agent.new_session()
    sess = agent.get_session(sid)
    assert sess.turn_count == 0
    assert sess._seq == 0
    initial_last_used = sess.last_used_at

    [c async for c in agent.send_stream(sid, "hi")]

    assert sess.turn_count == 1
    assert sess._seq > 0
    assert sess.last_used_at >= initial_last_used


@pytest.mark.asyncio
async def test_send_stream_serialises_concurrent_calls_on_same_session_id():
    """Two coroutines streaming against the same session_id must
    serialise via the per-Session lock — the same lock sync `send`
    uses. The lock is acquired on a worker thread (asyncio.to_thread)
    so the second coroutine parks without blocking the event loop.

    Asserted by counting peak in-flight calls inside the backend: if
    serialisation works, peak is 1; if both ran in parallel it would
    be 2.
    """

    class _ConcurrencyTrackingBackend:
        name = "tracking"

        def __init__(self):
            self.in_flight = 0
            self.peak = 0
            self._lock = threading.Lock()

        def send(self, session, prompt, run_argv):
            with self._lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            # Sleep on the worker thread (default_send_stream punts
            # `send` to to_thread). 50ms is long enough for a parallel
            # second call to overlap if we missed serialisation.
            time.sleep(0.05)
            with self._lock:
                self.in_flight -= 1
            return "done"

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv_stream
            async for s in default_send_stream(self, session, prompt, run_argv):
                yield s

    backend = _ConcurrencyTrackingBackend()
    agent = DeveloperAgent(
        backends={"tracking": backend}, default_backend="tracking",
    )
    sid = agent.new_session()

    async def collect():
        return [c async for c in agent.send_stream(sid, "hi")]

    await asyncio.gather(collect(), collect())

    assert backend.peak == 1, (
        f"peak in-flight = {backend.peak}; concurrent send_streams against "
        "the same session_id did not serialise on the per-Session lock"
    )


@pytest.mark.asyncio
async def test_send_stream_releases_lock_on_consumer_abandonment():
    """If the consumer abandons the iterator (breaks out without
    consuming all chunks, or the async generator is closed by the
    runtime), the lock must still be released. Otherwise a subsequent
    `send` against the same session_id would deadlock.

    Pins `finally`-clause correctness — without it, this test
    deadlocks the second `send` call.
    """
    backend = _RecordingBackend(response="full response")
    agent = DeveloperAgent(
        backends={"recording": backend}, default_backend="recording",
    )
    sid = agent.new_session()

    # Open the async generator, take ONE chunk, then close it without
    # consuming further. Phase 1 only emits one chunk so this drains
    # the stream — but the test's intent is to exercise the
    # close-without-full-consume path (which Phase 2+ will actually
    # hit when consumers break out mid-stream).
    gen = agent.send_stream(sid, "first")
    chunks = []
    async for c in gen:
        chunks.append(c)
        break
    await gen.aclose()

    # If the lock leaked, this sync send would block forever. Run it
    # under a short asyncio.wait_for via to_thread so the test fails
    # cleanly on regression instead of hanging indefinitely.
    out = await asyncio.wait_for(
        asyncio.to_thread(agent.send, sid, "second"),
        timeout=2.0,
    )
    assert out == "full response"
    # First (streaming) turn + second (sync) turn → two backend calls.
    assert backend.calls == [(sid, "first"), (sid, "second")]


def test_concrete_backends_implement_send_stream():
    """Static check that each concrete `Backend` has an async
    `send_stream`. Catches an accidental rename / removal that would
    otherwise only surface at runtime under `await agent.send_stream`."""
    for backend_cls in (ClaudeFamilyBackend, OpenCodeBackend):
        assert hasattr(backend_cls, "send_stream"), (
            f"{backend_cls.__name__} must expose send_stream (Phase 1)"
        )
        assert asyncio.iscoroutinefunction(
            backend_cls.send_stream
        ) or _is_async_generator_function(backend_cls.send_stream), (
            f"{backend_cls.__name__}.send_stream must be async "
            "(yields chunks)"
        )


def _is_async_generator_function(fn):
    import inspect
    return inspect.isasyncgenfunction(fn)


# ── Phase 2: real CLI streaming via _run_stream ─────────────────────────────
#
# Phase 2 replaces ClaudeFamilyBackend.send_stream's Phase-1 fallback with
# `asyncio.create_subprocess_exec` + line-by-line stdout iteration. These
# tests use real subprocesses (python -c "...") to exercise the actual
# streaming code path — mocking asyncio.create_subprocess_exec to fake
# Process objects is fragile; running real children with deterministic
# output is more honest and not measurably slower.

import sys

from src.agents.developer import RunArgvStreamFn


@pytest.mark.asyncio
async def test_run_stream_yields_lines_incrementally():
    """`_run_stream` yields each stdout line as the subprocess produces
    it, not as one final blob. Pinned via a child that emits N lines
    with a small flush between each — the iterator must yield exactly N
    chunks, in order, before process exit."""
    agent = DeveloperAgent()
    script = (
        "import sys, time\n"
        "for i in range(3):\n"
        "    print(f'line-{i}', flush=True)\n"
        "    time.sleep(0.01)\n"
    )
    chunks = []
    async for chunk in agent._run_stream(
        argv=[sys.executable, "-c", script],
        stdin="",
        cwd=None,
        session_id="test-sid",
    ):
        chunks.append(chunk)

    # Each line includes its trailing newline.
    assert chunks == ["line-0\n", "line-1\n", "line-2\n"]


@pytest.mark.asyncio
async def test_run_stream_raises_called_process_error_with_buffered_stderr():
    """rc != 0 → BackendCalledProcessError with stderr buffered to
    process exit. Stderr is NEVER yielded as a chunk — it surfaces only
    on the error path. This matches the sync `_run` contract; consumers
    don't have to learn a new error shape."""
    agent = DeveloperAgent()
    script = (
        "import sys\n"
        "print('partial-stdout')\n"
        "sys.stderr.write('something broke\\n')\n"
        "sys.exit(7)\n"
    )

    chunks = []
    with pytest.raises(BackendCalledProcessError) as exc_info:
        async for chunk in agent._run_stream(
            argv=[sys.executable, "-c", script],
            stdin="",
            cwd=None,
            session_id="test-sid",
        ):
            chunks.append(chunk)

    err = exc_info.value
    assert err.returncode == 7
    assert "something broke" in err.stderr
    assert err.session_id == "test-sid"
    # Partial stdout MUST stay yielded — A2A artifacts are append-only,
    # consumer keeps what it kept.
    assert chunks == ["partial-stdout\n"]


@pytest.mark.asyncio
async def test_run_stream_raises_timeout_error_and_reaps_child():
    """Timeout must (a) raise BackendTimeoutError and (b) actually kill
    the child. The reap is what prevents zombies under load. We assert
    by checking the timeout fires within a small grace window — if the
    child weren't killed, the test would block until the script's
    natural sleep ended."""
    agent = DeveloperAgent(timeout=0.1)  # 100ms timeout
    # Sleep 5 seconds — well past the 100ms timeout. If reap fails the
    # test would either hang for 5s or leak a zombie.
    script = "import time; time.sleep(5); print('should-not-print')\n"

    start = time.monotonic()
    with pytest.raises(BackendTimeoutError) as exc_info:
        async for chunk in agent._run_stream(
            argv=[sys.executable, "-c", script],
            stdin="",
            cwd=None,
            session_id="timeout-sid",
        ):
            pass  # never yields anything before timeout
    elapsed = time.monotonic() - start

    assert exc_info.value.timeout == 0.1
    assert exc_info.value.session_id == "timeout-sid"
    # Generous upper bound: 100ms timeout + 2s terminate-grace + some
    # process-startup overhead. If we leaked the child this would hit
    # the 5s sleep and fail.
    assert elapsed < 4.0, f"timeout reap took {elapsed}s — child not killed?"


@pytest.mark.asyncio
async def test_run_stream_passes_stdin_to_child():
    """Stdin written to the child reaches it. Pinned by a child that
    echoes its stdin — confirms stdin.write + drain + close happens
    correctly."""
    agent = DeveloperAgent()
    script = (
        "import sys\n"
        "data = sys.stdin.read()\n"
        "print(f'got:{data}')\n"
    )
    chunks = []
    async for chunk in agent._run_stream(
        argv=[sys.executable, "-c", script],
        stdin="hello-stdin",
        cwd=None,
        session_id=None,
    ):
        chunks.append(chunk)

    assert "".join(chunks) == "got:hello-stdin\n"


@pytest.mark.asyncio
async def test_run_stream_threads_env_extra_to_child():
    """`env_extra` (e.g. FOCI_DEVELOPER_NESTING_DEPTH) reaches the
    subprocess env. Same contract as sync `_run`. Pinned because the
    sandbox-parity invariant (§4.3 invariant 5) requires identical env
    handling between sync and streaming paths."""
    agent = DeveloperAgent()
    script = (
        "import os\n"
        "print(os.environ.get('FOCI_DEVELOPER_NESTING_DEPTH', 'unset'))\n"
    )
    chunks = []
    async for chunk in agent._run_stream(
        argv=[sys.executable, "-c", script],
        stdin="",
        cwd=None,
        session_id=None,
        env_extra={"FOCI_DEVELOPER_NESTING_DEPTH": "3"},
    ):
        chunks.append(chunk)

    assert chunks == ["3\n"]


def test_wrap_argv_and_env_is_shared_between_sync_and_streaming():
    """Sandbox parity invariant (§4.3 invariant 5): both `_run` (sync) and
    `_run_stream` (async) call `_wrap_argv_and_env`. If a future refactor
    accidentally divorces them, sandbox config would silently bypass on
    streaming turns. This test pins source-level coupling via inspect.

    Augmented by `test_sandbox_wrap_called_for_both_sync_and_streaming`
    below — the source-level pin catches a missing helper call (someone
    inlines the wrapping in one path), the behavioural pin catches the
    weaker case where both paths call wrap_argv but via different code
    paths that could drift independently.
    """
    import inspect
    from src.agents.developer import DeveloperAgent as DA

    run_src = inspect.getsource(DA._run)
    run_stream_src = inspect.getsource(DA._run_stream)
    assert "_wrap_argv_and_env" in run_src, (
        "_run must call _wrap_argv_and_env to keep sandbox parity"
    )
    assert "_wrap_argv_and_env" in run_stream_src, (
        "_run_stream must call _wrap_argv_and_env — divergence would let "
        "streaming turns silently bypass PA Runtime's sandbox config"
    )


@pytest.mark.asyncio
async def test_sandbox_wrap_called_for_both_sync_and_streaming():
    """Behavioural pairing of the source-level test above: actually
    exercise sync `send` and async `send_stream` end-to-end with a
    recording Sandbox subclass; assert `wrap_argv` was called for
    both paths with the same shape of argv.

    This catches the failure mode where the source-level test passes
    (both methods reference _wrap_argv_and_env by name) but a refactor
    nonetheless divorces the actual sandbox-wrap call from one path —
    e.g. the helper exists but a future edit accidentally bypasses it
    on streaming turns. The recording sandbox sees the actual calls.
    """
    from src.runtime.sandbox import Sandbox

    class _RecordingSandbox(Sandbox):
        name = "recording"

        def __init__(self):
            self.calls: List[Tuple[str, List[str], Optional[str]]] = []

        def wrap_argv(self, argv, cwd):
            self.calls.append(("wrap", list(argv), cwd))
            return list(argv)  # identity-wrap so the child still runs

    sandbox = _RecordingSandbox()
    # Use a fake backend that hands a fixed argv so the wrap call is
    # deterministic across both paths. The argv runs `python -c "print('hi')"`
    # so the test produces real output without needing the claude binary.
    fixed_argv = [sys.executable, "-c", "print('hi')"]

    class _FixedArgvBackend:
        name = "fixed"

        def send(self, session, prompt, run_argv):
            return run_argv(fixed_argv, prompt)

        async def send_stream(self, session, prompt, run_argv, run_argv_stream):
            del run_argv  # streaming path drives run_argv_stream
            async for chunk in run_argv_stream(fixed_argv, prompt):
                yield chunk

    agent = DeveloperAgent(
        backends={"fixed": _FixedArgvBackend()},
        default_backend="fixed",
        sandbox=sandbox,
    )
    sid = agent.new_session()

    # Sync path
    sync_out = agent.send(sid, "")
    assert sync_out == "hi\n"

    # Streaming path
    stream_chunks = [c async for c in agent.send_stream(sid, "")]
    assert [c.text for c in stream_chunks] == ["hi\n"]

    # Both paths must have hit wrap_argv with the same argv shape.
    wrap_calls = [c for c in sandbox.calls if c[0] == "wrap"]
    assert len(wrap_calls) == 2, (
        f"expected wrap_argv called once per path (sync + streaming); "
        f"got {len(wrap_calls)}: {sandbox.calls}"
    )
    sync_argv, stream_argv = wrap_calls[0][1], wrap_calls[1][1]
    assert sync_argv == stream_argv == fixed_argv, (
        "argv handed to sandbox.wrap_argv differs between sync and "
        "streaming paths — sandbox parity invariant broken"
    )


@pytest.mark.asyncio
async def test_run_stream_closes_stdin_even_when_empty():
    """Sync `_run` uses `subprocess.run(input=stdin)` which closes
    stdin via communicate() regardless of whether input is empty. The
    streaming path must mirror this: a child that reads stdin (e.g.
    `claude -p` with an empty-prompt edge case) would otherwise block
    forever waiting for input that never arrives.

    Pinned via a child that reads stdin to EOF, then prints. If stdin
    isn't closed, the read blocks and the test times out.
    """
    agent = DeveloperAgent(timeout=3.0)
    script = (
        "import sys\n"
        "data = sys.stdin.read()\n"  # blocks until EOF
        "print(f'len:{len(data)}', flush=True)\n"
    )
    chunks = []
    async for chunk in agent._run_stream(
        argv=[sys.executable, "-c", script],
        stdin="",
        cwd=None,
        session_id=None,
    ):
        chunks.append(chunk)
    assert chunks == ["len:0\n"]


@pytest.mark.asyncio
async def test_run_stream_terminates_child_on_consumer_abandonment(monkeypatch):
    """Consumer abandons mid-stream (break / aclose) → finally cleanup
    terminates the child. Without the finally, an abandoned stream
    leaks the subprocess as a zombie.

    Pinned by capturing the proc via a wrapper around
    `asyncio.create_subprocess_exec`: after `gen.aclose()`, the child's
    `returncode` must be set (i.e. the process is dead). Negative
    returncode on Unix = killed by signal (specifically SIGTERM = -15);
    natural exit would be 0 since the script doesn't error.
    """
    captured: List[Any] = []
    real_create = asyncio.create_subprocess_exec

    async def capturing_create(*args, **kwargs):
        proc = await real_create(*args, **kwargs)
        captured.append(proc)
        return proc

    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", capturing_create,
    )

    agent = DeveloperAgent()
    # Long-running child. If finally cleanup is missing, this script
    # runs forever (until the OS reaps the orphan, which won't happen
    # before the test process exits).
    script = (
        "import time\n"
        "while True:\n"
        "    print('tick', flush=True)\n"
        "    time.sleep(0.01)\n"
    )

    gen = agent._run_stream(
        argv=[sys.executable, "-c", script],
        stdin="",
        cwd=None,
        session_id="abandon-sid",
    )

    # Consume one chunk, then break out — the consumer abandons mid-stream.
    chunks = []
    async for chunk in gen:
        chunks.append(chunk)
        break  # GeneratorExit fires through the generator on close

    # Explicit aclose runs the finally deterministically (vs GC).
    await gen.aclose()

    assert len(captured) == 1, "create_subprocess_exec wrapper missed the call"
    proc = captured[0]
    # Cleanup may still be racing the test loop; give it a brief window.
    # If the finally is missing entirely, this would hang until the
    # outer test timeout.
    await asyncio.wait_for(proc.wait(), timeout=3.0)
    assert proc.returncode is not None, (
        "child process not reaped after consumer abandonment"
    )
    # Negative returncode = killed by signal (SIGTERM=-15). Natural
    # exit of the script can't happen — it's an infinite loop.
    assert proc.returncode != 0, (
        f"expected signal-kill (returncode < 0); got {proc.returncode} "
        f"— did the script exit naturally before cleanup?"
    )


@pytest.mark.asyncio
async def test_claude_family_backend_send_stream_drives_run_argv_stream():
    """Phase 2: ClaudeFamilyBackend.send_stream uses `run_argv_stream`,
    not `run_argv`. Pinned via a recording stream-runner that captures
    the argv it was handed and yields fixed chunks."""
    captured_argv = []

    async def fake_run_argv_stream(argv, stdin):
        captured_argv.append(list(argv))
        for chunk in ["chunk-1\n", "chunk-2\n", "final\n"]:
            yield chunk

    def fake_run_argv(argv, stdin):
        # Sync runner — must NOT be called from send_stream (Phase 2
        # streaming path uses run_argv_stream exclusively).
        raise AssertionError(
            "sync run_argv called from send_stream — Phase 2 should "
            "drive run_argv_stream instead"
        )

    backend = ClaudeFamilyBackend(name="claude", binary="claude")
    # Build a Session by hand; we don't go through the agent here so
    # we can isolate the backend's behaviour.
    from src.agents.developer import Session
    sess = Session(
        id="test-sid",
        backend="claude",
        cwd=None,
        system_prompt="be terse",
        turn_count=0,
    )

    chunks = []
    async for chunk in backend.send_stream(
        sess, "hi", fake_run_argv, fake_run_argv_stream,
    ):
        chunks.append(chunk)

    assert chunks == ["chunk-1\n", "chunk-2\n", "final\n"]
    # And the argv it built is the same shape sync `send` would build —
    # first turn, includes --session-id and --system-prompt.
    assert captured_argv == [[
        "claude", "-p",
        "--session-id", "test-sid",
        "--system-prompt", "be terse",
    ]]


@pytest.mark.asyncio
async def test_send_stream_end_to_end_via_real_subprocess():
    """End-to-end: agent.send_stream → ClaudeFamilyBackend.send_stream
    → _run_argv_stream closure → _run_stream → real subprocess. Uses
    a fake binary that mimics Claude Code's `-p` shape: reads stdin,
    emits N lines to stdout. The full chain produces N Chunks.

    This is what Phase 3 (PA Runtime UI streaming) will actually
    consume; Phase 2's deliverable is that this works at all."""
    # Build a backend pointed at python -c "..." instead of `claude`,
    # so we don't need the real binary. Use the script's stdin to
    # confirm the prompt makes it through.
    script = (
        "import sys\n"
        "data = sys.stdin.read().strip()\n"
        "for word in data.split():\n"
        "    print(word, flush=True)\n"
    )
    backend = ClaudeFamilyBackend(name="fake", binary=sys.executable)
    # Override build_argv so it hands -c <script> instead of -p flags;
    # we're testing the streaming path, not the flag-building path.
    backend.build_argv = lambda **kw: [sys.executable, "-c", script]

    agent = DeveloperAgent(
        backends={"fake": backend}, default_backend="fake",
    )
    sid = agent.new_session()
    chunks = [c async for c in agent.send_stream(sid, "alpha beta gamma")]

    texts = [c.text for c in chunks]
    assert texts == ["alpha\n", "beta\n", "gamma\n"]
    # Bookkeeping ran (post-stream).
    assert agent.get_session(sid).turn_count == 1


@pytest.mark.asyncio
async def test_send_stream_propagates_partial_then_error():
    """Subprocess emits N chunks then exits non-zero. Consumer keeps
    the chunks already yielded; the iterator raises after the last
    good chunk. Bookkeeping does NOT fire (turn_count stays at 0).

    A2A executor consumer (Phase 4) relies on this: chunks already
    sent as artifact_update events stay visible to the client; the
    Task transitions to FAILED rather than rolling back."""
    script = (
        "import sys\n"
        "print('chunk-a', flush=True)\n"
        "print('chunk-b', flush=True)\n"
        "sys.stderr.write('boom\\n')\n"
        "sys.exit(1)\n"
    )
    backend = ClaudeFamilyBackend(name="fake", binary=sys.executable)
    backend.build_argv = lambda **kw: [sys.executable, "-c", script]
    agent = DeveloperAgent(
        backends={"fake": backend}, default_backend="fake",
    )
    sid = agent.new_session()

    chunks = []
    with pytest.raises(BackendCalledProcessError) as exc_info:
        async for chunk in agent.send_stream(sid, "irrelevant"):
            chunks.append(chunk)

    assert [c.text for c in chunks] == ["chunk-a\n", "chunk-b\n"]
    assert exc_info.value.returncode == 1
    assert "boom" in exc_info.value.stderr
    # Bookkeeping skipped on error — same contract as sync `send`.
    assert agent.get_session(sid).turn_count == 0


# ── cancel() ────────────────────────────────────────────────────────────────


def test_cancel_with_no_inflight_send_returns_false(captured):
    """No `send()` is running for the given session id ⇒ cancel is a
    no-op. Returns False so callers can distinguish "killed something"
    from "nothing to do".
    """
    agent = DeveloperAgent()
    sid = agent.new_session()
    assert agent.cancel(sid) is False
    # Cancel against a never-allocated id is also fine — same False.
    assert agent.cancel("does-not-exist") is False


def test_cancel_against_unknown_session_id_returns_false(captured):
    """No registry coupling — cancel just looks at the in-flight Popen
    map, so an id that was never allocated as a Session is still a
    clean False."""
    agent = DeveloperAgent()
    assert agent.cancel("never-existed") is False


def test_cancel_terminates_real_inflight_subprocess():
    """End-to-end cancel against a genuinely running `sleep` subprocess.
    Drives `send()` from one thread (which blocks inside `_run`'s
    `proc.communicate`), then invokes `cancel()` from the test thread
    and asserts the send terminates within the SIGTERM grace window.
    """
    import threading
    import time

    # Use a backend whose argv is `["sh", "-c", "sleep 60"]` — long
    # enough that the test would hang for a minute if cancel didn't
    # work, short enough that any real failure is obvious.
    class _SleepyBackend:
        name = "sleepy"

        def send(self, session, prompt, run_argv):
            return run_argv(["sh", "-c", "sleep 60"], "")

    agent = DeveloperAgent(
        backends={"sleepy": _SleepyBackend()},
        default_backend="sleepy",
        timeout=30.0,
    )
    sid = agent.new_session()

    result_holder: dict = {}

    def go():
        try:
            agent.send(sid, "ignored")
            result_holder["ok"] = True
        except BackendCancelledError as e:
            result_holder["cancelled"] = e
        except Exception as e:  # noqa: BLE001
            result_holder["other"] = e

    t = threading.Thread(target=go)
    t.start()
    # Wait for the send thread to actually register the Popen.
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if sid in agent._inflight:
            break
        time.sleep(0.02)
    else:
        t.join(timeout=1.0)
        raise AssertionError(
            f"send never registered an in-flight Popen; "
            f"result={result_holder}"
        )

    started = time.time()
    assert agent.cancel(sid) is True
    t.join(timeout=20.0)
    elapsed = time.time() - started
    assert not t.is_alive(), "send thread didn't terminate after cancel"
    # SIGTERM grace is _CHILD_REAP_GRACE_S (2s by default), but loaded
    # CI runners can take longer to schedule + signal. Cap at 15s —
    # well above the 4s of the tight bound but tight enough that a
    # genuine hang (e.g. the lock-deadlock the brief warned about)
    # still fails the test in a reasonable wall-clock time.
    assert elapsed < 15.0, f"cancel took too long: {elapsed:.2f}s"
    assert "cancelled" in result_holder, f"unexpected: {result_holder}"
    assert result_holder["cancelled"].session_id == sid


def test_cancel_one_session_does_not_affect_another():
    """Two long-running sends in flight against different session ids;
    cancel one, the other keeps going.
    """
    import threading
    import time

    class _SleepyBackend:
        name = "sleepy"

        def __init__(self):
            self.cmd = ["sh", "-c", "sleep 30"]

        def send(self, session, prompt, run_argv):
            return run_argv(self.cmd, "")

    backend = _SleepyBackend()
    agent = DeveloperAgent(
        backends={"sleepy": backend},
        default_backend="sleepy",
        timeout=10.0,
    )
    sid_a = agent.new_session()
    sid_b = agent.new_session()
    results: dict = {}

    def go(sid, key):
        try:
            agent.send(sid, "x")
            results[key] = "ok"
        except BackendCancelledError:
            results[key] = "cancelled"
        except Exception as e:  # noqa: BLE001
            results[key] = e

    ta = threading.Thread(target=go, args=(sid_a, "a"))
    tb = threading.Thread(target=go, args=(sid_b, "b"))
    ta.start()
    tb.start()
    # Wait for both to register their Popens.
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if sid_a in agent._inflight and sid_b in agent._inflight:
            break
        time.sleep(0.02)
    else:
        raise AssertionError("one or both sends never started")

    assert agent.cancel(sid_a) is True
    ta.join(timeout=5.0)
    assert results.get("a") == "cancelled"

    # B is still running. Cancel it too so the test exits cleanly
    # (don't wait the full 30s sleep).
    assert sid_b in agent._inflight
    assert agent.cancel(sid_b) is True
    tb.join(timeout=5.0)
    assert results.get("b") == "cancelled"


def test_cancel_takes_priority_over_called_process_error(monkeypatch):
    """Even when the subprocess exits non-zero (the SIGKILL outcome),
    cancel() takes precedence and `_run` raises BackendCancelledError
    instead of BackendCalledProcessError. This is the load-bearing
    guarantee for the executor's CANCELED-vs-FAILED ordering.
    """

    class _CooperativePopen:
        """A Popen that simulates 'cancel() ran while I was waiting' by
        consulting the agent's `_cancelled` map directly during
        communicate(). When cancelled, it returns a non-zero exit
        as if SIGKILL had landed — that's exactly the scenario the
        precedence rule has to handle.
        """

        def __init__(self, agent_ref):
            self._agent_ref = agent_ref
            # `None` mirrors a real Popen pre-exit. cancel()'s
            # short-circuit returns False if returncode is set, so
            # this MUST stay None until communicate() flips it after
            # the simulated SIGTERM.
            self.returncode = None

        def communicate(self, input=None, timeout=None):
            # Simulate cancel() arriving mid-call (proc still alive,
            # returncode=None). cancel() sets _cancelled, then we
            # transition the fake to its post-SIGTERM state.
            sid = next(iter(self._agent_ref()._inflight.keys()), None)
            if sid is not None:
                self._agent_ref().cancel(sid)
            self.returncode = -15  # SIGTERM exit on POSIX
            return "", ""

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    agent_holder: dict = {}

    def factory(*args, **kwargs):
        return _CooperativePopen(lambda: agent_holder["agent"])

    monkeypatch.setattr(subprocess, "Popen", factory)
    agent = DeveloperAgent()
    agent_holder["agent"] = agent
    sid = agent.new_session()
    with pytest.raises(BackendCancelledError) as exc_info:
        agent.send(sid, "x")
    assert exc_info.value.session_id == sid
    # And the registry was cleaned up.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


def test_session_for_slug_finds_existing(captured):
    """`session_for_slug` is the read-only counterpart to find_or_new
    used by the A2A executor's cancel path. Should match by task_slug
    without allocating a fresh session as a side effect."""
    agent = DeveloperAgent()
    sid = agent.new_session(task_slug="alpha")
    assert agent.session_for_slug("alpha") == sid
    # No side-effect allocation:
    assert agent.session_for_slug("never-existed") is None
    assert len(agent.list_sessions()) == 1


# ── cancel: edge cases ──────────────────────────────────────────────────────


def test_cancel_after_successful_send_is_noop_with_no_orphaned_state(captured):
    """`send()` ran to completion and unregistered. A late cancel for
    that session id must return False AND not leave a stale entry in
    `_cancelled` — otherwise the next `send()` on the same session
    would falsely surface BackendCancelledError on the next turn.
    """
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "first")
    assert agent.cancel(sid) is False
    assert sid not in agent._inflight
    assert sid not in agent._cancelled

    # Second send must NOT see the stale flag — it should complete
    # cleanly. (The captured fixture's fake Popen always returns 0
    # so a False positive on _cancelled would manifest as a spurious
    # BackendCancelledError.)
    out = agent.send(sid, "second")
    assert out == "reply#2"


def test_cancel_during_popen_pre_registration_now_terminates(monkeypatch):
    """Eager-flag protocol: cancel arriving while Popen() is in
    progress (BEFORE `_inflight[sid] = proc`) lands on the
    `_SPAWNING` sentinel, sets `_cancelled=True`, and returns True.
    `_run` re-checks the flag after Popen returns and terminates
    the just-spawned proc — BackendCancelledError, not "ran to
    completion uninterrupted."

    Pre-fix this returned False (no entry in _inflight at the
    moment of the cancel), proc would run to completion. The fix
    closes that soundness gap by registering a sentinel before
    the spawn so cancel always has something to set the flag on.
    """
    from src.agents.developer import _SPAWNING

    cancel_results: list = []
    agent_box: dict = {}

    class _RacingPopen:
        def __init__(self, *args, **kwargs):
            # cancel() during Popen() now sees the _SPAWNING sentinel
            # registered by `_run` BEFORE the spawn. The eager-flag
            # protocol means cancel returns True (intent recorded);
            # `_run` re-checks after Popen returns and terminates.
            sid_in_flight = next(
                iter(agent_box["agent"]._sessions.keys()), None,
            )
            if sid_in_flight is not None:
                # At this moment the sentinel must be registered.
                assert (
                    agent_box["agent"]._inflight.get(sid_in_flight)
                    is _SPAWNING
                )
                cancel_results.append(
                    agent_box["agent"].cancel(sid_in_flight),
                )
            self.returncode = None  # alive — communicate() flips it

        def communicate(self, input=None, timeout=None):
            self.returncode = -15  # simulate SIGTERM exit
            return "", ""

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", _RacingPopen)
    agent = DeveloperAgent()
    agent_box["agent"] = agent
    sid = agent.new_session()

    with pytest.raises(BackendCancelledError):
        agent.send(sid, "x")

    # cancel() landed on the sentinel and returned True (intent
    # recorded). Pre-fix this would have been False.
    assert cancel_results == [True]
    # Registry cleaned up by the runner's finally.
    assert sid not in agent._cancelled
    assert sid not in agent._inflight


def test_popen_filenotfounderror_does_not_leak_inflight(monkeypatch):
    """Binary missing → `subprocess.Popen()` raises FileNotFoundError
    BEFORE `_inflight[sid] = proc` runs. The exception propagates
    (not wrapped in DeveloperError today — that's a separate design
    question), but `_inflight` must stay clean: otherwise a later
    cancel() would find a phantom entry pointing at a nonexistent
    proc."""

    def boom(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'claude'")

    monkeypatch.setattr(subprocess, "Popen", boom)
    agent = DeveloperAgent()
    sid = agent.new_session()
    with pytest.raises(FileNotFoundError):
        agent.send(sid, "x")
    # No phantom Popen registered for the failed session.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


@pytest.mark.asyncio
async def test_cancel_terminates_streaming_subprocess(tmp_path):
    """Cancel must also work against the streaming `_run_stream` path,
    not just sync `_run`. Production A2A flow goes through
    `executor.execute → developer.send_stream → ClaudeFamilyBackend
    .send_stream → _run_stream` (asyncio subprocess) — if cancel only
    interrupted Popen, it would be dead code in production.

    Drives a streaming `sleep` subprocess from a task, calls
    cancel() from another asyncio task, asserts the stream raises
    BackendCancelledError within the SIGTERM grace window.
    """

    class _StreamSleepyBackend:
        """Streams via `_run_stream` — exercises the asyncio
        subprocess path, not the sync Popen path the existing
        cancel test covers."""

        name = "stream_sleepy"

        def send(self, session, prompt, run_argv):
            return run_argv(["sh", "-c", "sleep 60"], "")

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv  # streaming path uses run_argv_stream directly
            async for chunk in run_argv_stream(
                ["sh", "-c", "sleep 60"], "",
            ):
                yield chunk

    agent = DeveloperAgent(
        backends={"stream_sleepy": _StreamSleepyBackend()},
        default_backend="stream_sleepy",
        timeout=30.0,
        data_dir=tmp_path,
    )
    sid = agent.new_session()

    result_holder: dict = {}

    async def consume():
        try:
            async for chunk in agent.send_stream(sid, "ignored"):
                pass  # sleep produces no output before being killed
            result_holder["ok"] = True
        except BackendCancelledError as e:
            result_holder["cancelled"] = e
        except Exception as e:  # noqa: BLE001
            result_holder["other"] = e

    consumer_task = asyncio.create_task(consume())
    # Wait for the streaming proc to register in _inflight.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while loop.time() < deadline:
        if sid in agent._inflight:
            break
        await asyncio.sleep(0.02)
    else:
        consumer_task.cancel()
        raise AssertionError(
            f"send_stream never registered an in-flight proc; "
            f"result={result_holder}"
        )

    # Confirm we're exercising the new async-Process branch of
    # cancel() — not the sync-Popen branch. A regression that
    # restored isinstance(proc, subprocess.Popen) gating would
    # silently route through the sync wait path against this
    # registered proc; this assertion fails fast in that case.
    assert isinstance(
        agent._inflight[sid], asyncio.subprocess.Process,
    ), f"expected asyncio.subprocess.Process, got {type(agent._inflight[sid]).__name__}"

    started = loop.time()
    # cancel() runs sync but is fast (one terminate() call for the
    # async proc; no sync wait). Calling it directly from the test
    # task is fine — it doesn't block the event loop.
    assert agent.cancel(sid) is True

    # Consumer wakes up via EOF on readline → loop exits → finally
    # reaps → BackendCancelledError raises.
    await asyncio.wait_for(consumer_task, timeout=15.0)
    elapsed = loop.time() - started
    assert "cancelled" in result_holder, f"unexpected: {result_holder}"
    assert result_holder["cancelled"].session_id == sid
    # Cancel() returned without sync-waiting (async branch); the
    # async proc's reap happens in `_run_stream`'s finally on the
    # event loop. End-to-end should be well under a few seconds —
    # tighter bound catches regressions where cancel propagation
    # silently degrades to multi-second latency.
    assert elapsed < 5.0, f"streaming cancel took too long: {elapsed:.2f}s"
    # Registry cleaned up.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


def test_cancel_after_streaming_completion_is_noop(captured):
    """A cancel that arrives after a streaming turn completed (proc
    exit + finally ran + _inflight popped) returns False and leaves
    no orphaned `_cancelled` flag. Mirrors the sync-path test
    `test_cancel_after_successful_send_is_noop_with_no_orphaned_state`
    for the streaming side, which the rebase exposed as untested."""
    # Note: Uses `captured` fixture but doesn't actually run the
    # streaming subprocess — instead drives the registry directly,
    # since the invariant we care about is post-completion state.
    agent = DeveloperAgent()
    sid = agent.new_session()
    # Simulate: a streaming turn just finished, registry is clean.
    assert sid not in agent._inflight
    assert agent.cancel(sid) is False
    assert sid not in agent._cancelled

    # Also: a cancel against a session that never had a streaming
    # turn at all — same answer.
    other_sid = agent.new_session()
    assert agent.cancel(other_sid) is False
    assert other_sid not in agent._cancelled


def test_cancel_short_circuits_when_proc_already_exited(monkeypatch):
    """The cancel() short-circuit: if the in-flight proc already
    exited (returncode is not None) but the runner's finally hasn't
    run yet to unregister, cancel() returns False and does NOT set
    the cancelled flag — preventing a spurious BackendCancelledError
    on a successfully-completed turn.

    Without the short-circuit, this race produces: send() returns the
    full output to the consumer, cancel() sets _cancelled=True,
    finally pops the flag, raises BackendCancelledError after the
    consumer already saw the result.
    """
    agent = DeveloperAgent()
    sid = agent.new_session()

    class _ExitedPopen:
        """Popen-shaped fake whose returncode is already set —
        simulates the runner racing past `proc.communicate` returning
        but not yet popping `_inflight`."""
        returncode = 0
        pid = 99999

        def terminate(self):
            raise AssertionError("cancel() should short-circuit, not signal")

        def kill(self):
            raise AssertionError("cancel() should short-circuit, not signal")

        def wait(self, timeout=None):
            return 0

    proc = _ExitedPopen()
    with agent._inflight_lock:
        agent._inflight[sid] = proc

    # Cancel sees a registered proc but its returncode is set —
    # short-circuit returns False, no signal sent, no flag set.
    assert agent.cancel(sid) is False
    assert sid not in agent._cancelled
    # Cleanup: the registry stays as-is until the runner's finally
    # would normally pop it; we pop manually here to leave a clean
    # registry for any subsequent test sharing this fixture.
    agent._inflight.pop(sid, None)

@pytest.mark.asyncio
async def test_cancel_streaming_from_worker_thread_matches_production_shape(tmp_path):
    """The production A2A executor calls developer.cancel() via
    `asyncio.to_thread` — cancel() runs on a worker thread while the
    event loop is busy with the streaming async-for. The existing
    streaming-cancel test calls cancel() directly from the test task
    (same loop), which can't surface real cross-thread hazards (lock
    contention, memory ordering on `_inflight`/`_cancelled`).

    This test mirrors production: spawn the streaming proc, dispatch
    cancel via to_thread, assert the stream terminates with
    BackendCancelledError and the registry is clean.
    """
    class _StreamSleepyBackend:
        name = "stream_sleepy"

        def send(self, session, prompt, run_argv):
            return run_argv(["sh", "-c", "sleep 60"], "")

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv
            async for chunk in run_argv_stream(
                ["sh", "-c", "sleep 60"], "",
            ):
                yield chunk

    agent = DeveloperAgent(
        backends={"stream_sleepy": _StreamSleepyBackend()},
        default_backend="stream_sleepy",
        timeout=30.0,
        data_dir=tmp_path,
    )
    sid = agent.new_session()

    result_holder: dict = {}

    async def consume():
        try:
            async for chunk in agent.send_stream(sid, "ignored"):
                pass
            result_holder["ok"] = True
        except BackendCancelledError as e:
            result_holder["cancelled"] = e

    consumer_task = asyncio.create_task(consume())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while loop.time() < deadline:
        if sid in agent._inflight:
            break
        await asyncio.sleep(0.02)
    else:
        consumer_task.cancel()
        raise AssertionError("send_stream never registered an in-flight proc")

    # The production threading model: cancel() runs on a worker thread.
    # asyncio.to_thread schedules cancel onto the default executor.
    # While cancel() runs there, the event loop continues servicing
    # the streaming consumer.
    cancel_result = await asyncio.to_thread(agent.cancel, sid)
    assert cancel_result is True

    await asyncio.wait_for(consumer_task, timeout=15.0)
    assert "cancelled" in result_holder, f"unexpected: {result_holder}"
    assert result_holder["cancelled"].session_id == sid
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


@pytest.mark.asyncio
async def test_create_subprocess_exec_failure_does_not_leak_streaming_inflight(
    monkeypatch, tmp_path,
):
    """Mirrors the sync-path `test_popen_filenotfounderror_does_not_
    leak_inflight` for the streaming side. If
    `asyncio.create_subprocess_exec` raises (binary missing, EAGAIN,
    no fork resources), the exception propagates BEFORE `_inflight`
    registration. The registry must stay clean — otherwise a later
    cancel() would find a phantom entry pointing at no real proc."""

    async def boom(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] No such file or directory: 'claude'")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)

    class _StreamBackend:
        name = "stream"

        def send(self, session, prompt, run_argv):
            return run_argv(["missing-binary"], "")

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv
            async for chunk in run_argv_stream(["missing-binary"], ""):
                yield chunk

    agent = DeveloperAgent(
        backends={"stream": _StreamBackend()},
        default_backend="stream",
        data_dir=tmp_path,
    )
    sid = agent.new_session()

    with pytest.raises(FileNotFoundError):
        async for chunk in agent.send_stream(sid, "ignored"):
            pass

    assert sid not in agent._inflight
    assert sid not in agent._cancelled


@pytest.mark.asyncio
async def test_streaming_cancel_after_partial_chunks_yielded(tmp_path):
    """Production shape: consumer received N chunks via
    `add_artifact(append=True)`, then cancel arrives. The chunks
    already on the wire stay there (A2A artifacts are append-only).
    `_run_stream` raises BackendCancelledError after the partial
    output, NOT BackendCalledProcessError. Otherwise the executor's
    error-handling arm would map the (legitimate) cancellation onto
    FAILED, double-stating with the cancel side's CANCELED.

    Drives a child that emits a few lines, then sleeps. Cancel fires
    after the lines are seen.
    """
    class _PartialOutputBackend:
        name = "partial"

        def send(self, session, prompt, run_argv):
            return run_argv(
                ["sh", "-c", "echo a; echo b; echo c; exec sleep 60"], "",
            )

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv
            async for chunk in run_argv_stream(
                ["sh", "-c", "echo a; echo b; echo c; exec sleep 60"], "",
            ):
                yield chunk

    agent = DeveloperAgent(
        backends={"partial": _PartialOutputBackend()},
        default_backend="partial",
        timeout=30.0,
        data_dir=tmp_path,
    )
    sid = agent.new_session()

    chunks_received: list = []
    raised: dict = {}
    seen_three = asyncio.Event()

    async def consume():
        try:
            async for chunk in agent.send_stream(sid, "x"):
                chunks_received.append(chunk)
                if len(chunks_received) >= 3 and not seen_three.is_set():
                    seen_three.set()
        except BackendCancelledError as e:
            raised["err"] = e

    consumer = asyncio.create_task(consume())
    # Wait for the consumer to receive the early lines, THEN dispatch
    # cancel from a separate path. Doing the cancel from inside the
    # async-for body would block the iterator on `await
    # to_thread(...)` and the readline that should see SIGTERM-EOF
    # never gets a chance to wake up.
    await asyncio.wait_for(seen_three.wait(), timeout=10.0)
    cancel_result = await asyncio.to_thread(agent.cancel, sid)
    assert cancel_result is True

    await asyncio.wait_for(consumer, timeout=10.0)

    # Partial output stays — the contract A2A artifacts depend on.
    assert len(chunks_received) >= 3, f"expected >=3 chunks, got {chunks_received!r}"
    # Chunks are `Chunk(text=...)` — first line was 'a\n'.
    assert chunks_received[0].text.strip() == "a"
    # The terminal exception is BackendCancelledError (NOT
    # BackendCalledProcessError) — the executor's cancel-arm-silent
    # contract depends on this.
    assert "err" in raised, "streaming should have raised BackendCancelledError"
    assert isinstance(raised["err"], BackendCancelledError)
    assert raised["err"].session_id == sid
    # Registry cleaned up.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled



# ── eager-flag protocol: cancel-during-spawn ────────────────────────────────


def test_cancel_during_sync_popen_spawn_terminates_immediately(monkeypatch):
    """Sync `_run` registers a `_SPAWNING` sentinel BEFORE calling
    Popen. A cancel that fires DURING Popen() (inside the fake)
    sees the sentinel, sets `_cancelled=True`, returns True. After
    Popen returns we re-check the flag and terminate the just-
    spawned proc immediately, raising BackendCancelledError instead
    of running it to completion.

    Pre-fix this returned False (no entry in _inflight at the
    moment of the cancel), proc would run to completion uninterrupted.
    """
    from src.agents.developer import _SPAWNING

    agent_box: dict = {}
    sentinel_was_seen = False
    terminate_called = False

    class _DuringSpawnPopen:
        """Fake Popen whose __init__ fires cancel(), letting us
        observe the eager-flag handshake."""
        def __init__(self, *args, **kwargs):
            nonlocal sentinel_was_seen
            agent = agent_box["agent"]
            sid = next(iter(agent._sessions))
            # At this exact moment, _inflight[sid] should be the
            # spawning sentinel — that's the contract being tested.
            sentinel_was_seen = (
                agent._inflight.get(sid) is _SPAWNING
            )
            cancel_returned = agent.cancel(sid)
            agent_box["cancel_returned"] = cancel_returned
            self.returncode = None  # alive

        def communicate(self, input=None, timeout=None):
            # _run will call terminate() between Popen returning and
            # communicate(); after terminate the proc is "killed".
            self.returncode = -15
            return "", ""

        def terminate(self):
            nonlocal terminate_called
            terminate_called = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", _DuringSpawnPopen)
    agent = DeveloperAgent()
    agent_box["agent"] = agent
    sid = agent.new_session()

    with pytest.raises(BackendCancelledError) as exc_info:
        agent.send(sid, "x")
    assert exc_info.value.session_id == sid
    assert sentinel_was_seen, (
        "cancel() during Popen() should have observed the _SPAWNING "
        "sentinel — eager-flag protocol regression"
    )
    assert agent_box["cancel_returned"] is True, (
        "cancel() landing on the sentinel must return True (signalling "
        "intent), not False"
    )
    assert terminate_called, (
        "_run should re-check the cancel flag after Popen returns and "
        "terminate the just-spawned proc"
    )
    # Registry cleaned up by the runner's finally.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


@pytest.mark.asyncio
async def test_cancel_during_async_spawn_terminates_immediately(
    monkeypatch, tmp_path,
):
    """Async `_run_stream` registers a `_SPAWNING` sentinel BEFORE
    `await create_subprocess_exec(...)`. A cancel that lands during
    that await sets `_cancelled=True`; after the spawn we terminate
    immediately and raise BackendCancelledError.

    This was the headline race the rebase deferred — now closed.
    """
    from src.agents.developer import _SPAWNING

    agent_box: dict = {}
    sentinel_was_seen = False
    real_exec = asyncio.create_subprocess_exec

    async def slow_exec(*args, **kwargs):
        nonlocal sentinel_was_seen
        agent = agent_box["agent"]
        sid = next(iter(agent._sessions))
        sentinel_was_seen = agent._inflight.get(sid) is _SPAWNING
        # Fire cancel from a worker thread (matches production).
        cancel_returned = await asyncio.to_thread(agent.cancel, sid)
        agent_box["cancel_returned"] = cancel_returned
        # Now actually spawn the child. Use a long-sleep so it would
        # hang if the post-spawn flag check failed.
        return await real_exec(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_exec)

    class _StreamSleepyBackend:
        name = "stream_sleepy"

        def send(self, session, prompt, run_argv):
            return run_argv(["sh", "-c", "exec sleep 60"], "")

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            del run_argv
            async for chunk in run_argv_stream(
                ["sh", "-c", "exec sleep 60"], "",
            ):
                yield chunk

    agent = DeveloperAgent(
        backends={"stream_sleepy": _StreamSleepyBackend()},
        default_backend="stream_sleepy",
        timeout=30.0,
        data_dir=tmp_path,
    )
    agent_box["agent"] = agent
    sid = agent.new_session()

    raised: dict = {}
    try:
        async for chunk in agent.send_stream(sid, "x"):
            raised["chunks_seen"] = raised.get("chunks_seen", 0) + 1
    except BackendCancelledError as e:
        raised["err"] = e

    assert sentinel_was_seen, (
        "cancel() during create_subprocess_exec should have observed "
        "the _SPAWNING sentinel"
    )
    assert agent_box["cancel_returned"] is True, (
        "cancel() landing on the sentinel must return True"
    )
    assert "err" in raised, (
        f"streaming should raise BackendCancelledError after spawn-"
        f"window cancel, not run to completion. raised={raised!r}"
    )
    assert raised["err"].session_id == sid
    assert sid not in agent._inflight
    assert sid not in agent._cancelled


def test_spawn_failure_after_eager_cancel_surfaces_cancelled(monkeypatch):
    """When cancel() set the eager flag DURING spawn AND the spawn
    then raises (e.g., FileNotFoundError), the user's cancel intent
    takes precedence: `BackendCancelledError` raises instead of the
    underlying spawn error. Keeps the executor's CANCELED-on-the-
    wire consistent (the alternative would surface FAILED + CANCELED
    for one cancelled task).

    Cleanup invariant still holds: both `_inflight` and `_cancelled`
    are dropped so a stale flag can't poison the next turn.
    """
    from src.agents.developer import _SPAWNING

    agent_box: dict = {}

    class _CancelThenRaisePopen:
        def __init__(self, *args, **kwargs):
            agent = agent_box["agent"]
            sid = next(iter(agent._sessions))
            assert agent._inflight.get(sid) is _SPAWNING
            agent.cancel(sid)  # sets _cancelled[sid] = True
            # Simulate a spawn failure — `_run` should swallow the
            # FNF and surface as cancelled because the user already
            # pressed cancel.
            raise FileNotFoundError("[Errno 2] not found")

    monkeypatch.setattr(subprocess, "Popen", _CancelThenRaisePopen)
    agent = DeveloperAgent()
    agent_box["agent"] = agent
    sid = agent.new_session()

    with pytest.raises(BackendCancelledError) as exc_info:
        agent.send(sid, "x")
    assert exc_info.value.session_id == sid
    # No phantom Popen registered, no stale flag.
    assert sid not in agent._inflight
    assert sid not in agent._cancelled

    # Sanity: a follow-up turn under a fresh fake Popen runs cleanly
    # — the cancelled-during-failed-spawn surface didn't leave any
    # stale state behind.
    captured_calls = []

    class _NormalPopen:
        returncode = 0

        def __init__(self, *args, **kwargs):
            captured_calls.append(args[0] if args else None)

        def communicate(self, input=None, timeout=None):
            return "ok", ""

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _NormalPopen)
    out = agent.send(sid, "follow-up")
    assert out == "ok"


def test_spawn_failure_without_cancel_still_propagates(monkeypatch):
    """Spawn failure WITHOUT a concurrent cancel still surfaces the
    underlying error (FileNotFoundError, OSError, ...). Pins the
    other half of the cancel-takes-precedence contract: only the
    cancel-WAS-pressed case rewrites the exception."""
    def boom(*args, **kwargs):
        raise FileNotFoundError("[Errno 2] not found")

    monkeypatch.setattr(subprocess, "Popen", boom)
    agent = DeveloperAgent()
    sid = agent.new_session()

    with pytest.raises(FileNotFoundError):
        agent.send(sid, "x")
    assert sid not in agent._inflight
    assert sid not in agent._cancelled
