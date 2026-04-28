"""Tests for the Developer subprocess sandbox abstraction.

Covers the protocol, the two impls (Null + SandboxExec), the env-var
factory, and the DeveloperAgent integration that wraps argv before
subprocess.run.
"""

import platform
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from src.agents.developer import DeveloperAgent
from src.runtime.sandbox import (
    NETWORK_DENY_PROFILE,
    NullSandbox,
    Sandbox,
    SandboxExecBackend,
    make_developer_sandbox,
)


# ── NullSandbox: identity ───────────────────────────────────────────────────


def test_null_sandbox_returns_argv_unchanged():
    sb = NullSandbox()
    argv = ["claude", "-p", "--session-id", "abc"]
    assert sb.wrap_argv(argv) == argv
    # Defensive copy: caller mutating its argv shouldn't affect the
    # returned list (or vice versa).
    out = sb.wrap_argv(argv)
    out.append("--mutated")
    assert "--mutated" not in argv


def test_null_sandbox_name_is_none():
    assert NullSandbox().name == "none"


# ── SandboxExecBackend: argv shape ──────────────────────────────────────────


def test_sandbox_exec_prepends_runner():
    sb = SandboxExecBackend()
    argv = ["claude", "-p", "--session-id", "abc"]
    out = sb.wrap_argv(argv)
    assert out[0] == "sandbox-exec"
    assert out[1] == "-p"
    assert out[2] == NETWORK_DENY_PROFILE
    assert out[3:] == argv


def test_sandbox_exec_uses_default_network_deny_profile():
    sb = SandboxExecBackend()
    assert sb.profile == NETWORK_DENY_PROFILE
    assert "deny network" in NETWORK_DENY_PROFILE


def test_sandbox_exec_accepts_custom_profile():
    custom = "(version 1) (deny default) (allow process-fork)"
    sb = SandboxExecBackend(profile=custom)
    argv = ["echo", "hi"]
    out = sb.wrap_argv(argv)
    assert out == ["sandbox-exec", "-p", custom, "echo", "hi"]


def test_sandbox_exec_name():
    assert SandboxExecBackend().name == "sandbox-exec"


# ── Factory ─────────────────────────────────────────────────────────────────


def test_factory_default_is_null(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    assert isinstance(make_developer_sandbox(), NullSandbox)


def test_factory_explicit_none(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    assert isinstance(make_developer_sandbox("none"), NullSandbox)
    assert isinstance(make_developer_sandbox(""), NullSandbox)


def test_factory_explicit_sandbox_exec_on_macos():
    sb = make_developer_sandbox("sandbox-exec", is_macos=True)
    assert isinstance(sb, SandboxExecBackend)


def test_factory_sandbox_exec_falls_back_on_non_macos(capsys):
    sb = make_developer_sandbox("sandbox-exec", is_macos=False)
    assert isinstance(sb, NullSandbox)
    err = capsys.readouterr().err
    assert "macOS-only" in err or "macos-only" in err.lower()


def test_factory_unknown_value_falls_back_with_warning(capsys):
    sb = make_developer_sandbox("does-not-exist")
    assert isinstance(sb, NullSandbox)
    assert "Unknown" in capsys.readouterr().err


def test_factory_reads_env_var(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "sandbox-exec")
    sb = make_developer_sandbox(is_macos=True)
    assert isinstance(sb, SandboxExecBackend)


def test_factory_explicit_arg_overrides_env(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "sandbox-exec")
    sb = make_developer_sandbox("none", is_macos=True)
    assert isinstance(sb, NullSandbox)


def test_factory_case_insensitive(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    assert isinstance(
        make_developer_sandbox("SANDBOX-EXEC", is_macos=True),
        SandboxExecBackend,
    )


# ── DeveloperAgent integration ──────────────────────────────────────────────


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.run and record the actual argv that subprocess
    received — i.e. after sandbox wrapping."""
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


def test_default_agent_uses_null_sandbox(captured):
    """Default DeveloperAgent constructor → NullSandbox → argv unchanged
    in subprocess.run. Back-compat with everything pre-#sandbox PR."""
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    assert argv[0] == "claude"
    assert "sandbox-exec" not in argv


def test_agent_with_sandbox_exec_wraps_subprocess_argv(captured):
    """When constructed with SandboxExecBackend, the argv that reaches
    subprocess.run must start with sandbox-exec + the profile."""
    agent = DeveloperAgent(sandbox=SandboxExecBackend())
    sid = agent.new_session()
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    assert argv[0] == "sandbox-exec"
    assert argv[1] == "-p"
    assert "deny network" in argv[2]
    # The original CLI argv is preserved verbatim after the wrapper.
    assert "claude" in argv
    claude_idx = argv.index("claude")
    assert argv[claude_idx + 1] == "-p"  # the CLI's -p, not sandbox-exec's


def test_error_messages_report_cli_binary_not_sandbox_wrapper(monkeypatch):
    """A non-zero exit from inside the sandbox should surface as a
    BackendCalledProcessError naming the CLI binary, not 'sandbox-exec'.
    Makes log triage sane."""
    from src.agents.developer import BackendCalledProcessError

    def boom(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=2, cmd=cmd, output="", stderr="oops"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    agent = DeveloperAgent(sandbox=SandboxExecBackend())
    sid = agent.new_session()
    with pytest.raises(BackendCalledProcessError) as exc_info:
        agent.send(sid, "hi")
    assert exc_info.value.binary == "claude", \
        "should report inner CLI, not sandbox-exec wrapper"


def test_agent_repr_includes_sandbox_name():
    agent = DeveloperAgent()
    assert "sandbox=none" in repr(agent)
    agent2 = DeveloperAgent(sandbox=SandboxExecBackend())
    assert "sandbox=sandbox-exec" in repr(agent2)


def test_null_sandbox_satisfies_protocol():
    """Structural typing check — NullSandbox should be usable wherever
    a Sandbox is expected."""
    sb: Sandbox = NullSandbox()
    assert sb.wrap_argv(["x"]) == ["x"]


def test_sandbox_exec_satisfies_protocol():
    sb: Sandbox = SandboxExecBackend()
    assert sb.wrap_argv(["x"])[0] == "sandbox-exec"


# ── real-binary integration: actually blocks network ────────────────────────


@pytest.mark.skipif(
    platform.system() != "Darwin" or shutil.which("sandbox-exec") is None,
    reason="real sandbox-exec is macOS-only",
)
def test_sandbox_exec_real_binary_actually_blocks_network():
    """End-to-end against the real sandbox-exec binary: under the
    default network-deny profile, curl must fail to reach example.com.

    This is the regression-anchor for the empirical claim in the
    PR description. If Apple changes the profile syntax, or if we
    typo `network*` to `networks*`, or if the profile gets mangled
    in argv, this test fails — the mocked tests would not.
    """
    sb = SandboxExecBackend()
    argv = sb.wrap_argv([
        "/usr/bin/curl",
        "-s",
        "--max-time", "3",
        "-o", "/dev/null",
        "-w", "%{http_code}",
        "https://example.com",
    ])
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=10
    )
    # Curl returns exit 6 ("Couldn't resolve host") under the deny —
    # but accept any non-zero exit so we don't break on a curl-version
    # quirk. The HTTP code field must be 000 (no response received).
    assert result.returncode != 0, (
        f"network should have been blocked; got rc={result.returncode}, "
        f"stdout={result.stdout!r}"
    )
    assert result.stdout.strip() == "000", (
        f"expected http_code=000 (no response); got {result.stdout!r}"
    )
