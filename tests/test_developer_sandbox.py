"""Tests for the Developer subprocess sandbox abstraction.

Covers the protocol, the two impls (Null + SandboxExec), the env-var
factory, and the DeveloperAgent integration that wraps argv before
subprocess.run.
"""

import os
import platform
import shutil
import subprocess

import pytest

from src.agents.developer import DeveloperAgent
from src.runtime.sandbox import (
    NETWORK_DENY_PROFILE,
    STRICT_PROFILE,
    NullSandbox,
    Sandbox,
    SandboxExecBackend,
    UnshareSandbox,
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
    sb = make_developer_sandbox("sandbox-exec", system="Darwin")
    assert isinstance(sb, SandboxExecBackend)


def test_factory_sandbox_exec_falls_back_on_non_macos(capsys):
    sb = make_developer_sandbox("sandbox-exec", system="Linux")
    assert isinstance(sb, NullSandbox)
    err = capsys.readouterr().err
    assert "macOS-only" in err or "macos-only" in err.lower()


def test_factory_unknown_value_falls_back_with_warning(capsys):
    sb = make_developer_sandbox("does-not-exist")
    assert isinstance(sb, NullSandbox)
    assert "Unknown" in capsys.readouterr().err


def test_factory_reads_env_var(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "sandbox-exec")
    sb = make_developer_sandbox(system="Darwin")
    assert isinstance(sb, SandboxExecBackend)


def test_factory_explicit_arg_overrides_env(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "sandbox-exec")
    sb = make_developer_sandbox("none", system="Darwin")
    assert isinstance(sb, NullSandbox)


def test_factory_case_insensitive(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    assert isinstance(
        make_developer_sandbox("SANDBOX-EXEC", system="Darwin"),
        SandboxExecBackend,
    )


# ── DeveloperAgent integration ──────────────────────────────────────────────


@pytest.fixture
def captured(monkeypatch):
    """Patch subprocess.Popen and record the actual argv that subprocess
    received — i.e. after sandbox wrapping. Mocks `Popen` (not
    `subprocess.run`) because `_run` switched to explicit Popen for
    cancellation support."""
    calls = []

    def fake_popen(cmd, *args, **kwargs):
        record = {"argv": list(cmd), "stdin": None}
        calls.append(record)

        class _FakePopen:
            returncode = 0

            def communicate(self, input=None, timeout=None):
                record["stdin"] = input
                return f"reply#{len(calls)}", ""

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 0

        return _FakePopen()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return calls


def test_default_agent_uses_null_sandbox(captured):
    """Default DeveloperAgent constructor → NullSandbox → argv unchanged
    when handed to the subprocess. Back-compat with everything
    pre-#sandbox PR."""
    agent = DeveloperAgent()
    sid = agent.new_session()
    agent.send(sid, "hi")
    argv = captured[0]["argv"]
    assert argv[0] == "claude"
    assert "sandbox-exec" not in argv


def test_agent_with_sandbox_exec_wraps_subprocess_argv(captured):
    """When constructed with SandboxExecBackend, the argv that reaches
    the subprocess must start with sandbox-exec + the profile."""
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

    class _BoomPopen:
        returncode = 2

        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, input=None, timeout=None):
            return "", "oops"

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 2

    monkeypatch.setattr(subprocess, "Popen", _BoomPopen)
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


# ── Strict profile: argv shape + level selection (mocked) ──────────────────


def test_strict_profile_constant_has_required_pieces():
    """The strict profile string must contain the three load-bearing
    fragments (deny default writes, allow CWD-param writes, deny
    network). A careless edit that drops one of these silently
    weakens the sandbox; pinning the substrings here makes that
    edit fail loudly."""
    assert "deny file-write*" in STRICT_PROFILE
    assert '(allow file-write* (subpath (param "CWD")))' in STRICT_PROFILE
    assert "deny network*" in STRICT_PROFILE


def test_sandbox_exec_default_level_is_network():
    """Backward compatibility: every existing call to
    `SandboxExecBackend()` without args still gets the network-deny
    profile. A future breaking refactor that flips the default to
    strict would silently change the profile and break callers
    that haven't opted in."""
    sb = SandboxExecBackend()
    assert sb.level == "network"
    assert sb.profile == NETWORK_DENY_PROFILE


def test_sandbox_exec_level_strict_uses_strict_profile():
    sb = SandboxExecBackend(level="strict")
    assert sb.level == "strict"
    assert sb.profile == STRICT_PROFILE


def test_sandbox_exec_unknown_level_raises():
    """A typo'd level should fail loudly at construction, not silently
    fall back to network — fail-loud > fail-quiet for security
    primitives."""
    with pytest.raises(ValueError, match="unknown sandbox level"):
        SandboxExecBackend(level="paranoid")


def test_sandbox_exec_custom_profile_overrides_level():
    """Tests / advanced callers can pass their own profile string;
    `level` is preserved for repr but the profile takes priority and
    no CWD param injection happens."""
    custom = "(version 1) (allow default)"
    sb = SandboxExecBackend(level="strict", profile=custom)
    out = sb.wrap_argv(["echo", "hi"])
    # Custom profiles don't get the -D CWD=… prefix even when
    # level="strict" was requested — the caller owns the entire profile.
    assert "-D" not in out
    assert out == ["sandbox-exec", "-p", custom, "echo", "hi"]


def test_strict_argv_includes_cwd_param_using_realpath(tmp_path):
    """The strict backend must inject `-D CWD=<realpath>` before
    `-p`. realpath is critical: macOS's `/tmp` is a symlink to
    `/private/tmp`, and sandbox-exec treats them as different paths
    — without realpath, a cwd of `/tmp/foo` makes writes under that
    cwd silently denied."""
    sb = SandboxExecBackend(level="strict")
    cwd = str(tmp_path)
    argv = sb.wrap_argv(["claude", "-p"], cwd=cwd)

    assert argv[0] == "sandbox-exec"
    assert argv[1] == "-D"
    assert argv[2] == f"CWD={os.path.realpath(cwd)}"
    assert argv[3] == "-p"
    assert argv[4] == STRICT_PROFILE
    assert argv[5:] == ["claude", "-p"]


def test_strict_argv_resolves_tmp_symlink_to_private_tmp():
    """Symlink resolution check on the actual /tmp path, since macOS
    /tmp is the most common symlink case."""
    sb = SandboxExecBackend(level="strict")
    argv = sb.wrap_argv(["echo"], cwd="/tmp")
    cwd_arg = argv[2]
    # On macOS /tmp resolves to /private/tmp; on other systems
    # realpath may return /tmp unchanged. Either is fine — the point
    # is realpath() ran, not the specific value.
    if platform.system() == "Darwin":
        assert cwd_arg == "CWD=/private/tmp"


def test_strict_argv_falls_back_to_getcwd_when_cwd_omitted(monkeypatch, tmp_path):
    """If wrap_argv is called without cwd (caller didn't bother),
    use the process's own cwd — same default subprocess.run uses."""
    monkeypatch.chdir(tmp_path)
    sb = SandboxExecBackend(level="strict")
    argv = sb.wrap_argv(["echo"])
    assert argv[2] == f"CWD={os.path.realpath(str(tmp_path))}"


def test_network_level_does_not_emit_cwd_param():
    """The network-deny profile doesn't reference (param "CWD"), so
    injecting it is just noise. Pinning that argv stays minimal so a
    diff that accidentally adds CWD to network is caught."""
    sb = SandboxExecBackend(level="network")
    argv = sb.wrap_argv(["echo", "hi"], cwd="/tmp/whatever")
    assert "-D" not in argv
    assert argv == ["sandbox-exec", "-p", NETWORK_DENY_PROFILE, "echo", "hi"]


def test_repr_includes_level():
    sb = SandboxExecBackend(level="strict")
    assert "level='strict'" in repr(sb)


# ── Strict profile: factory routing ────────────────────────────────────────


def test_factory_explicit_sandbox_exec_strict_on_macos():
    sb = make_developer_sandbox("sandbox-exec-strict", system="Darwin")
    assert isinstance(sb, SandboxExecBackend)
    assert sb.level == "strict"


def test_factory_sandbox_exec_strict_falls_back_on_non_macos(capsys):
    sb = make_developer_sandbox("sandbox-exec-strict", system="Linux")
    assert isinstance(sb, NullSandbox)
    err = capsys.readouterr().err
    assert "sandbox-exec-strict" in err
    assert "macOS-only" in err or "macos-only" in err.lower()


def test_factory_env_var_sandbox_exec_strict(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "sandbox-exec-strict")
    sb = make_developer_sandbox(system="Darwin")
    assert isinstance(sb, SandboxExecBackend)
    assert sb.level == "strict"


def test_factory_case_insensitive_strict(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    sb = make_developer_sandbox("SANDBOX-EXEC-STRICT", system="Darwin")
    assert isinstance(sb, SandboxExecBackend)
    assert sb.level == "strict"


# ── Strict profile: real-binary integration ────────────────────────────────


_MACOS_SANDBOX_AVAILABLE = (
    platform.system() == "Darwin" and shutil.which("sandbox-exec") is not None
)


@pytest.mark.skipif(
    not _MACOS_SANDBOX_AVAILABLE,
    reason="real sandbox-exec is macOS-only",
)
def test_strict_real_binary_allows_writes_inside_cwd(tmp_path):
    """End-to-end: under the strict profile, a write into a file
    under cwd succeeds. This is the most basic operation Claude Code
    does (creating files in the worktree) and must work."""
    sb = SandboxExecBackend(level="strict")
    target = tmp_path / "inside.txt"
    argv = sb.wrap_argv(
        ["/bin/sh", "-c", f"echo hi > {target}"],
        cwd=str(tmp_path),
    )
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, (
        f"write inside cwd should succeed; "
        f"rc={result.returncode}, stderr={result.stderr!r}"
    )
    assert target.read_text().strip() == "hi"


@pytest.mark.skipif(
    not _MACOS_SANDBOX_AVAILABLE,
    reason="real sandbox-exec is macOS-only",
)
def test_strict_real_binary_blocks_writes_outside_cwd(tmp_path):
    """End-to-end: a write to a path outside cwd is refused. This is
    the load-bearing FS guarantee of the strict profile — without
    it, a misbehaving Claude could rm -rf $HOME from inside the
    sandbox."""
    sb = SandboxExecBackend(level="strict")
    # Pick a parallel tmp dir that's outside `cwd` — sibling under the
    # same parent works.
    outside = tmp_path.parent / f"outside-{tmp_path.name}.txt"
    if outside.exists():
        outside.unlink()
    argv = sb.wrap_argv(
        ["/bin/sh", "-c", f"echo escaped > {outside}"],
        cwd=str(tmp_path),
    )
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0, (
        f"write outside cwd should be refused; "
        f"rc={result.returncode}, stderr={result.stderr!r}"
    )
    assert not outside.exists(), (
        f"refused write should not have created the file; "
        f"contents={outside.read_text()!r}"
    )


@pytest.mark.skipif(
    not _MACOS_SANDBOX_AVAILABLE,
    reason="real sandbox-exec is macOS-only",
)
def test_strict_real_binary_blocks_network(tmp_path):
    """The strict profile must still deny network — the FS additions
    don't drop the network rule."""
    sb = SandboxExecBackend(level="strict")
    argv = sb.wrap_argv(
        [
            "/usr/bin/curl",
            "-s", "--max-time", "3",
            "-o", "/dev/null",
            "-w", "%{http_code}",
            "https://example.com",
        ],
        cwd=str(tmp_path),
    )
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert result.stdout.strip() == "000"


@pytest.mark.skipif(
    not _MACOS_SANDBOX_AVAILABLE,
    reason="real sandbox-exec is macOS-only",
)
def test_strict_real_binary_allows_system_reads(tmp_path):
    """Reads are unrestricted — the strict profile keeps `allow
    default` for non-write ops so system libs / dotfiles / Claude
    Code's session store remain readable."""
    sb = SandboxExecBackend(level="strict")
    argv = sb.wrap_argv(
        ["/bin/cat", "/usr/share/dict/words"],
        cwd=str(tmp_path),
    )
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    # /usr/share/dict/words starts with "A" then lowercase entries.
    assert result.stdout.startswith("A\n")


@pytest.mark.skipif(
    not _MACOS_SANDBOX_AVAILABLE or shutil.which("claude") is None,
    reason="needs real sandbox-exec + real claude on PATH",
)
def test_strict_real_binary_claude_version_does_not_hang(tmp_path):
    """`claude --version` is a fast no-network introspection command —
    the simplest probe that Claude Code's binary boots cleanly under
    the strict profile. If the sandbox starves a path Claude needs at
    init, this hangs or crashes; we cap with a short subprocess
    timeout so a failure surfaces as a TimeoutExpired rather than
    blocking the whole test run.

    If a future Claude Code release reads paths the profile doesn't
    allow at boot (e.g. an npm cache outside ~/.claude), this test
    fails first and gives a clear signal to widen the read allowance.
    """
    sb = SandboxExecBackend(level="strict")
    argv = sb.wrap_argv(
        [shutil.which("claude"), "--version"],
        cwd=str(tmp_path),
    )
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, (
        f"claude --version should boot under strict profile; "
        f"rc={result.returncode}, stderr={result.stderr!r}"
    )
    # Output is "<version> (Claude Code)" — pin a substring rather
    # than the version itself so this doesn't break on every release.
    assert "Claude Code" in result.stdout or "claude" in result.stdout.lower()


# ── UnshareSandbox: argv shape (mocked) ────────────────────────────────────


def test_unshare_sandbox_name():
    assert UnshareSandbox().name == "unshare"


def test_unshare_sandbox_prepends_runner():
    """Argv is wrapped with `unshare --net <argv>` exactly. Pinning
    the argv shape so a future refactor that adds extra flags
    (e.g. --user, --pid) requires intentional test updates."""
    sb = UnshareSandbox()
    argv = ["claude", "-p", "--session-id", "abc"]
    out = sb.wrap_argv(argv)
    assert out == ["unshare", "--net", "claude", "-p", "--session-id", "abc"]


def test_unshare_sandbox_ignores_cwd():
    """unshare doesn't take a cwd parameter — the namespace primitive
    is purely network. cwd is informational only; passing one must
    not change argv."""
    sb = UnshareSandbox()
    out_no_cwd = sb.wrap_argv(["echo", "hi"])
    out_with_cwd = sb.wrap_argv(["echo", "hi"], cwd="/tmp/anywhere")
    assert out_no_cwd == out_with_cwd


def test_unshare_sandbox_defensive_copy():
    """Caller mutating its argv shouldn't affect the returned list,
    and vice versa — same contract NullSandbox enforces."""
    sb = UnshareSandbox()
    argv = ["claude", "-p"]
    out = sb.wrap_argv(argv)
    out.append("--mutated")
    assert "--mutated" not in argv


def test_unshare_sandbox_repr():
    assert repr(UnshareSandbox()) == "<UnshareSandbox>"


def test_unshare_sandbox_satisfies_protocol():
    sb: Sandbox = UnshareSandbox()
    assert sb.wrap_argv(["x"])[0] == "unshare"


# ── UnshareSandbox: factory selection (mocked) ────────────────────────────


def test_factory_explicit_unshare_on_linux():
    sb = make_developer_sandbox("unshare", system="Linux")
    assert isinstance(sb, UnshareSandbox)


def test_factory_unshare_falls_back_on_non_linux(capsys):
    """Symmetric with the sandbox-exec / Darwin fallback. macOS users
    who set the wrong env var get a clear warning, not a silent
    NullSandbox."""
    sb = make_developer_sandbox("unshare", system="Darwin")
    assert isinstance(sb, NullSandbox)
    err = capsys.readouterr().err
    assert "unshare" in err
    assert "Linux-only" in err or "linux-only" in err.lower()


def test_factory_unshare_falls_back_on_windows(capsys):
    """Defense in depth: anything that isn't 'Linux' falls back. The
    factory shouldn't try to second-guess what other Unix-likes do or
    don't have unshare — Linux is the only platform we've verified."""
    sb = make_developer_sandbox("unshare", system="Windows")
    assert isinstance(sb, NullSandbox)
    err = capsys.readouterr().err
    assert "Linux-only" in err or "linux-only" in err.lower()


def test_factory_env_var_unshare(monkeypatch):
    monkeypatch.setenv("FOCI_DEVELOPER_SANDBOX", "unshare")
    sb = make_developer_sandbox(system="Linux")
    assert isinstance(sb, UnshareSandbox)


def test_factory_case_insensitive_unshare(monkeypatch):
    monkeypatch.delenv("FOCI_DEVELOPER_SANDBOX", raising=False)
    sb = make_developer_sandbox("UNSHARE", system="Linux")
    assert isinstance(sb, UnshareSandbox)


# ── Cross-platform parity ─────────────────────────────────────────────────


def test_factory_cross_platform_parity_sandbox_exec_only_on_darwin():
    """sandbox-exec is macOS-only; any non-Darwin system gets the
    fallback. Pin the boundary so a future 'maybe Linux has its own
    sandbox-exec' refactor breaks loudly."""
    for sys_name in ("Linux", "FreeBSD", "Windows"):
        sb = make_developer_sandbox(
            "sandbox-exec", system=sys_name,
        )
        assert isinstance(sb, NullSandbox), (
            f"sandbox-exec must NOT be selected on {sys_name}"
        )


def test_factory_cross_platform_parity_unshare_only_on_linux():
    """And the symmetric pin: unshare is Linux-only."""
    for sys_name in ("Darwin", "FreeBSD", "Windows"):
        sb = make_developer_sandbox(
            "unshare", system=sys_name,
        )
        assert isinstance(sb, NullSandbox), (
            f"unshare must NOT be selected on {sys_name}"
        )


# ── UnshareSandbox: real-binary integration ────────────────────────────────


def _unshare_works_for_current_user() -> bool:
    """Probe whether `unshare --net /bin/true` actually runs as the
    current user. On most distros this requires CAP_SYS_ADMIN (i.e.
    root) or a kernel built with unprivileged-userns; a plain
    user-mode account on a vanilla server hits EPERM. We probe rather
    than assume so the integration test self-skips on environments
    where the privilege isn't available — including macOS, where
    `unshare` doesn't exist at all and the binary lookup fails."""
    if shutil.which("unshare") is None:
        return False
    try:
        result = subprocess.run(
            ["unshare", "--net", "/bin/true"],
            capture_output=True, timeout=5,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


_UNSHARE_AVAILABLE = (
    platform.system() == "Linux" and _unshare_works_for_current_user()
)


@pytest.mark.skipif(
    not _UNSHARE_AVAILABLE,
    reason="real unshare --net needs Linux + sufficient privileges",
)
def test_unshare_real_binary_actually_blocks_network():
    """End-to-end against the real unshare binary: under the network
    namespace, curl must fail to reach example.com.

    Same regression-anchor pattern as the sandbox-exec network test
    on macOS. If the kernel changes the unshare contract, or the
    namespace setup goes wrong, this surfaces immediately. The
    mocked argv-shape tests would not."""
    sb = UnshareSandbox()
    argv = sb.wrap_argv([
        "/usr/bin/curl",
        "-s",
        "--max-time", "3",
        "-o", "/dev/null",
        "-w", "%{http_code}",
        "https://example.com",
    ])
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0, (
        f"network should have been blocked; got rc={result.returncode}, "
        f"stdout={result.stdout!r}"
    )
    # http_code=000 means no response received — same shape the
    # macOS test asserts. Some curl versions may print "000" or empty;
    # accept both.
    assert result.stdout.strip() in ("000", ""), (
        f"expected http_code=000 (no response); got {result.stdout!r}"
    )


@pytest.mark.skipif(
    not _UNSHARE_AVAILABLE,
    reason="real unshare --net needs Linux + sufficient privileges",
)
def test_unshare_real_binary_allows_non_network_commands():
    """A simple non-network command runs cleanly — pinning that
    unshare's namespace doesn't accidentally break basic exec.
    /bin/echo has no network deps; if it fails under unshare,
    something more fundamental is broken (PATH, namespace setup)."""
    sb = UnshareSandbox()
    argv = sb.wrap_argv(["/bin/echo", "hello-from-unshare"])
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, (
        f"non-network command failed under unshare; "
        f"rc={result.returncode}, stderr={result.stderr!r}"
    )
    assert "hello-from-unshare" in result.stdout
