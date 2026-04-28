# src/runtime/sandbox.py
"""OS-level isolation wrappers for Developer subprocess invocations.

Background: the CLI-level deny list (`--disallowedTools "Bash(curl:*)"`)
is a sieve. Patterns can be bypassed by calling the same binary via a
different path (`Bash(/usr/bin/curl ...)`) or by routing the same
syscall through a different tool entirely (`Bash(python -c "import
urllib...")`). The deny list is best-effort labeling; this module is
the actual enforcement layer.

Sandboxes wrap a subprocess argv with a real OS isolation primitive.

Public surface:
    sb = make_developer_sandbox()       # respects FOCI_DEVELOPER_SANDBOX
    wrapped = sb.wrap_argv(argv, cwd)   # returns argv prefixed with the
                                        # sandbox runner, or the input
                                        # unchanged for NullSandbox.

Env-var contract:
    FOCI_DEVELOPER_SANDBOX unset, "", or "none"   →  NullSandbox
    FOCI_DEVELOPER_SANDBOX = "sandbox-exec"        →  SandboxExecBackend
                                                       (level="network",
                                                        macOS only; falls
                                                        back to Null +
                                                        warning elsewhere)
    FOCI_DEVELOPER_SANDBOX = "sandbox-exec-strict" →  SandboxExecBackend
                                                       (level="strict")
    FOCI_DEVELOPER_SANDBOX = "unshare"              →  UnshareSandbox
                                                       (Linux only; falls
                                                        back to Null +
                                                        warning elsewhere)
"""

from __future__ import annotations

import os
import platform
import sys
from typing import List, Optional, Protocol


# ---------------------------------------------------------------------------
# Protocol + null impl
# ---------------------------------------------------------------------------


class Sandbox(Protocol):
    """A subprocess isolation wrapper.

    `wrap_argv` returns the argv that should actually be passed to
    `subprocess.run`. `NullSandbox.wrap_argv` is the identity; concrete
    impls prepend their runner (e.g. `sandbox-exec -p <profile> --`).

    `cwd` is informational — the sandbox runner inherits cwd from the
    parent process the way subprocess does. Some impls may use it to
    parameterize their profile (e.g. allow writes only under cwd).
    """

    name: str

    def wrap_argv(
        self, argv: List[str], cwd: Optional[str] = None
    ) -> List[str]: ...


class NullSandbox:
    """No-op sandbox. Returns argv unchanged. Default behavior."""

    name: str = "none"

    def wrap_argv(
        self, argv: List[str], cwd: Optional[str] = None
    ) -> List[str]:
        return list(argv)

    def __repr__(self) -> str:
        return "<NullSandbox>"


# ---------------------------------------------------------------------------
# macOS sandbox-exec
# ---------------------------------------------------------------------------


#: macOS sandbox-exec profile that denies all network operations and
#: leaves everything else permissive. Verified empirically: under this
#: profile, `curl https://example.com` exits 6 ("couldn't resolve host"),
#: while `echo hello` runs unaffected. See PR description for receipts.
NETWORK_DENY_PROFILE: str = "(version 1) (allow default) (deny network*)"


#: macOS sandbox-exec profile that denies network AND restricts
#: filesystem writes to the substituted CWD (passed via
#: `sandbox-exec -D CWD=<realpath>`). Reads stay permissive (`allow
#: default`) so Claude Code's session store under
#: `~/.claude/projects/`, dotfile config, and system libs remain
#: accessible.
#:
#: Profile shape: `allow default` opens everything, then `deny
#: file-write*` clamps writes, then `allow file-write* (subpath
#: (param "CWD"))` re-opens writes under the resolved cwd. Order
#: matters — sandbox-exec applies rules in declaration order.
#:
#: Verified empirically (see PR description): under this profile,
#: writes inside cwd succeed; writes outside cwd return EPERM;
#: `curl` exits 6; `claude --version` boots cleanly without hanging.
#:
#: The cwd value MUST be the resolved realpath, not the symlinked
#: form — sandbox-exec treats `/tmp/foo` and `/private/tmp/foo` as
#: distinct paths. SandboxExecBackend.wrap_argv handles the
#: resolution.
STRICT_PROFILE: str = (
    '(version 1) '
    '(allow default) '
    '(deny file-write*) '
    '(allow file-write* (subpath (param "CWD"))) '
    '(deny network*)'
)


_LEVELS: dict = {
    "network": NETWORK_DENY_PROFILE,
    "strict": STRICT_PROFILE,
}


class SandboxExecBackend:
    """Wraps argv with `sandbox-exec [-D CWD=…] -p '<profile>' --`
    (macOS only).

    sandbox-exec is built into macOS. Apple deprecated the public API
    a decade ago but the binary still ships and the profile language
    still works. If/when Apple actually removes it, we'll need to
    pivot — but that's a problem for future-us.

    Two built-in levels:
    - `network` (default): network egress denial only; everything else
      permissive. Lowest-friction option for "I just want to make sure
      this CLI can't curl out to the internet."
    - `strict`: network egress denial + filesystem writes confined to
      the resolved cwd. Reads stay permissive so Claude Code can read
      its session store, dotfiles, and system libs. The strongest
      default profile that doesn't break Claude Code at boot.

    Callers can also pass a fully custom profile string via
    `profile=`, in which case `level` is ignored. Used for tests and
    for any future profile that doesn't fit the built-in shapes.
    """

    name: str = "sandbox-exec"

    def __init__(
        self,
        level: str = "network",
        *,
        profile: Optional[str] = None,
    ) -> None:
        if profile is not None:
            # Custom-profile path — caller supplied the entire string.
            # level is preserved for repr/debug but doesn't drive
            # behavior, and we mark the backend as not requiring CWD
            # injection (the caller is responsible for that).
            self.profile = profile
            self.level = level
            self._needs_cwd_param = False
            return

        if level not in _LEVELS:
            raise ValueError(
                f"unknown sandbox level {level!r}; "
                f"expected one of {sorted(_LEVELS)} or pass profile=..."
            )
        self.profile = _LEVELS[level]
        self.level = level
        # Only the strict profile uses `(param "CWD")`. Plumbing
        # `-D CWD=…` even when the profile doesn't reference it is
        # harmless but adds noise; gate it on the level.
        self._needs_cwd_param = level == "strict"

    def wrap_argv(
        self, argv: List[str], cwd: Optional[str] = None
    ) -> List[str]:
        prefix: List[str] = ["sandbox-exec"]
        if self._needs_cwd_param:
            # Resolve the cwd to its realpath. macOS treats /tmp and
            # /private/tmp as distinct paths inside the sandbox even
            # though /tmp is a symlink — without realpath, writes
            # under cwd get blocked by the deny rule.
            resolved = os.path.realpath(cwd if cwd is not None else os.getcwd())
            prefix.extend(["-D", f"CWD={resolved}"])
        prefix.extend(["-p", self.profile])
        return [*prefix, *argv]

    def __repr__(self) -> str:
        return (
            f"<SandboxExecBackend level={self.level!r} "
            f"profile_len={len(self.profile)}>"
        )


# ---------------------------------------------------------------------------
# Linux unshare
# ---------------------------------------------------------------------------


class UnshareSandbox:
    """Wraps argv with `unshare --net <argv>` (Linux only).

    `unshare(1)` runs the child in a new network namespace where only
    the loopback interface exists (and it's down by default), so DNS
    resolution and external egress fail. Same threat-class as
    SandboxExecBackend's network-deny on macOS — different primitive,
    same effect: a misbehaving CLI in this subprocess can't curl out
    to the internet.

    Privilege note: bare `unshare --net` typically requires
    `CAP_SYS_ADMIN` (i.e. root on most distros). On systems where
    `unshare --net /bin/true` works as a normal user (because of
    user-namespace permission grants), this works as-is. On systems
    where it doesn't, the call raises `EPERM` and the wrapped
    subprocess exits non-zero with a clear unshare error — that's
    the right failure mode (loud, not silent fall-through to no
    sandbox).

    The integration test in this module uses a probe-then-skip
    pattern so it auto-skips on environments that lack the privilege.
    Operators wiring this in production are expected to have either
    root access or a configured user-ns environment.

    Filesystem restriction is not part of this backend; for that on
    Linux the right primitive is bubblewrap or a pivoted mount
    namespace, which is a meatier follow-up. v1 ships network-deny
    parity with the macOS network-deny profile.
    """

    name: str = "unshare"

    def wrap_argv(
        self, argv: List[str], cwd: Optional[str] = None
    ) -> List[str]:
        return ["unshare", "--net", *argv]

    def __repr__(self) -> str:
        return "<UnshareSandbox>"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


_ENV_VAR = "FOCI_DEVELOPER_SANDBOX"


def make_developer_sandbox(
    selection: Optional[str] = None,
    *,
    system: Optional[str] = None,
) -> Sandbox:
    """Pick a sandbox impl based on caller selection or env var.

    Selection order:
    1. Explicit `selection` argument (used in tests).
    2. `FOCI_DEVELOPER_SANDBOX` env var.
    3. Default → NullSandbox.

    Recognized values:
    - `""` / `"none"` → NullSandbox.
    - `"sandbox-exec"` → SandboxExecBackend(level="network") on macOS,
      else NullSandbox + warning.
    - `"sandbox-exec-strict"` → SandboxExecBackend(level="strict") on
      macOS, else NullSandbox + warning.
    - `"unshare"` → UnshareSandbox on Linux, else NullSandbox + warning.

    Unknown values fall back to NullSandbox with a warning.

    `system` is injectable for tests; takes the `platform.system()`
    return value (e.g. "Darwin", "Linux"). Defaults to runtime
    detection.
    """
    if selection is None:
        selection = os.environ.get(_ENV_VAR, "")
    selection = (selection or "").strip().lower()

    if selection in ("", "none"):
        return NullSandbox()

    detected_system = system if system is not None else platform.system()

    if selection in ("sandbox-exec", "sandbox-exec-strict"):
        level = "strict" if selection == "sandbox-exec-strict" else "network"
        if detected_system != "Darwin":
            print(
                f"⚠️ {_ENV_VAR}={selection} is macOS-only; "
                f"falling back to NullSandbox on {detected_system}",
                file=sys.stderr,
            )
            return NullSandbox()
        return SandboxExecBackend(level=level)

    if selection == "unshare":
        if detected_system != "Linux":
            print(
                f"⚠️ {_ENV_VAR}=unshare is Linux-only; "
                f"falling back to NullSandbox on {detected_system}",
                file=sys.stderr,
            )
            return NullSandbox()
        return UnshareSandbox()

    print(
        f"⚠️ Unknown {_ENV_VAR} value {selection!r}; "
        f"falling back to NullSandbox",
        file=sys.stderr,
    )
    return NullSandbox()
