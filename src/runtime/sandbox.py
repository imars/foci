# src/runtime/sandbox.py
"""OS-level isolation wrappers for Developer subprocess invocations.

Background: the CLI-level deny list (`--disallowedTools "Bash(curl:*)"`)
is a sieve. Patterns can be bypassed by calling the same binary via a
different path (`Bash(/usr/bin/curl ...)`) or by routing the same
syscall through a different tool entirely (`Bash(python -c "import
urllib...")`). The deny list is best-effort labeling; this module is
the actual enforcement layer.

Sandboxes wrap a subprocess argv with a real OS isolation primitive.
Right now the highest-value protection is **network egress denial** —
that's what this module ships in v1. Filesystem restriction (bind cwd,
hide $HOME outside `~/.claude/projects/`) is a follow-up because
authoring a profile that lets Claude Code actually do its job needs
empirical iteration.

Public surface:
    sb = make_developer_sandbox()       # respects FOCI_DEVELOPER_SANDBOX
    wrapped = sb.wrap_argv(argv, cwd)   # returns argv prefixed with the
                                        # sandbox runner, or the input
                                        # unchanged for NullSandbox.

Env-var contract:
    FOCI_DEVELOPER_SANDBOX unset, "", or "none"   →  NullSandbox
    FOCI_DEVELOPER_SANDBOX = "sandbox-exec"        →  SandboxExecBackend
                                                       (macOS only;
                                                        falls back to
                                                        Null + warning
                                                        on other OSes)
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


class SandboxExecBackend:
    """Wraps argv with `sandbox-exec -p '<profile>' --` (macOS only).

    sandbox-exec is built into macOS. Apple deprecated the public API
    a decade ago but the binary still ships and the profile language
    still works. If/when Apple actually removes it, we'll need to
    pivot — but that's a problem for future-us.

    The default profile blocks **network egress only**. Filesystem
    restriction is a future iteration; the goal here is to ship the
    abstraction with the highest-value protection working, not to
    block every conceivable attack at v1.
    """

    name: str = "sandbox-exec"

    def __init__(self, profile: str = NETWORK_DENY_PROFILE) -> None:
        self.profile = profile

    def wrap_argv(
        self, argv: List[str], cwd: Optional[str] = None
    ) -> List[str]:
        return ["sandbox-exec", "-p", self.profile, *argv]

    def __repr__(self) -> str:
        return f"<SandboxExecBackend profile_len={len(self.profile)}>"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


_ENV_VAR = "FOCI_DEVELOPER_SANDBOX"


def make_developer_sandbox(
    selection: Optional[str] = None,
    *,
    is_macos: Optional[bool] = None,
) -> Sandbox:
    """Pick a sandbox impl based on caller selection or env var.

    Selection order:
    1. Explicit `selection` argument (used in tests).
    2. `FOCI_DEVELOPER_SANDBOX` env var.
    3. Default → NullSandbox.

    Recognized values: "none" / "" → NullSandbox; "sandbox-exec" →
    SandboxExecBackend on macOS, falls back to NullSandbox elsewhere
    with a warning. Unknown values fall back to NullSandbox with a
    warning.

    `is_macos` is injectable for tests; defaults to runtime detection.
    """
    if selection is None:
        selection = os.environ.get(_ENV_VAR, "")
    selection = (selection or "").strip().lower()

    if selection in ("", "none"):
        return NullSandbox()

    if selection == "sandbox-exec":
        mac = is_macos if is_macos is not None else platform.system() == "Darwin"
        if not mac:
            print(
                f"⚠️ {_ENV_VAR}=sandbox-exec is macOS-only; "
                f"falling back to NullSandbox on {platform.system()}",
                file=sys.stderr,
            )
            return NullSandbox()
        return SandboxExecBackend()

    print(
        f"⚠️ Unknown {_ENV_VAR} value {selection!r}; "
        f"falling back to NullSandbox",
        file=sys.stderr,
    )
    return NullSandbox()
