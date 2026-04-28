# src/runtime/developer_policy.py
"""Default permission/sandbox policy for the Developer agent when
dispatched by PARuntime.

Centralized so the policy is easy to find, audit, and adjust without
hunting through pa_runtime.py. Per-task overrides remain possible by
passing kwargs to `find_or_new` / `invoke` directly; this module ships
only the defaults that `developer_node` applies when no override is in
play.

Threat model assumptions:
- The Developer's `cwd` is a worktree under Foci's control, but Bash
  commands inside Bash itself can reference paths outside `cwd` (e.g.
  `rm -rf ~`), so cwd is NOT a true chroot.
- We have NO process-level network/filesystem sandbox today.
- Therefore the deny list does the heavy lifting: block patterns whose
  damage would extend beyond the worktree (network egress, package
  installs that touch the host, privilege escalation, broad-stroke
  filesystem destruction).

Tradeoffs and why this list is conservative:
- `Bash(rm:*)` is denied even though `rm /tmp/foo` is harmless. The
  pattern syntax can't distinguish safe from unsafe `rm` invocations,
  and `rm -rf ~` is one typo away. Claude can use the `Edit`/`Write`
  tools for file modifications; truly destructive ops are rare enough
  to leave to a follow-up that allowlists narrow patterns.
- `Bash(npm install:*)` etc. are denied because they mutate the host
  environment. Tasks that need new packages should be expressed as
  changes to the project's manifest files (which `Edit` can produce),
  with installs running in a downstream pipeline step.
"""

import sys
from typing import Any, Dict, List

#: Permission mode forwarded to Claude Code as `--permission-mode`.
#: We use `bypassPermissions` because it's the most explicit "no
#: prompts" signal — pairs naturally with the deny list as the actual
#: gating mechanism.
#:
#: Note: contrary to a tempting myth, `dontAsk`, `acceptEdits`, and
#: `bypassPermissions` ALL run cleanly through `-p` (only `default`
#: hangs — it triggers a workspace-trust prompt). Probes against
#: `claude -p` showed both `dontAsk` and `bypassPermissions` allowing
#: unrestricted Bash when only `--allowedTools Read` was set, which
#: confirmed two things at once: (a) the choice between the two is
#: not behavioral in our setup, and (b) `--allowedTools` is auto-
#: approval, not a sandbox. Sandboxing comes from `TOOLS` +
#: `DISALLOWED_TOOLS` instead — see #427's PR description for the
#: full receipts.
PERMISSION_MODE: str = "bypassPermissions"

#: Toolset Claude has access to. Anything outside this set isn't even
#: offered to the model. Forwarded as `--tools`.
TOOLS: List[str] = [
    "Read",
    "Edit",
    "Write",
    "Bash",
]

#: Pattern-level deny list. Enforced even under `bypassPermissions`;
#: denials surface as clean tool errors and the session continues.
#: Forwarded as `--disallowedTools`.
DISALLOWED_TOOLS: List[str] = [
    # Network egress
    "Bash(curl:*)",
    "Bash(wget:*)",
    "Bash(ssh:*)",
    "Bash(scp:*)",
    "Bash(rsync:*)",
    "Bash(nc:*)",
    "Bash(netcat:*)",
    "Bash(ftp:*)",
    "Bash(telnet:*)",
    # Privilege escalation
    "Bash(sudo:*)",
    "Bash(doas:*)",
    "Bash(su:*)",
    # Package install (mutates host environment)
    "Bash(pip install:*)",
    "Bash(pip3 install:*)",
    "Bash(npm install:*)",
    "Bash(yarn add:*)",
    "Bash(brew install:*)",
    "Bash(apt:*)",
    "Bash(apt-get:*)",
    "Bash(yum:*)",
    "Bash(dnf:*)",
    # System control
    "Bash(systemctl:*)",
    "Bash(shutdown:*)",
    "Bash(reboot:*)",
    # Filesystem destruction — Edit/Write cover in-cwd file changes.
    "Bash(rm:*)",
    "Bash(rmdir:*)",
    "Bash(dd:*)",
]

#: MCP server config forwarded to Claude Code as `--mcp-config`. Wires
#: `src.runtime.developer_mcp_server` into the Developer's session over
#: stdio, exposing Foci agents (Coder, …) as MCP tools the model can
#: call directly. See that module's docstring for the full surface.
#:
#: We use sys.executable rather than "python" to ensure the MCP
#: subprocess uses the same interpreter as PARuntime — critical when
#: Foci is run from a venv (`foci-venv/bin/python`), since "python" on
#: PATH may resolve to a different interpreter that doesn't have
#: Foci's deps installed.
MCP_CONFIG: Dict[str, Any] = {
    "foci": {
        "command": sys.executable,
        "args": ["-m", "src.runtime.developer_mcp_server"],
    },
}
