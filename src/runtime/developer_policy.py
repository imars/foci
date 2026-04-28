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

from typing import List

#: Permission mode forwarded to Claude Code as `--permission-mode`.
#: We use `bypassPermissions` because it skips all tool prompts and
#: lets the deny list do the actual gating. Note: contrary to a
#: tempting myth, `dontAsk`, `acceptEdits`, and `bypassPermissions`
#: ALL run cleanly through `-p` (only `default` hangs — it triggers
#: a workspace-trust prompt). The choice of bypass over dontAsk is
#: practical, not "the only one that works" — under bypass, denied
#: patterns surface as clean tool errors and the model keeps going;
#: dontAsk has similar denial behavior but tighter built-in defaults
#: that aren't easy to predict across Claude Code versions.
#: Sandboxing comes from `TOOLS` + `DISALLOWED_TOOLS`, not from this
#: flag.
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
