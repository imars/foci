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
from typing import Any, Dict, List, Optional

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

def make_mcp_config(
    transport: str = "stdio",
    url: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the `--mcp-config` payload for a given transport.

    Two transports are supported:
    - `stdio` (default): Claude Code spawns
      `src.runtime.developer_mcp_server` as a subprocess and talks to
      it over stdin/stdout pipes. Simple, no network, but the MCP
      subprocess inherits Claude's sandbox — under network-deny that
      breaks `coder_run` (LLM API calls need network).
    - `sse`: Claude Code connects to an HTTP/SSE endpoint where
      PARuntime is hosting the FastMCP server in its own process
      (NOT sandboxed). The MCP server keeps network access even when
      the Developer's CLI is sandboxed. Caller must pass the
      already-running URL via `url=`.

    For stdio: we use `sys.executable` rather than `"python"` to
    ensure the MCP subprocess uses the same interpreter as
    PARuntime — critical when Foci is run from a venv
    (`foci-venv/bin/python`), since `python` on PATH may resolve to
    a different interpreter that doesn't have Foci's deps installed.

    Args:
        transport: One of "stdio" (default) or "sse".
        url: Required when transport="sse". The full SSE endpoint URL
            (typically `http://127.0.0.1:<port>/sse`) PARuntime
            exposes via its in-process server.

    Returns:
        The dict that goes under the `foci` key of Claude Code's
        --mcp-config argument: stdio shape `{command, args}` or sse
        shape `{type, url}`.
    """
    if transport == "stdio":
        return {
            "foci": {
                "command": sys.executable,
                "args": ["-m", "src.runtime.developer_mcp_server"],
            },
        }
    if transport == "sse":
        if not url:
            raise ValueError(
                "make_mcp_config(transport='sse') requires url=..."
            )
        return {
            "foci": {
                "type": "sse",
                "url": url,
            },
        }
    raise ValueError(
        f"unknown transport {transport!r}; expected 'stdio' or 'sse'"
    )


#: Stdio MCP config — back-compat alias for the most common case.
#: New code that needs the SSE shape should call `make_mcp_config(...)`
#: directly. `developer_node` picks between transports at runtime
#: based on whether PARuntime started its SSE server.
MCP_CONFIG: Dict[str, Any] = make_mcp_config(transport="stdio")
