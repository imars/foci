# src/runtime/developer_mcp_server.py
"""MCP server exposing Foci agents to the Developer's Claude Code session.

The Developer (a Claude-family CLI session) can dispatch to other Foci
agents — Coder, git_expert, etc. — via tools registered here. Claude
Code spawns this script as a stdio MCP subprocess via `--mcp-config`;
the JSON-RPC traffic flows through pipes between Claude and this
process.

v1 scope: just `foci.coder.run`. Other Foci agents (git_expert, tester,
researcher, architect) come in follow-up PRs that just register more
tools against this same server.

Usage as the entrypoint:
    python -m src.runtime.developer_mcp_server

The Developer's Claude Code session is launched with `--mcp-config`
pointing at this command — see `src.runtime.developer_policy` and
`PARuntime.developer_node` for the wiring.

⚠ Sandbox interaction: when the parent Claude Code session runs under
the macOS network-deny sandbox (#429), this MCP subprocess inherits
that sandbox. The Coder tool below makes LLM API calls, which require
network — so under the default sandbox, `foci.coder.run` will fail.
Operators who want both sandbox AND Coder dispatch need a relaxed
profile (or the SSE transport, deferred to a later PR).

⚠ First-call latency: `_get_runtime()` lazy-loads PARuntime in this
subprocess on the first tool call. PARuntime's `__init__` is heavy
(LLMProvider, ChromaDB, signal bus, sanity checks) — typically 2-5
seconds. The MCP JSON-RPC response is delayed for that whole window;
the model sees a slow tool. Subsequent calls reuse the singleton and
return at normal speed. If Claude Code surfaces a "tool is slow"
warning on the first call, that's why — it's not a hang.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional

from mcp.server.fastmcp import FastMCP


# Single-instance server. FastMCP discovers tools from this module's
# decorated functions; the server itself is stateless beyond that.
mcp = FastMCP("foci")


def _get_runtime():
    """Lazy import + singleton fetch.

    Heavy: spins up LLMProvider, ChromaDB, signal bus, etc. on first
    call. Subsequent calls reuse the singleton in this subprocess
    (which is *separate* from the parent PARuntime — they don't share
    in-memory state, only on-disk artifacts under out/, data/, etc.).
    """
    from src.runtime.pa_runtime import get_runtime
    return get_runtime()


# ---------------------------------------------------------------------------
# Coder
# ---------------------------------------------------------------------------


_FALLBACK_TASK_SLUG = "mcp-coder-call"


def _log_tool_error(tool: str, error: str) -> None:
    """Emit a tool error to this subprocess's stderr.

    FastMCP separates stderr from the JSON-RPC stdout channel, so this
    surfaces cleanly to operators (whoever's tailing the MCP server's
    stderr) without corrupting the protocol stream. The model still
    receives the structured `{"ok": False, "error": ...}` payload via
    the normal tool-result return path.
    """
    print(f"⚠️ [foci-mcp] {tool}: {error}", file=sys.stderr, flush=True)


@mcp.tool()
def coder_run(
    prompt: str,
    target_file: Optional[str] = None,
    task_slug: Optional[str] = None,
) -> Dict[str, Any]:
    """Delegate code generation to Foci's Coder agent.

    Use this when you (the Developer) want a focused code-generation
    agent to write or update a file based on a natural-language
    description. The Coder operates against Foci's `out/` directory
    layout and is good at producing or extending single files; it
    isn't a general-purpose shell tool.

    Args:
        prompt: What you want the Coder to do, in natural language.
            Be specific about behavior, not just style.
        target_file: Optional filename hint. If omitted, the Coder
            picks one based on the prompt.
        task_slug: Pass the parent task's slug here so the Coder
            writes under `out/<task_slug>/...`. Without it, all MCP-
            dispatched coder calls collide on a shared fallback slug
            ("mcp-coder-call"); two parallel calls would race on the
            same directory.

    Returns:
        {"ok": bool, "output": str, "target_file": str|None,
         "error": str|None}
    """
    from langchain_core.messages import HumanMessage

    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001 — boundary; surface cleanly
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("coder_run", msg)
        return {
            "ok": False,
            "output": "",
            "target_file": target_file,
            "error": msg,
        }

    effective_slug = task_slug or _FALLBACK_TASK_SLUG

    # Minimum state the Coder/executor expects. Many fields are
    # nominally typed Optional in AgentState but the executor reads
    # them via state.get(...) so we can be permissive here.
    state: Dict[str, Any] = {
        "messages": [HumanMessage(content=prompt)],
        "focus_manifest": {
            "target_filename": target_file or "foci.py",
            "description": prompt[:500],
        },
        "task_slug": effective_slug,
        "current_role": "coder",
        "next_role": "coder",
        "focus_id": "mcp",
        "current_focus_id": "mcp",
        "focus_branch": "main",
        "cycles": 0,
        "tester_attempts": 0,
        "coder_consecutive_no_tool": 0,
        "success": False,
        "final_artifact": None,
        "research_report": None,
        "generated_manifest": None,
        "llm_stats": {},
        "task_id": "mcp-task",
    }

    try:
        response, _next_role = rt.executor.execute(state, state["focus_manifest"])
    except Exception as e:  # noqa: BLE001 — boundary; surface cleanly
        msg = f"Coder execution failed: {e}"
        _log_tool_error("coder_run", msg)
        return {
            "ok": False,
            "output": "",
            "target_file": target_file,
            "error": msg,
        }

    return {
        "ok": True,
        "output": str(response),
        "target_file": target_file,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MCP server over stdio. Blocks until the parent (Claude
    Code) closes the pipes."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
