# src/runtime/developer_mcp_server.py
"""MCP server exposing Foci agents to the Developer's Claude Code session.

The Developer (a Claude-family CLI session) can dispatch to other Foci
agents — Coder, git_expert, etc. — via tools registered here. Claude
Code spawns this script as a stdio MCP subprocess via `--mcp-config`;
the JSON-RPC traffic flows through pipes between Claude and this
process.

Tool surface:
- `coder_run` — Foci's Coder for focused file generation.
- Three dedicated git tools (`git_status`, `git_diff`, `git_commit`)
  plus the generic `git_expert_process` for the long tail.
- Three Foci-agent dispatchers (`researcher_research`,
  `architect_process`, `tester_validate`) for research, manifest
  generation/validation, and artifact validation respectively.
- Four multi-backend tools (`developer_spawn`, `developer_send`,
  `developer_list`, `developer_close`) that let the Developer manage
  peer sessions across Claude / OpenClaude / OpenCode, optionally
  with nested MCP for fan-out orchestration.

Tool routing strategy:
- Read-only git ops (status, diff) call GitSkill functions directly.
  Cheap — no PARuntime spin-up needed; the model gets fast turnaround.
- `git_commit` routes through GitExpertAgent's `commit_flow` intent
  so its guards (conventional-message validation, secret scan,
  access-model check on protected branches) apply.
- `git_expert_process` is the catch-all dispatch for the rest of
  the agent's intent surface (PR inspection, merge readiness,
  review draft, rebase driver, etc.).
- `coder_run` routes through PARuntime's executor for the same
  reason — the agent owns the LLM provider + state shape.
- `developer_*` tools use a *separate* DeveloperAgent instance
  living in this MCP subprocess (NOT the parent's
  `runtime.developer`) so peer sub-sessions are cleanly isolated
  from parent-task sessions. They persist under
  `data/developer-sub/<task_slug>/` (sibling to the parent's
  `data/developer/<task_slug>/`) so operators can tell at a glance
  which sessions came from where.

The dedicated git_* tools (status / diff / commit) and the generic
git_expert_process overlap intentionally: the dedicated tools have
typed arguments and clearer schemas the model can lean on for the
most common cases, and the generic dispatch fills in the long tail.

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

import atexit
import ipaddress
import os
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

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
# Git: status / diff (read-only, direct GitSkill call — no runtime spin-up)
# ---------------------------------------------------------------------------


@mcp.tool()
def git_status(repo_path: Optional[str] = None) -> Dict[str, Any]:
    """Inspect the git working tree.

    Returns both the human-readable `git status` text and a structured
    classification (branch, dirty flags, conflicts, detached-HEAD,
    submodule drift, LFS pointers, shallow clone). Read-only.

    Args:
        repo_path: Path to the repo. Defaults to the MCP subprocess's
            cwd, which inherits from how Claude Code spawned us — for
            Foci dispatches that's the parent task's worktree.

    Returns:
        {"ok": bool, "raw": str, "classified": dict, "error": str|None}
    """
    try:
        from src.skills.git_skill import (
            classify_status,
            git_status as _git_status,
        )
    except Exception as e:  # noqa: BLE001
        msg = f"failed to import git_skill: {e}"
        _log_tool_error("git_status", msg)
        return {"ok": False, "raw": "", "classified": {}, "error": msg}

    try:
        return {
            "ok": True,
            "raw": _git_status(repo_path=repo_path),
            "classified": classify_status(repo_path=repo_path),
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        msg = f"git status failed: {e}"
        _log_tool_error("git_status", msg)
        return {"ok": False, "raw": "", "classified": {}, "error": msg}


@mcp.tool()
def git_diff(
    staged: bool = False,
    paths: Optional[List[str]] = None,
    name_only: bool = False,
    repo_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Read the working-tree (or staged) diff.

    Args:
        staged: If True, show the staged-vs-HEAD diff (`git diff --cached`).
            Default False shows unstaged-vs-index.
        paths: Limit the diff to these paths.
        name_only: Return only file paths (no patch text).
        repo_path: Path to the repo. Defaults to subprocess cwd.

    Returns:
        {"ok": bool, "diff": str, "error": str|None}
    """
    try:
        from src.skills.git_skill import git_diff as _git_diff
    except Exception as e:  # noqa: BLE001
        msg = f"failed to import git_skill: {e}"
        _log_tool_error("git_diff", msg)
        return {"ok": False, "diff": "", "error": msg}

    try:
        diff_text = _git_diff(
            staged=staged,
            paths=paths,
            name_only=name_only,
            repo_path=repo_path,
        )
        return {"ok": True, "diff": diff_text, "error": None}
    except Exception as e:  # noqa: BLE001
        msg = f"git diff failed: {e}"
        _log_tool_error("git_diff", msg)
        return {"ok": False, "diff": "", "error": msg}


# ---------------------------------------------------------------------------
# Git: commit (routes through GitExpertAgent for guards)
# ---------------------------------------------------------------------------


@mcp.tool()
def git_commit(
    message: str,
    paths: Optional[List[str]] = None,
    repo_path: Optional[str] = None,
    skip_secret_scan: bool = False,
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Stage and commit via GitExpertAgent's commit_flow.

    The agent enforces conventional-commit format on the message,
    runs a pre-commit secret scan over the staged diff (refusing on
    findings unless `skip_secret_scan=True`), and applies the
    access-model gate on protected branches. Use this rather than
    Bash(git:commit ...) so the guards apply automatically.

    Args:
        message: Commit message. Must follow conventional-commit format
            (e.g. "feat: add X", "fix(scope): Y", "docs: Z").
        paths: Optional list of paths to stage+commit. If omitted,
            commits whatever's already staged.
        repo_path: Path to the repo. Defaults to subprocess cwd.
        skip_secret_scan: Bypass the secret-scan refusal (findings
            still reported but not blocking). Use sparingly.
        allow_empty: Allow empty commits (passes through to git commit
            --allow-empty).

    Returns:
        {"ok": bool, "sha_short": str|None, "secrets": list, "error": str|None}
    """
    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("git_commit", msg)
        return {
            "ok": False,
            "sha_short": None,
            "secrets": [],
            "error": msg,
        }

    ctx: Dict[str, Any] = {
        "message": message,
        "paths": paths,
        "repo_path": repo_path,
        "skip_secret_scan": skip_secret_scan,
        "allow_empty": allow_empty,
    }
    # Drop Nones so the recipe's `requires` validation (which checks
    # truthy ctx values) sees missing keys as missing, not as None.
    ctx = {k: v for k, v in ctx.items() if v is not None}

    try:
        # The "make a commit" prefix is load-bearing: it's one of the
        # keywords registered for the `commit_flow` intent in
        # git_expert.yaml. The bare prefix "commit:" doesn't match any
        # commit_flow keyword and silently routes to `inspect` instead.
        # See test_git_commit_smoke_classifies_as_commit_flow for the
        # regression pin.
        report = rt.git_expert.process(
            task=f"make a commit: {message}",
            context=ctx,
            execute=True,
        )
    except Exception as e:  # noqa: BLE001
        msg = f"git_expert failed: {e}"
        _log_tool_error("git_commit", msg)
        return {
            "ok": False,
            "sha_short": None,
            "secrets": [],
            "error": msg,
        }

    commit_result = report.get("commit_result") or {}
    ok = bool(commit_result.get("ok")) if commit_result else bool(report.get("ok"))
    error = commit_result.get("error") or report.get("error")
    if error and not ok:
        _log_tool_error("git_commit", error)

    return {
        "ok": ok,
        "sha_short": commit_result.get("sha_short"),
        "secrets": commit_result.get("secrets") or [],
        "error": error,
    }


# ---------------------------------------------------------------------------
# Git expert: generic dispatch into the full agent surface
# ---------------------------------------------------------------------------


@mcp.tool()
def git_expert_process(
    task: str,
    context: Optional[Dict[str, Any]] = None,
    execute: bool = False,
) -> Dict[str, Any]:
    """Dispatch into the full GitExpertAgent intent surface.

    Use this when none of the dedicated git_* tools fits. The agent
    classifies `task` into one of these intents and runs the
    matching recipe:

    - inspect            — working-tree state (branch, dirty, conflicts,
                           detached HEAD, submodules, LFS, shallow clone)
    - pr_inspect         — PR title/body/base/head, mergeability detail
    - ci_inspect         — PR check runs, failing/stuck classification
    - merge_readiness    — structured blocker list for a PR
    - review_flow        — diff scan + LLM review draft (and optional
                           submit when ctx['submit'] is set)
    - pr_merge           — gated merge to main (refuses on any blocker)
    - sync_flow          — rebase driver (start/continue/abort/skip)
    - recover_flow       — lost-commit search + optional restore
    - stale_cleanup      — list (and optionally delete) stale branches
    - worktree_cleanup   — list (and optionally prune) git worktrees
    - commit_flow        — same as the dedicated git_commit tool

    Args:
        task: Natural-language description of the operation. Drives
            intent classification — be explicit ("inspect PR #42",
            "check merge readiness for PR 42", "rebase onto main").
        context: Recipe-specific inputs. Common keys:
            - pr_number (int): for PR-related intents
            - repo_path (str): override the subprocess's cwd
            - submit (str): "approve" / "request_changes" / "comment"
              for review_flow (only acts when the recipe ran cleanly)
            - delete_branches (list[str]): for stale_cleanup actions
            - prune (bool): for worktree_cleanup actions
            - action (str): "start"/"continue"/"abort"/"skip" for
              sync_flow
            - restore (dict): {"sha": ..., "branch": ...} for
              recover_flow
            - merge_method (str): "squash"/"merge"/"rebase" for
              pr_merge
            - user / email (str): identity for the access-model gate
              when targeting main
        execute: When False (the default), destructive intents return
            a dry-run plan without mutating anything. Set True only
            when you've confirmed the plan and intend to apply it.
            Read-only intents ignore this flag.

    Returns:
        The full report dict from GitExpertAgent.process(). Shape
        varies by intent but always includes `ok` (bool), `intent`
        (str), and either `dry_run`+`plan` or `steps`+`next_actions`.
        Errors during dispatch surface as
        {"ok": False, "error": "..."} instead.
    """
    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("git_expert_process", msg)
        return {"ok": False, "error": msg}

    try:
        return rt.git_expert.process(
            task=task,
            context=context or {},
            execute=execute,
        )
    except Exception as e:  # noqa: BLE001
        msg = f"git_expert dispatch failed: {e}"
        _log_tool_error("git_expert_process", msg)
        return {"ok": False, "error": msg}


# ---------------------------------------------------------------------------
# Researcher / Architect / Tester
# ---------------------------------------------------------------------------


@mcp.tool()
def researcher_research(
    query: str,
    task_slug: Optional[str] = None,
    prior_research: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the Researcher agent against a query.

    Use this when you (the Developer) need a structured research
    report — live web search, internal vector-memory recall, and an
    LLM synthesis pass over both. Good for: gathering context before
    a design decision, surveying prior art, fact-checking a claim,
    or pulling up domain-specific documentation that isn't already
    in this conversation.

    Not good for: code generation (use coder_run), code validation
    (use tester_validate), or quick git inspection (use the git_*
    tools). The Researcher is slower than those — expect 10-60s for
    a real run, more if web fetches stall.

    Args:
        query: Natural-language question or topic. Be specific —
            generic queries produce generic reports.
        task_slug: Pass the parent task's slug so research reports
            land under `out/<task_slug>/research_reports/`. Without
            it, reports go to bare `out/research_reports/` and
            collide across tasks.
        prior_research: When iterating, pass the previous research
            output here so the agent goes deeper rather than
            repeating itself. Leave None on the first call.

    Returns:
        {"ok": bool, "report": dict|None, "error": str|None}

        On success, `report` is the full dict from
        ResearcherAgent.research() — keys typically include
        `summary`, `key_findings`, `sources`, `evidence_chain`,
        `recommendations`, `confidence`, `freshness_score`,
        `timestamp`. Fallback runs (LLM error / rate limit) include
        `_fallback: True` and `_fallback_error` so the model can
        recognize partial results.
    """
    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("researcher_research", msg)
        return {"ok": False, "report": None, "error": msg}

    try:
        report = rt.researcher.research(
            query=query,
            task_slug=task_slug or "",
            prior_research=prior_research,
        )
    except Exception as e:  # noqa: BLE001
        msg = f"researcher dispatch failed: {e}"
        _log_tool_error("researcher_research", msg)
        return {"ok": False, "report": None, "error": msg}

    return {"ok": True, "report": report, "error": None}


@mcp.tool()
def architect_process(
    target_spec: str,
    command: str = "upscale",
    context: Optional[Dict[str, Any]] = None,
    research_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the Architect agent on a target spec.

    Use this when you want a focus manifest (Foci's per-target spec
    format) generated, decomposed, refined, or validated. The
    Architect turns a free-form description into a structured manifest
    the rest of the pipeline can act on.

    Not good for: writing actual code (use coder_run), running tests
    (use tester_validate). The Architect produces *specs*, not
    implementations.

    Args:
        target_spec: Free-form description of what should be built.
            Be specific about goals, constraints, and the artifact
            type — those flow into the generated manifest.
        command: One of:
            - `upscale` (default): expand a brief spec into a full
              manifest with research-backed details.
            - `generate`: same as upscale (alias kept for back-compat).
            - `refine`: take an existing draft manifest in `context`
              and tighten it up.
            - `decompose`: break a large target into sub-targets,
              returning a decomposition tree alongside manifests.
            - `validate`: run validation only against an existing
              manifest dict in `context["manifest"]`; no LLM call.
        context: Recipe-specific inputs. Most useful for `refine` and
            `validate` (pass the existing manifest under
            `context["manifest"]`). None ⇒ empty.
        research_report: Optional prior Researcher output (the
            `report` dict from `researcher_research`) to seed the
            manifest with grounded facts and citations.

    Returns:
        {"ok": bool, "report": dict|None, "error": str|None}

        On success, `report` mirrors ArchitectAgent.process(): keys
        include `generated_focuses` (list of YAML strings),
        `decomposition_tree` (dict|None for non-decompose runs), and
        `validation_summary` (mode, validator info, valid/total
        counts).
    """
    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("architect_process", msg)
        return {"ok": False, "report": None, "error": msg}

    try:
        report = rt.architect.process(
            target_spec=target_spec,
            command=command,
            context=context or {},
            research_report=research_report,
        )
    except Exception as e:  # noqa: BLE001
        msg = f"architect dispatch failed: {e}"
        _log_tool_error("architect_process", msg)
        return {"ok": False, "report": None, "error": msg}

    return {"ok": True, "report": report, "error": None}


@mcp.tool()
def tester_validate(
    target_filename: str,
    user_query: str = "",
    task_slug: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate a generated file against Foci's tester checks.

    Use this after generating or modifying a file (typically via
    coder_run) when you want a structured pass/fail check before
    moving on. The tester runs structural checks, technology-match
    checks against `user_query`, dependency checks, completeness
    checks, domain-knowledge checks from `config/knowledge/`, and
    (for HTML/Python) a runtime check.

    Not good for: arbitrary code review (use git_expert_process or a
    peer Developer), or running the project's own test suite (still
    use Bash directly). This tool checks Foci-generated artifacts
    under `out/<task_slug>/` against Foci's quality bar — it isn't a
    general-purpose linter.

    The file must already exist where the tester looks for it:
    `out/<task_slug>/<target_filename>` (or `out/<target_filename>`
    if no task_slug). If the file doesn't exist the tester reports
    that as a failure rather than crashing.

    Args:
        target_filename: Filename to validate, relative to the
            task's output dir. Same value you'd pass to coder_run's
            `target_file`.
        user_query: The original user request — informs technology-
            match checks (e.g. \"output as PDF\" should produce a
            PDF, not just an HTML file). Pass empty if you don't
            have it.
        task_slug: The parent task's slug. Without it, the tester
            looks under bare `out/`.

    Returns:
        {"ok": bool, "passed": bool, "response": str,
         "next_role": str, "error": str|None}

        - `ok` is False only on dispatch failure (runtime missing,
          tester errored, file unreadable). When `ok` is True, the
          validation either passed (passed=True, response starts
          with VALIDATION PASSED) or surfaced specific issues
          (passed=False, response carries TESTER FEEDBACK).
        - `next_role` echoes the tester's routing hint (\"END\" if
          done, \"coder\" if more iteration needed) — useful if the
          model wants to follow the same control-flow pattern the
          LangGraph runtime uses.
    """
    try:
        rt = _get_runtime()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize Foci runtime: {e}"
        _log_tool_error("tester_validate", msg)
        return {
            "ok": False, "passed": False, "response": "",
            "next_role": "", "error": msg,
        }

    # Build the minimum state TesterAgent.test() reads. Many fields
    # on AgentState are nominally typed but the tester goes through
    # `state.get(...)` so we can be permissive here. Mirrors what
    # `coder_run` does.
    state: Dict[str, Any] = {
        "target_filename": target_filename,
        "user_query": user_query,
        "task_slug": task_slug or "",
        "tester_attempts": 0,
        "messages": [],
    }

    try:
        response, next_role = rt.tester.test(state, focus_manifest={})
    except Exception as e:  # noqa: BLE001
        msg = f"tester dispatch failed: {e}"
        _log_tool_error("tester_validate", msg)
        return {
            "ok": False, "passed": False, "response": "",
            "next_role": "", "error": msg,
        }

    passed = next_role == "END" and "VALIDATION PASSED" in response
    return {
        "ok": True,
        "passed": passed,
        "response": response,
        "next_role": next_role,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Multi-backend orchestration (peer Developer sessions)
# ---------------------------------------------------------------------------


#: Maximum nesting depth allowed for `developer_spawn(mcp_enabled=True)`
#: calls. A peer that spawns a peer that spawns a peer... eventually
#: the model loses track. 3 picks a generous-but-bounded ceiling: a
#: top-level Developer (depth 0) can spawn an mcp-enabled peer (depth
#: 1) that itself can spawn another (depth 2) that can spawn one final
#: leaf (depth 3). Spawn requests at depth+1 > MAX are refused with a
#: clear error so the model can fall back to a non-mcp peer (which
#: cannot recurse and is always allowed).
MAX_NESTING_DEPTH: int = 3


def _current_nesting_depth() -> int:
    """Read this MCP subprocess's depth from the environment.

    Set by the parent Developer's `DeveloperAgent.send` when invoking
    its CLI subprocess; defaults to 0 when missing or malformed (which
    means "this MCP server is hosting the top-level Developer's
    session" — no recursion has happened yet).

    Read fresh each call so tests can `monkeypatch.setenv(...)` to
    simulate any depth without restarting the module.
    """
    raw = os.environ.get("FOCI_DEVELOPER_NESTING_DEPTH", "0")
    try:
        parsed = int(raw)
    except ValueError:
        # Malformed env (someone shell-injected garbage) — degrade to 0
        # so the depth check still gates aggressively rather than
        # opening up unbounded recursion when the parse fails. Logged
        # so an operator chasing odd behavior can see why.
        _log_tool_error(
            "developer_spawn",
            f"FOCI_DEVELOPER_NESTING_DEPTH={raw!r} not an int; "
            f"treating as 0",
        )
        return 0
    # Negative values would let `new_depth > MAX_NESTING_DEPTH` stay
    # false for many extra spawns (depth -1000 → cap effectively
    # unreachable). Clamp to 0 so the guard's lower bound holds.
    return max(0, parsed)


_IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
_ALLOWED_A2A_SCHEMES: tuple = ("http", "https")


def _resolve_to_ips(host: str) -> List[_IPAddress]:
    """Return every IP `host` resolves to, plus the literal if it parses
    as one.

    Returns an empty list if the host can't be resolved AND isn't an IP
    literal — the caller decides what to do with that ambiguity. We
    deliberately do NOT swallow the resolution failure into "treat as
    public" here; the SSRF guard treats unresolvable hosts as suspicious
    too, since an attacker could rely on resolution failing in our env
    but succeeding behind the firewall. (DNS-rebinding attacks where
    a name resolves to mixed public+private records are also caught:
    we check every record returned and refuse if ANY is private.)
    """
    addrs: List[_IPAddress] = []
    try:
        addrs.append(ipaddress.ip_address(host))
        return addrs  # IP literal — no DNS step needed.
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return addrs
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        # IPv6 addresses can come back with a zone id ("fe80::1%en0")
        # which `ip_address` rejects; strip it before parsing.
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        try:
            addrs.append(ipaddress.ip_address(ip_str))
        except ValueError:
            continue
    return addrs


def _is_local_or_private(ip: _IPAddress) -> bool:
    """True if `ip` falls in any range an SSRF guard should refuse.

    Covers the user-stated set (127/8, 10/8, 172.16/12, 192.168/16,
    169.254/16, ::1, fc00::/7, fe80::/10) plus the rest of what
    `ipaddress` flags as private/unspecified/multicast — those are
    equally dangerous as exfil vectors (e.g. 0.0.0.0 binds the local
    machine; 224.0.0.0/4 is multicast).
    """
    return (
        ip.is_private  # RFC1918 + ULA + ip_address's other "internal" set
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    )


def _ssrf_check_a2a_url(a2a_url: str, allow_local: bool) -> Optional[str]:
    """Return an error string if `a2a_url`'s host should be refused.

    Parses the URL, resolves the host, refuses if any resolved IP falls
    in a private/loopback/link-local/etc. range. `allow_local=True`
    relaxes ONLY the IP-range check (so tests + local-dev workflows can
    target 127.0.0.1) — it does NOT relax the scheme check or the URL-
    parse check; `file://`, `gopher://`, etc. are refused regardless.

    Order of gates:
    1. Parse + scheme (always enforced — file:// is never an A2A peer).
    2. Host present (always enforced).
    3. DNS resolution + IP-range check (skipped under allow_local).

    Known limitations (defense-in-depth gaps to close in a future PR):

    * **DNS-rebind TOCTOU**: this helper resolves the host once via
      `socket.getaddrinfo`, but the actual HTTP request inside
      `A2ABackend.send` re-resolves the same hostname when httpx
      connects. An attacker controlling a public-facing DNS record can
      return a public IP for the guard's lookup (passing) and a private
      IP for the connection (bypass). The mixed-record check inside
      `_resolve_to_ips` only catches single-resolution rebinds. To
      close this fully, the guard would need to (a) resolve once here,
      (b) hand the resolved IP literal to httpx via a custom transport
      or `connect_to`-style override, and (c) preserve the original
      `Host:` header so TLS certificate validation still works.

    * **HTTP redirect bypass**: this helper validates the URL handed
      to it. If the A2A peer at a validated public URL returns a 3xx
      redirect to `http://169.254.169.254/...`, the SSRF guard is
      bypassed unless httpx refuses to follow it. The current
      `A2ABackend` relies on httpx's *default* `follow_redirects=False`
      — it doesn't pass the kwarg explicitly. A future hardening pass
      should pin that explicitly on the AsyncClient AND add an
      `event_hooks` `request` hook that re-runs `_ssrf_check_a2a_url`
      on every outgoing URL.

    Both gaps live in `src/agents/a2a_backend.py`, not here. Tracked
    for a follow-up PR; in the meantime, operators running this in an
    environment with potentially adversarial prompts should pair this
    application-level guard with an egress firewall that blocks RFC1918
    + link-local destinations regardless of DNS.
    """
    try:
        parsed = urlparse(a2a_url)
    except (ValueError, TypeError) as e:
        return f"could not parse a2a_url={a2a_url!r}: {e}"
    if parsed.scheme not in _ALLOWED_A2A_SCHEMES:
        return (
            f"refusing a2a_url={a2a_url!r}: scheme {parsed.scheme!r} "
            f"not in {_ALLOWED_A2A_SCHEMES}. A2A peers must be reached "
            f"over HTTP(S)."
        )
    host = parsed.hostname
    if not host:
        return f"refusing a2a_url={a2a_url!r}: no host component"
    if allow_local:
        return None
    override_hint = (
        "Pass allow_local=True to override (e.g. for local development)."
    )
    addrs = _resolve_to_ips(host)
    if not addrs:
        return (
            f"refusing a2a_url={a2a_url!r}: host {host!r} did not resolve "
            f"to any IP address. {override_hint}"
        )
    bad = [ip for ip in addrs if _is_local_or_private(ip)]
    if bad:
        return (
            f"refusing a2a_url={a2a_url!r}: host {host!r} resolves to "
            f"private/loopback/link-local address(es) {[str(ip) for ip in bad]}. "
            f"{override_hint}"
        )
    return None


#: DeveloperAgent instance dedicated to peer sub-sessions spawned
#: through the developer_* MCP tools. Lazy-init on first use; lives for
#: the MCP subprocess's lifetime. Separate from the parent's
#: `runtime.developer` (which manages PARuntime-dispatched task sessions)
#: AND uses a separate data_dir so the two never collide on `find_or_new`
#: and the on-disk separation is obvious.
_sub_developer = None

#: Guards `_sub_developer` lazy-init AND the existed-then-close two-step
#: in `developer_close`. FastMCP's tool dispatcher uses a thread pool, so
#: two simultaneous tool calls can race. Without the lock the failure
#: modes are: (a) double-construction of the singleton (wasted work,
#: brief inconsistent state) and (b) inconsistent `closed` reports
#: across racing close calls on the same session. Cheap to fix; cheaper
#: than debugging the resulting flaky tests.
_sub_developer_lock = threading.Lock()


def _get_sub_developer():
    """Return the singleton sub-session DeveloperAgent for this
    subprocess.

    Sub-sessions default to text-only conversations: spawned without
    `tools`, `disallowed_tools`, or `permission_mode` set. Callers
    can opt into nested MCP orchestration via
    `developer_spawn(mcp_enabled=True)`, which wires the peer's CLI
    with the same Foci MCP server (subject to `MAX_NESTING_DEPTH`).
    """
    global _sub_developer
    with _sub_developer_lock:
        if _sub_developer is None:
            from src.agents.developer import DeveloperAgent
            _sub_developer = DeveloperAgent(
                data_dir=Path("data") / "developer-sub",
            )
        return _sub_developer


@mcp.tool()
def developer_spawn(
    backend: str = "claude",
    system_prompt: Optional[str] = None,
    cwd: Optional[str] = None,
    task_slug: Optional[str] = None,
    mcp_enabled: bool = False,
    a2a_url: Optional[str] = None,
    a2a_auth_header: Optional[str] = None,
    allow_local: bool = False,
) -> Dict[str, Any]:
    """Spawn a peer Developer session against another backend.

    Use this when you (the Developer) want a second-opinion model, a
    backend-specific specialist, or a parallel exploration on a
    different LLM. The peer is a fresh Claude-family CLI session
    you'll drive yourself via developer_send.

    Each call creates a NEW session (always-fresh semantics) — even
    with the same task_slug, two spawn calls produce two distinct
    session_ids. Track the returned id and reuse it via developer_send
    for sticky multi-turn conversations. Call developer_close when
    you're done so the session moves to _archive/ and stops being
    listed by developer_list.

    Args:
        backend: One of the registered backends — "claude" (default),
            "openclaude", "opencode" (stub), or "a2a" for an
            A2A-protocol peer at `a2a_url`. Unknown backends are
            rejected.
        system_prompt: Optional system prompt for the peer. Sent on
            the first turn only; the CLI's session store carries it
            from there. Ignored when `backend="a2a"` (A2A peers
            advertise their own behaviour via their agent card).
        cwd: Working directory for the peer's CLI invocations. None
            means inherit this MCP subprocess's cwd. Ignored when
            `backend="a2a"` (the remote peer has its own cwd).
        task_slug: Optional namespace for on-disk persistence.
            Sessions land in `data/developer-sub/<task_slug>/...`;
            None lands them in `data/developer-sub/_no_task/`. For
            A2A peers, also forwarded as the A2A `context_id` so
            related turns group on the remote.
        mcp_enabled: When True, the peer's CLI is launched with this
            same Foci MCP server wired in (`--mcp-config foci=...`),
            so the peer itself can call `coder_run`, `git_*`, even
            `developer_spawn` to fan out further. Use sparingly —
            nested orchestration multiplies cost and obscures who
            did what. Default False keeps peers as text-only
            conversations. Ignored when `backend="a2a"` — A2A peers
            run remotely; nesting through them is the remote's
            decision, not ours.

            Recursion contract: each mcp-enabled spawn increments the
            depth tracked in `FOCI_DEVELOPER_NESTING_DEPTH`. Spawns
            that would push past `MAX_NESTING_DEPTH` (default 3) are
            refused with a clear error — the model can either stop
            recursing or fall back to `mcp_enabled=False` for a
            text-only leaf peer (which is always allowed regardless
            of depth, since it can't recurse).

        a2a_url: Required when `backend="a2a"`. The base URL of the
            remote A2A server (the resolver appends
            `/.well-known/agent-card.json`). Ignored otherwise.
        a2a_auth_header: Full `Authorization` header value forwarded
            verbatim on every A2A call (e.g. `"Bearer xyz"`,
            `"Basic dXNlcjpwYXNz"`). Pass the *whole* header value
            including any scheme prefix. None ⇒ no auth header.
            Ignored when `backend != "a2a"`.
        allow_local: When False (the default) and `backend="a2a"`,
            `a2a_url`'s host is resolved and rejected if it falls in a
            private, loopback, link-local, multicast, reserved, or
            unspecified range (RFC1918, 127/8, 169.254/16, ::1, fc00::/7,
            fe80::/10, 0.0.0.0/8, 224/4, …). This is the SSRF guard:
            it stops a model that's been talked into calling
            `developer_spawn(backend="a2a", a2a_url="http://169.254.169.254/")`
            from pivoting through the Developer's network position to
            reach cloud metadata, internal services, or other RFC-1918
            hosts. Set True only when you genuinely want a local A2A
            peer (tests, local dev). Ignored when `backend != "a2a"`.

    Returns:
        {"ok": bool, "session_id": str|None, "error": str|None}
    """
    try:
        agent = _get_sub_developer()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize sub-Developer: {e}"
        _log_tool_error("developer_spawn", msg)
        return {"ok": False, "session_id": None, "error": msg}

    current_depth = _current_nesting_depth()
    new_depth = current_depth + 1

    # A2A backends: dynamically register a per-URL backend on the
    # sub-Developer so the regular `new_session(backend=…)` flow picks
    # it up. Re-spawns against the same URL re-register the same name
    # (last writer wins) — that's the cheapest dedup.
    if backend == "a2a":
        if not a2a_url:
            msg = "developer_spawn(backend='a2a') requires a2a_url=…"
            _log_tool_error("developer_spawn", msg)
            return {"ok": False, "session_id": None, "error": msg}
        # SSRF guard runs before any network or backend construction.
        # An attacker-controlled prompt that drives the Developer to
        # call developer_spawn(backend="a2a", a2a_url="http://...") with
        # a metadata service / RFC-1918 / loopback URL would otherwise
        # get a successful HTTP request through the Developer's network
        # position, with the response fed back as agent text.
        ssrf_error = _ssrf_check_a2a_url(a2a_url, allow_local=allow_local)
        if ssrf_error is not None:
            _log_tool_error("developer_spawn", ssrf_error)
            return {"ok": False, "session_id": None, "error": ssrf_error}
        try:
            from src.agents.a2a_backend import A2ABackend
        except ImportError as e:
            msg = (
                f"a2a-sdk not available: {e}. Install "
                f"`a2a-sdk[http-server]>=1.0.0` to use backend='a2a'."
            )
            _log_tool_error("developer_spawn", msg)
            return {"ok": False, "session_id": None, "error": msg}
        peer = A2ABackend(
            name=f"a2a:{a2a_url}",
            base_url=a2a_url,
            auth_header=a2a_auth_header,
        )
        # `replace=True` because re-spawning against the same URL is a
        # supported flow (last-writer-wins for auth-header refresh,
        # transport injection, etc.) — see `register_backend`'s default-
        # name guard for why this kwarg exists.
        agent.register_backend(peer, replace=True)
        backend = peer.name

    # Depth guard only applies to mcp-enabled spawns. Non-mcp peers
    # are leaves (no MCP server inside their session means they can't
    # call developer_spawn themselves), so they don't contribute to
    # runaway recursion. Recording the depth on a leaf is harmless;
    # it just never gets used.
    mcp_config: Optional[Dict[str, Any]] = None
    if mcp_enabled:
        if new_depth > MAX_NESTING_DEPTH:
            msg = (
                f"refusing mcp-enabled spawn at depth {new_depth}: "
                f"MAX_NESTING_DEPTH={MAX_NESTING_DEPTH} (parent depth "
                f"{current_depth}). Drop mcp_enabled to spawn a "
                f"text-only leaf peer at this depth instead."
            )
            _log_tool_error("developer_spawn", msg)
            return {"ok": False, "session_id": None, "error": msg}
        # Lazy import keeps the test surface light and matches the
        # pattern used by the rest of this module's tools.
        from src.runtime import developer_policy
        mcp_config = developer_policy.MCP_CONFIG

    try:
        sid = agent.new_session(
            backend=backend,
            system_prompt=system_prompt,
            cwd=cwd,
            task_slug=task_slug,
            mcp_config=mcp_config,
            nesting_depth=new_depth,
        )
    except ValueError as e:
        # Unknown backend — bubble up as a clean error.
        msg = str(e)
        _log_tool_error("developer_spawn", msg)
        return {"ok": False, "session_id": None, "error": msg}
    except Exception as e:  # noqa: BLE001
        msg = f"new_session failed: {e}"
        _log_tool_error("developer_spawn", msg)
        return {"ok": False, "session_id": None, "error": msg}

    return {"ok": True, "session_id": sid, "error": None}


@mcp.tool()
def developer_send(session_id: str, prompt: str) -> Dict[str, Any]:
    """Send a turn to a peer session you previously spawned.

    Use this after developer_spawn to actually drive the conversation.
    First call after spawn opens the underlying CLI session; subsequent
    calls resume it. The peer's reply comes back as `response`.

    Each call spawns the backend's CLI as a subprocess for that turn
    (the CLI exits when the turn finishes; its session store on disk
    is what makes the next call a "resume"). Expect typical CLI
    startup latency on every turn — for Claude Code, ~1-3 seconds plus
    the model's own response time.

    Args:
        session_id: The id returned by developer_spawn. Unknown ids
            return ok=False.
        prompt: The turn you want the peer to respond to.

    Returns:
        {"ok": bool, "response": str, "error": str|None}
    """
    try:
        agent = _get_sub_developer()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize sub-Developer: {e}"
        _log_tool_error("developer_send", msg)
        return {"ok": False, "response": "", "error": msg}

    from src.agents.developer import DeveloperError, UnknownSessionError

    try:
        response = agent.send(session_id, prompt)
    except UnknownSessionError as e:
        msg = str(e)
        _log_tool_error("developer_send", msg)
        return {"ok": False, "response": "", "error": msg}
    except DeveloperError as e:
        msg = f"{type(e).__name__}: {e}"
        _log_tool_error("developer_send", msg)
        return {"ok": False, "response": "", "error": msg}
    except Exception as e:  # noqa: BLE001
        msg = f"send failed: {e}"
        _log_tool_error("developer_send", msg)
        return {"ok": False, "response": "", "error": msg}

    return {"ok": True, "response": response, "error": None}


@mcp.tool()
def developer_list() -> Dict[str, Any]:
    """List active peer sessions in this MCP subprocess.

    Returns metadata about every sub-session you (or any model in this
    subprocess's lifetime) have spawned and not yet closed. Sessions
    are returned most-recently-used first.

    Returns:
        {"ok": bool, "sessions": [
            {session_id, backend, task_slug, turn_count,
             created_at, last_used_at}, ...
        ], "error": str|None}
    """
    try:
        agent = _get_sub_developer()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize sub-Developer: {e}"
        _log_tool_error("developer_list", msg)
        return {"ok": False, "sessions": [], "error": msg}

    try:
        sessions = [
            {
                "session_id": s.id,
                "backend": s.backend,
                "task_slug": s.task_slug,
                "turn_count": s.turn_count,
                "created_at": s.created_at,
                "last_used_at": s.last_used_at,
            }
            for s in agent.list_sessions()
        ]
    except Exception as e:  # noqa: BLE001
        msg = f"list_sessions failed: {e}"
        _log_tool_error("developer_list", msg)
        return {"ok": False, "sessions": [], "error": msg}

    return {"ok": True, "sessions": sessions, "error": None}


@mcp.tool()
def developer_close(session_id: str) -> Dict[str, Any]:
    """Close a peer session.

    Idempotent — closing an already-closed (or never-existed) session
    returns ok=True with closed=False. Closed sessions move to
    `data/developer-sub/<task_slug>/_archive/` per Foci's session-
    retention rule (never hard-delete; archive for postmortems).

    Always call this when you're done with a peer so the registry
    doesn't accumulate orphan sessions.

    Args:
        session_id: The id returned by developer_spawn.

    Returns:
        {"ok": bool, "closed": bool, "error": str|None}
    """
    try:
        agent = _get_sub_developer()
    except Exception as e:  # noqa: BLE001
        msg = f"failed to initialize sub-Developer: {e}"
        _log_tool_error("developer_close", msg)
        return {"ok": False, "closed": False, "error": msg}

    # close_session is idempotent (pop with default), but we want to
    # report whether anything actually happened. The lock makes the
    # existed-then-close pair atomic — without it, two parallel close
    # calls on the same id can both observe `existed=True` (or both
    # observe `existed=False` after a third call closed it), producing
    # inconsistent `closed` values across the racing responses.
    try:
        with _sub_developer_lock:
            existed = any(
                s.id == session_id for s in agent.list_sessions()
            )
            agent.close_session(session_id)
    except Exception as e:  # noqa: BLE001
        msg = f"close_session failed: {e}"
        _log_tool_error("developer_close", msg)
        return {"ok": False, "closed": False, "error": msg}

    return {"ok": True, "closed": existed, "error": None}


# ---------------------------------------------------------------------------
# Shutdown: archive sub-sessions before the subprocess exits
# ---------------------------------------------------------------------------


def _close_all_sub_sessions() -> int:
    """Archive every active peer session before this MCP subprocess
    exits.

    Without this, sub-sessions accumulate forever in
    `data/developer-sub/<task_slug>/` whenever the model forgets to
    call `developer_close`. Walks the registry and applies the same
    archive-on-close contract every other path uses (move to
    `_archive/`, never delete — Foci's session-retention rule).

    Per-session failures are logged but don't strand the rest: we
    iterate over a snapshot of session ids, and a raise from one
    `close_session` call is caught so subsequent ids still get a
    chance. Returns the count of sessions successfully closed
    (best effort).

    Idempotent: a second call finds an empty registry and returns 0.
    Tolerates `_sub_developer is None` (no tool ever fired in this
    subprocess).
    """
    if _sub_developer is None:
        return 0
    closed = 0
    with _sub_developer_lock:
        # Snapshot ids first — close_session mutates the registry, and
        # we don't want the iterator to skip entries.
        sids = [s.id for s in _sub_developer.list_sessions()]
        for sid in sids:
            try:
                _sub_developer.close_session(sid)
                closed += 1
            except Exception as e:  # noqa: BLE001 — best-effort cleanup
                _log_tool_error(
                    "shutdown_close",
                    f"failed to archive {sid}: {e}",
                )
    return closed


def _install_shutdown_hooks() -> None:
    """Wire atexit + SIGTERM so sub-sessions are archived on shutdown.

    Three exit paths matter:
    - Clean exit (parent closes our stdin → mcp.run returns → main's
      finally fires): both finally and atexit run; the second call is
      a no-op since the registry is already empty.
    - Unhandled exception inside mcp.run: main's finally fires, then
      atexit fires during interpreter teardown.
    - SIGTERM: the default handler kills the process without running
      atexit. Our handler runs cleanup synchronously and calls
      `os._exit` directly — see below for why.

    SIGINT is already covered — Python raises KeyboardInterrupt, which
    propagates out of mcp.run(); main's finally + atexit then fire.

    SIGKILL and `os._exit` from elsewhere are fundamentally not
    catchable. Sessions in those cases stay active on disk; rehydration
    on the next boot will pick them up.

    Why `os._exit` for SIGTERM (not `sys.exit`): FastMCP's stdio
    transport uses anyio task groups under the asyncio loop. When a
    Python signal handler raises SystemExit, anyio catches it inside
    its TaskGroup machinery as a `BaseExceptionGroup('unhandled errors
    in a TaskGroup', [SystemExit(...)])` and stalls the loop's
    shutdown — the process stays alive past SIGTERM. Empirically
    verified on Python 3.11 + anyio 4.x. Running cleanup directly in
    the handler and calling `os._exit` sidesteps that mess.
    """
    atexit.register(_close_all_sub_sessions)

    def _sigterm_handler(signum: int, frame: Any) -> None:
        try:
            _close_all_sub_sessions()
        finally:
            # 128 + signum is the conventional shell exit code for
            # signal-terminated processes. os._exit because anyio's
            # task group catches SystemExit and stalls — see the
            # docstring above.
            os._exit(128 + signum)

    try:
        signal.signal(signal.SIGTERM, _sigterm_handler)
    except (ValueError, AttributeError, OSError):
        # SIGTERM unavailable (Windows, restricted env, signal module
        # called from a non-main thread). atexit still covers clean
        # exits — that's better than nothing.
        pass


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MCP server over stdio. Blocks until the parent (Claude
    Code) closes the pipes.

    Wraps mcp.run in try/finally so sub-sessions are archived even
    when the server loop raises. atexit covers the same ground for
    paths that bypass main's finally (early SystemExit before we get
    here, or interpreter teardown after main returns) — both running
    is fine; the second call is a no-op.
    """
    _install_shutdown_hooks()
    try:
        mcp.run(transport="stdio")
    finally:
        _close_all_sub_sessions()


if __name__ == "__main__":
    main()
