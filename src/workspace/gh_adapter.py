"""gh_adapter — thin wrappers around gh CLI and git remote operations.

All calls are scoped to a Workspace's checkout (cwd=workspace.root or the
task-specific worktree). Loki never stores credentials — auth piggy-backs
on the host user's `gh auth login` state and SSH agent.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.workspace.workspace_store import Workspace


def _run(cmd: List[str], cwd: Path, timeout: int = 60) -> str:
    """Run a subprocess and return stdout; raise with stderr on failure."""
    result = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} (cwd={cwd}) failed "
            f"(exit {result.returncode}):\n"
            f"  stderr: {result.stderr.strip()}"
        )
    return result.stdout


# ---------------------------------------------------------------------- #
# Upstream / git-level
# ---------------------------------------------------------------------- #

def fetch_origin(ws: Workspace) -> None:
    """git fetch origin in the workspace checkout."""
    _run(["git", "fetch", "origin", "--prune"],
         cwd=Path(ws.root), timeout=120)


def list_upstream_commits(ws: Workspace, limit: int = 20) -> List[Dict[str, Any]]:
    """Return recent commits on origin/<default_branch>.

    Fetches first so the view is fresh. Each commit dict has sha,
    short_sha, author, date (ISO), and subject.
    """
    fetch_origin(ws)
    ref = f"origin/{ws.default_branch}"
    fmt = "%H%x1f%h%x1f%an%x1f%aI%x1f%s"
    out = _run(
        ["git", "log", ref, f"-{limit}", f"--pretty=format:{fmt}"],
        cwd=Path(ws.root),
        timeout=30,
    )
    commits: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = line.split("\x1f")
        if len(parts) != 5:
            continue
        commits.append({
            "sha": parts[0],
            "short_sha": parts[1],
            "author": parts[2],
            "date": parts[3],
            "subject": parts[4],
        })
    return commits


def push_branch(ws: Workspace, branch: str, remote: str = "origin") -> str:
    """Push a branch upstream. Must exist as a local branch in ws.root."""
    return _run(
        ["git", "push", "-u", remote, branch],
        cwd=Path(ws.root),
        timeout=300,
    )


# ---------------------------------------------------------------------- #
# gh CLI
# ---------------------------------------------------------------------- #

def _gh_json(args: List[str], cwd: Path,
              timeout: int = 60) -> Any:
    """Run a gh command and parse JSON stdout."""
    raw = _run(["gh", *args], cwd=cwd, timeout=timeout)
    if not raw.strip():
        return []
    return json.loads(raw)


def list_issues(ws: Workspace, limit: int = 30) -> List[Dict[str, Any]]:
    return _gh_json(
        ["issue", "list",
         "--limit", str(limit),
         "--json", "number,title,state,author,createdAt,url,labels"],
        cwd=Path(ws.root),
    )


def list_prs(ws: Workspace, limit: int = 30) -> List[Dict[str, Any]]:
    prs = _gh_json(
        ["pr", "list",
         "--limit", str(limit),
         "--json",
         "number,title,state,author,createdAt,url,headRefName,isDraft"],
        cwd=Path(ws.root),
    )
    # Annotate each PR with its latest CI status if available.
    for pr in prs:
        try:
            runs = ci_status_for_branch(
                ws, pr.get("headRefName") or "", limit=1)
            pr["latest_run"] = runs[0] if runs else None
        except Exception:
            pr["latest_run"] = None
    return prs


def ci_status_for_branch(ws: Workspace, branch: str,
                           limit: int = 5) -> List[Dict[str, Any]]:
    """gh run list --branch <branch> — returns recent Actions runs."""
    if not branch:
        return []
    return _gh_json(
        ["run", "list",
         "--branch", branch,
         "--limit", str(limit),
         "--json",
         "databaseId,status,conclusion,workflowName,url,createdAt"],
        cwd=Path(ws.root),
    )


def create_pr(ws: Workspace, branch: str, title: str, body: str,
               base: Optional[str] = None) -> str:
    """gh pr create. Returns the PR URL on success.

    The caller is responsible for having pushed the branch upstream first
    (the push endpoint is separate so the UI can gate each step).
    """
    args = ["pr", "create",
            "--head", branch,
            "--title", title,
            "--body", body]
    if base:
        args += ["--base", base]
    raw = _run(["gh", *args], cwd=Path(ws.root), timeout=120)
    # gh prints the PR URL as the last non-empty line.
    for line in reversed(raw.strip().splitlines()):
        line = line.strip()
        if line.startswith("http"):
            return line
    return raw.strip()
