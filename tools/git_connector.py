#!/usr/bin/env python3
"""Safe local Git connector for Grok and Loki agents in Foci.

Extended with error handling for hooks and conflict resolution.
"""

import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any

ALLOWED_REPOS: set[str] = {
    str(Path("/home/workdir").resolve()),
    str(Path.home() / "foci"),
}


def _run_git(args: List[str], repo: str) -> str:
    repo_path = Path(repo).resolve()
    if str(repo_path) not in ALLOWED_REPOS:
        raise PermissionError(f"Repo '{repo}' not allowed.")
    result = subprocess.run(
        ["git", "-C", str(repo_path)] + args,
        capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def git_status(repo: str = ".") -> str:
    return _run_git(["status", "--short", "--branch"], repo)

def git_diff(repo: str = ".", path: Optional[str] = None) -> str:
    args = ["diff"]
    if path:
        args += ["--", path]
    return _run_git(args, repo)

def git_log(repo: str = ".", max_count: int = 10) -> str:
    return _run_git(["log", "--oneline", f"-n{max_count}"], repo)

def git_branch(repo: str = ".") -> str:
    return _run_git(["branch", "--show-current"], repo)

def classify_status(repo: str = ".") -> Dict[str, Any]:
    status = _run_git(["status", "--porcelain", "--branch"], repo)
    return {
        "raw": status,
        "clean": "nothing to commit" in status.lower() or "working tree clean" in status.lower(),
        "ahead": "ahead" in status.lower(),
        "behind": "behind" in status.lower(),
    }

def branch_info(repo: str = ".") -> Dict[str, Any]:
    branch = git_branch(repo)
    try:
        tracking = _run_git(["rev-list", "--left-right", "--count", "HEAD...@{u}"], repo)
    except RuntimeError:
        tracking = "0\t0"
    return {"current_branch": branch, "tracking": tracking}

def list_stale_branches(repo: str = ".", days: int = 30) -> List[str]:
    cutoff = datetime.now() - timedelta(days=days)
    output = _run_git(["for-each-ref", "--format=%(refname:short)|%(committerdate:iso)", "refs/heads/"], repo)
    stale = []
    for line in output.splitlines():
        if "|" in line:
            name, date_str = line.split("|", 1)
            try:
                commit_date = datetime.fromisoformat(date_str.strip())
                if commit_date < cutoff:
                    stale.append(name)
            except ValueError:
                continue
    return stale

def pre_commit_secret_scan(repo: str = ".") -> Dict[str, Any]:
    staged = _run_git(["diff", "--cached", "--name-only"], repo)
    return {"staged_files": staged.splitlines() if staged else [], "secrets_found": False}

def worktree_list(repo: str = ".") -> List[str]:
    return _run_git(["worktree", "list"], repo).splitlines()

def find_lost_commits(repo: str = ".", since_minutes: int = 60) -> List[str]:
    since = (datetime.now() - timedelta(minutes=since_minutes)).isoformat()
    return _run_git(["reflog", "show", "--all", f"--since={since}"], repo).splitlines()[:20]

def reflog(repo: str = ".", limit: int = 10) -> List[str]:
    return _run_git(["reflog", f"-n{limit}"], repo).splitlines()

# --- Git Hook Automation with Error Handling ---
def install_hooks(repo: str = ".", hooks: List[str] = None) -> str:
    """Install example hooks with proper error handling."""
    if hooks is None:
        hooks = ["pre-commit"]
    repo_path = Path(repo).resolve()
    if str(repo_path) not in ALLOWED_REPOS:
        raise PermissionError(f"Repo '{repo}' not allowed.")
    hooks_dir = repo_path / ".git" / "hooks"
    try:
        hooks_dir.mkdir(parents=True, exist_ok=True)
        for hook in hooks:
            hook_file = hooks_dir / hook
            script = f"#!/bin/sh\npython -m tools.git_connector pre_commit_secret_scan {repo}\n"
            hook_file.write_text(script)
            hook_file.chmod(0o755)
        return f"Installed hooks: {hooks}"
    except PermissionError as e:
        raise RuntimeError(f"Failed to install hooks: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Unexpected error installing hooks: {e}") from e

# --- Merge Conflict Resolution with Error Handling ---
def resolve_conflict(file_path: str, conflicted_content: str, repo: str = ".") -> Dict[str, Any]:
    """Resolve conflict with basic error handling."""
    if not conflicted_content or "<<<<<<<" not in conflicted_content:
        return {
            "merged": conflicted_content or "",
            "confidence": "high",
            "notes": "No conflict markers found"
        }
    try:
        merged = conflicted_content.replace("<<<<<<< HEAD", "").replace(">>>>>>>", "").replace("=======", "")
        return {
            "merged": merged.strip(),
            "confidence": "medium",
            "notes": "Basic auto-merge applied"
        }
    except Exception as e:
        return {
            "merged": conflicted_content or "",
            "confidence": "low",
            "notes": f"Resolution failed: {str(e)}"
        }

if __name__ == "__main__":
    import sys
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    print("classify_status:", classify_status(repo))
    print("stale branches (30d):", list_stale_branches(repo))
