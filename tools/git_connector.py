#!/usr/bin/env python3
"""Safe local Git connector for Grok and Loki agents in Foci.

Priority: Enable Grok to directly connect to and operate on local Git repos
with safety guardrails (allowlist + read-heavy defaults).

Usage from Grok / Loki:
    from tools.git_connector import git_status, git_diff, git_log
    print(git_status("."))
"""

import subprocess
from pathlib import Path
from typing import List, Optional

# Customize this allowlist for your environment
ALLOWED_REPOS: set[str] = {
    str(Path("/home/workdir").resolve()),
    str(Path.home() / "foci"),
    # Add your local Foci clone path here
}


def _run_git(args: List[str], repo: str) -> str:
    """Run git safely inside allowed repo only."""
    repo_path = Path(repo).resolve()
    if str(repo_path) not in ALLOWED_REPOS:
        raise PermissionError(
            f"Repo '{repo}' not in ALLOWED_REPOS. Add it for safety."
        )
    result = subprocess.run(
        ["git", "-C", str(repo_path)] + args,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def git_status(repo: str = ".") -> str:
    """Short status. Safe read operation."""
    return _run_git(["status", "--short", "--branch"], repo)


def git_diff(repo: str = ".", path: Optional[str] = None) -> str:
    """Show diff. Optional path filter."""
    args = ["diff"]
    if path:
        args.append("--", path)
    return _run_git(args, repo)


def git_log(repo: str = ".", max_count: int = 10) -> str:
    """Recent commits."""
    return _run_git(["log", f"--oneline", f"-n{max_count}"], repo)


def git_branch(repo: str = ".") -> str:
    """Current branch."""
    return _run_git(["branch", "--show-current"], repo)


if __name__ == "__main__":
    import sys
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    print("=== git status ===")
    print(git_status(repo))
    print("\n=== git branch ===")
    print(git_branch(repo))
