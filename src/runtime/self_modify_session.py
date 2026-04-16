"""SelfModifySession — worktree-isolated branch/commit for !self_modify runs.

Historically this class carried the full worktree-isolation logic for
Increment 3 of the self-modify pipeline. That logic has been generalized
into src.workspace.workspace_session.WorkspaceSession so it can be
reused by arbitrary workspace-bound sessions.

SelfModifySession is now a thin factory that:
  1. Pins the repo root to Loki's own source tree
  2. Uses the historical "claude/self-modify" branch prefix
  3. Enforces a non-empty allowlist — editing Loki itself still
     requires an explicit list of files, which is the safety contract
     the !self_modify proactivity-3 gate was built around.

For editing other codebases, use WorkspaceSession directly with the
workspace's repo_root.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from src.workspace.workspace_session import WorkspaceSession


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def SelfModifySession(
    task_slug: str,
    allowlist: List[str],
    cleanup: bool = False,
) -> WorkspaceSession:
    """Create a worktree session scoped to Loki's own repo.

    Raises ValueError if allowlist is empty — editing Loki without an
    explicit file list is unsafe and the !self_modify proactivity-3
    gate depends on this check.
    """
    if not allowlist:
        raise ValueError(
            "SelfModifySession requires a non-empty allowlist — "
            "editing Loki's own source tree without an explicit "
            "file list is unsafe.")
    return WorkspaceSession(
        repo_root=_PROJECT_ROOT,
        task_slug=task_slug,
        allowlist=list(allowlist),
        branch_prefix="claude/self-modify",
        cleanup=cleanup,
    )
