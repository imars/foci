"""WorkspaceSession — worktree-isolated branch/commit for pipeline edits.

Generalization of SelfModifySession (src/runtime/self_modify_session.py,
Increment 3): instead of hardcoding Loki's own repo as the target, this
class takes an arbitrary `repo_root` (the main checkout of a Workspace)
and creates a dedicated git worktree for each pipeline task.

Every task in a workspace-bound session gets:
  1. A fresh branch pointing at the workspace checkout's current HEAD
  2. A fresh worktree at `<repo_root>/.claude/worktrees/loki-{slug}-{ts}/`
     checked out to that branch
  3. All edits route through the worktree path — the main checkout is
     never touched
  4. Commits land on the session's branch in the worktree
  5. Post-run, the worktree is left intact for user review by default

The allowlist is now optional. When omitted, the coder can write any file
in the repo and the session records touched files dynamically via
`record_touched(rel_path)`, which are then staged at commit time.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _run_git(args: List[str], cwd: Path, timeout: int = 60) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} (cwd={cwd}) "
            f"failed (exit {result.returncode}):\n"
            f"  stderr: {result.stderr.strip()}\n"
            f"  stdout: {result.stdout.strip()}"
        )
    return result.stdout.strip()


@dataclass
class WorkspaceSession:
    """Worktree-isolated git session over an arbitrary repo root.

    repo_root: absolute path to the main checkout (the workspace).
    task_slug: used in branch + worktree directory names.
    allowlist: optional repo-relative paths the coder may edit. If empty,
        any file is permitted and touched files are tracked dynamically.
    branch_prefix: namespace for the created branch. Defaults to
        "claude/loki" for workspace runs; SelfModifySession overrides this
        to "claude/self-modify".
    cleanup: if True, __exit__ removes worktree and branch on clean exit.
    """
    repo_root: Path
    task_slug: str
    allowlist: List[str] = field(default_factory=list)
    branch_prefix: str = "claude/loki"
    cleanup: bool = False

    branch_name: str = ""
    initial_sha: str = ""
    started_branch: str = ""
    worktree_path: Optional[Path] = None
    touched: List[str] = field(default_factory=list)
    committed: bool = False
    _entered: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.repo_root, str):
            self.repo_root = Path(self.repo_root)
        self.repo_root = self.repo_root.expanduser().resolve()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "WorkspaceSession":
        self.started_branch = _run_git(
            ["rev-parse", "--abbrev-ref", "HEAD"], cwd=self.repo_root)
        self.initial_sha = _run_git(
            ["rev-parse", "HEAD"], cwd=self.repo_root)
        ts = int(time.time())
        safe_slug = "".join(
            c if c.isalnum() or c in "-_" else "-" for c in self.task_slug
        )[:40].strip("-") or "run"
        slug_with_ts = f"{safe_slug}-{ts}"
        self.branch_name = f"{self.branch_prefix}-{slug_with_ts}"

        worktree_parent = self.repo_root / ".claude" / "worktrees"
        worktree_parent.mkdir(parents=True, exist_ok=True)
        self.worktree_path = worktree_parent / f"loki-{slug_with_ts}"

        _run_git(
            [
                "worktree", "add", "-b", self.branch_name,
                str(self.worktree_path), self.initial_sha,
            ],
            cwd=self.repo_root,
        )

        print(
            f"🪓 [Workspace] worktree opened: "
            f"repo={self.repo_root} "
            f"branch={self.branch_name} "
            f"initial_sha={self.initial_sha[:9]} "
            f"from={self.started_branch} "
            f"worktree={self.worktree_path}"
        )
        self._entered = True
        return self

    def __exit__(self, exc_type, exc_value, tb) -> bool:
        if not self._entered:
            return False

        if exc_type is not None and not self.committed:
            print(
                f"⚠️ [Workspace] pipeline error "
                f"({exc_type.__name__ if exc_type else '?'}) — "
                f"worktree left at {self.worktree_path} for inspection"
            )

        if self.cleanup and self.worktree_path is not None:
            try:
                _run_git(
                    ["worktree", "remove", "--force", str(self.worktree_path)],
                    cwd=self.repo_root,
                )
                print(
                    f"🧹 [Workspace] removed worktree {self.worktree_path}")
                if not self.committed:
                    try:
                        _run_git(
                            ["branch", "-D", self.branch_name],
                            cwd=self.repo_root)
                    except Exception:
                        pass
            except Exception as e:
                print(f"⚠️ [Workspace] cleanup failed: {e}")

        return False  # never suppress exceptions

    # ------------------------------------------------------------------ #
    # Git operations (all scoped to the worktree)
    # ------------------------------------------------------------------ #

    def commit(self, files: Optional[List[str]] = None,
                message: str = "") -> str:
        """Stage and commit changes in the worktree.

        Precedence for files to stage:
          1. explicit `files` arg if supplied
          2. self.touched if non-empty
          3. self.allowlist (legacy self_modify behavior)
        """
        if not self._entered or self.worktree_path is None:
            raise RuntimeError(
                "WorkspaceSession.commit called outside context manager")

        if files is not None:
            to_stage = list(files)
        elif self.touched:
            to_stage = list(dict.fromkeys(self.touched))  # dedupe
        else:
            to_stage = list(self.allowlist)

        if not to_stage:
            raise ValueError(
                "WorkspaceSession.commit: no files to stage "
                "(allowlist and touched both empty, and no files arg)")

        for path in to_stage:
            _run_git(["add", "--", path], cwd=self.worktree_path)

        if not message:
            message = f"feat(loki): pipeline edit on {self.task_slug}"

        _run_git(["commit", "-m", message], cwd=self.worktree_path)
        new_sha = _run_git(
            ["rev-parse", "HEAD"], cwd=self.worktree_path)
        self.committed = True
        print(
            f"✅ [Workspace] committed {new_sha[:9]} → {self.branch_name} "
            f"(worktree {self.worktree_path})"
        )
        return new_sha

    def revert(self, files: Optional[List[str]] = None) -> None:
        """Reset files in the worktree to the initial SHA."""
        if not self._entered or self.worktree_path is None:
            return
        if files is not None:
            to_revert = list(files)
        elif self.touched:
            to_revert = list(dict.fromkeys(self.touched))
        else:
            to_revert = list(self.allowlist)
        if not to_revert:
            return
        print(
            f"↩️ [Workspace] reverting {len(to_revert)} file(s) in "
            f"worktree to {self.initial_sha[:9]}"
        )
        for path in to_revert:
            try:
                _run_git(
                    ["checkout", self.initial_sha, "--", path],
                    cwd=self.worktree_path,
                )
                print(f"  ↩️  {path}")
            except RuntimeError as e:
                print(f"  ⚠️  {path}: {e}")

    # ------------------------------------------------------------------ #
    # Path helpers
    # ------------------------------------------------------------------ #

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a repo-relative path to an absolute path inside the worktree."""
        if self.worktree_path is None:
            raise RuntimeError("resolve_path called before session entry")
        return (self.worktree_path / rel_path).resolve()

    def record_touched(self, rel_path: str) -> None:
        """Record that the coder edited a repo-relative path in this session."""
        if rel_path and rel_path not in self.touched:
            self.touched.append(rel_path)

    def path_allowed(self, rel_path: str) -> bool:
        """Policy: empty allowlist means any file is allowed."""
        if not self.allowlist:
            return True
        return rel_path in self.allowlist
