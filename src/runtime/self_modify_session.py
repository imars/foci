"""SelfModifySession — worktree-isolated branch/commit for !self_modify runs.

The self-modify pipeline mode lets the PA_Runtime coder edit real
project files in place. Increment 2 proved the plumbing works but
surfaced a critical safety bug: commits landed on main because the
session created a branch without checking it out, so git_commit()
targeted the main working tree.

Increment 3 fixes this by creating a dedicated **git worktree** for
each session. Every self-modify run gets:

  1. A fresh branch pointing at the initial HEAD
  2. A fresh worktree at `.claude/worktrees/self-modify-{slug}-{ts}/`
     checked out to that branch
  3. All edits flow through the worktree path, never the main repo
  4. Commits land on the session's branch in the worktree — main
     is never touched
  5. Post-run, the worktree is left intact for user review by
     default. Set `cleanup=True` to remove it automatically.

This lets multiple self-modify runs happen concurrently without
interfering with each other or with main, and guarantees that a
botched run can never corrupt main's working tree.

Usage:

    session = SelfModifySession(task_slug="foo", allowlist=["src/a.py"])
    with session:
        # Coder must write to session.worktree_path / file, NOT repo root
        (session.worktree_path / "src/a.py").write_text(new_content)
        session.commit(message="feat: ...")
    # After exit, branch + worktree exist. User reviews and merges.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_WORKTREE_PARENT = _PROJECT_ROOT / ".claude" / "worktrees"


def _run_git(args: List[str], cwd: Optional[Path] = None) -> str:
    """Run a git subprocess, return stdout. Raise on nonzero exit."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd or _PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} (cwd={cwd or _PROJECT_ROOT}) "
            f"failed (exit {result.returncode}):\n"
            f"  stderr: {result.stderr.strip()}\n"
            f"  stdout: {result.stdout.strip()}"
        )
    return result.stdout.strip()


@dataclass
class SelfModifySession:
    """Worktree-isolated git session for !self_modify pipeline runs.

    task_slug: used in the branch and worktree directory names.
    allowlist: repo-relative paths the coder is permitted to edit.
        Enforcement is the caller's responsibility (the session only
        uses this for the commit stage list).
    cleanup: if True, __exit__ removes the worktree and branch on
        clean exit. Default False leaves them for user review.
    """
    task_slug: str
    allowlist: List[str] = field(default_factory=list)
    cleanup: bool = False
    branch_name: str = ""
    initial_sha: str = ""
    started_branch: str = ""
    worktree_path: Optional[Path] = None
    committed: bool = False
    _entered: bool = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "SelfModifySession":
        self.started_branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        self.initial_sha = _run_git(["rev-parse", "HEAD"])
        ts = int(time.time())
        safe_slug = "".join(
            c if c.isalnum() or c in "-_" else "-" for c in self.task_slug
        )[:40].strip("-") or "run"
        self.branch_name = f"claude/self-modify-{safe_slug}-{ts}"

        # Worktree parent must exist
        _WORKTREE_PARENT.mkdir(parents=True, exist_ok=True)
        self.worktree_path = _WORKTREE_PARENT / f"self-modify-{safe_slug}-{ts}"

        # `git worktree add -b <branch> <path> <ref>` creates both
        # the branch and the worktree in one operation, starting
        # from the given ref (main's current HEAD).
        _run_git([
            "worktree", "add", "-b", self.branch_name,
            str(self.worktree_path), self.initial_sha,
        ])

        print(
            f"🔓 [SelfModify] worktree session opened: "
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

        # On exception with no commit, the worktree just stays with
        # any partial edits — user can inspect. We don't try to
        # "revert" because the worktree is isolated from main already.
        if exc_type is not None and not self.committed:
            print(
                f"⚠️ [SelfModify] pipeline error ({exc_type.__name__}) — "
                f"worktree left at {self.worktree_path} for inspection"
            )

        # Optional cleanup: remove the worktree (and its branch if
        # not committed). User can always `git worktree remove
        # <path>` and `git branch -D <name>` manually later.
        if self.cleanup:
            try:
                _run_git(
                    ["worktree", "remove", "--force", str(self.worktree_path)])
                print(
                    f"🧹 [SelfModify] removed worktree {self.worktree_path}")
                # Only delete the branch if nothing was committed;
                # otherwise preserve it for review.
                if not self.committed:
                    try:
                        _run_git(["branch", "-D", self.branch_name])
                    except Exception:
                        pass
            except Exception as e:
                print(f"⚠️ [SelfModify] cleanup failed: {e}")

        return False  # never suppress exceptions

    # ------------------------------------------------------------------ #
    # Git operations (all scoped to the worktree)
    # ------------------------------------------------------------------ #

    def commit(self,
                files: Optional[List[str]] = None,
                message: str = "") -> str:
        """Stage and commit changes in the worktree.

        If `files` is omitted, stages everything in the allowlist.
        The commit lands on the session's branch because the
        worktree's HEAD IS the session's branch — no branch
        switching, no race with main.
        """
        if not self._entered:
            raise RuntimeError(
                "SelfModifySession.commit called outside context manager")
        if self.worktree_path is None:
            raise RuntimeError(
                "SelfModifySession.commit: worktree_path not set")

        to_stage = files if files is not None else list(self.allowlist)
        if not to_stage:
            raise ValueError(
                "SelfModifySession.commit: no files to stage "
                "(allowlist empty and no explicit files argument)")

        # Stage each allowlisted path from the worktree's perspective
        for path in to_stage:
            _run_git(["add", "--", path], cwd=self.worktree_path)

        if not message:
            message = (
                f"feat(self_modify): pipeline edit on {self.task_slug}")

        # Commit in the worktree. This lands on the session's branch
        # because the worktree has that branch checked out.
        _run_git(
            ["commit", "-m", message],
            cwd=self.worktree_path,
        )
        new_sha = _run_git(
            ["rev-parse", "HEAD"], cwd=self.worktree_path)
        self.committed = True
        print(
            f"✅ [SelfModify] committed {new_sha[:9]} → {self.branch_name} "
            f"(worktree {self.worktree_path})"
        )
        return new_sha

    def revert(self, files: Optional[List[str]] = None) -> None:
        """Reset allowlisted files in the worktree to the initial SHA.

        Used when the tester rejects the edit. Since everything is
        isolated in the worktree, "revert" just means restoring the
        files there — main is never affected.
        """
        if not self._entered or self.worktree_path is None:
            return
        to_revert = files if files is not None else list(self.allowlist)
        if not to_revert:
            return
        print(
            f"🔓 [SelfModify] reverting {len(to_revert)} file(s) in "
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
    # Allowlist enforcement helpers
    # ------------------------------------------------------------------ #

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a repo-relative path to an absolute path inside the
        worktree. The coder's write path should always route through
        this instead of constructing paths from the project root.
        """
        if self.worktree_path is None:
            raise RuntimeError("resolve_path called before session entry")
        return (self.worktree_path / rel_path).resolve()

    def path_allowed(self, path: str) -> bool:
        """Return True if the given repo-relative path is in the allowlist."""
        if not self.allowlist:
            return False
        return path in self.allowlist
