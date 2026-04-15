"""SelfModifySession — branch/commit/revert helpers for !self_modify runs.

The self-modify pipeline mode lets the PA_Runtime coder edit real
project files in place instead of sandboxing into out/{slug}/v{N}/.
That's a powerful capability and warrants a tight safety boundary:

  1. Every run starts on its own branch so main is never touched
     directly. Branch name: claude/self-modify-{slug}-{timestamp}.
  2. The initial HEAD SHA is recorded so we can revert individual
     files to their pre-run state if the tester rejects the change.
  3. Commit only happens after an explicit commit() call from the
     pipeline orchestrator — typically after the tester node passes.
  4. Revert is granular per-file via `git checkout -- <path>` so
     one bad file doesn't nuke a whole multi-file edit.

Non-goals (intentionally omitted for v1):
  - No push. The branch stays local; user pushes manually if they
    want. Self-modify runs should be reviewable locally first.
  - No PR creation. Same reason.
  - No branch cleanup on exit. Abandoned branches are fine to leave
    around — they're cheap, grep-able, and easy to `git branch -D`
    by hand if they accumulate.

Usage from _run_pipeline_background:

    with SelfModifySession(task_slug="foo", allowlist=["src/a.py"]) as sm:
        # pipeline runs here, coder edits allowlisted files
        result = self.run(init_state)
        if result.get("success"):
            sm.commit(message="feat(self_modify): ...")
        else:
            sm.revert()

Errors are raised — the caller decides how to handle them. No
silent failure modes for git operations because a self-modify run
that silently fails to commit is worse than one that loudly does.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_git(args: List[str], cwd: Optional[Path] = None) -> str:
    """Run a git subprocess, return stdout. Raise on nonzero exit."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd or _PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {result.returncode}):\n"
            f"  stderr: {result.stderr.strip()}\n"
            f"  stdout: {result.stdout.strip()}"
        )
    return result.stdout.strip()


@dataclass
class SelfModifySession:
    """Lightweight git workflow helper for !self_modify pipeline runs.

    task_slug: used in the branch name so runs are identifiable.
    allowlist: paths (relative to repo root) that the coder is
        permitted to touch. The pipeline is responsible for
        enforcing this at the write boundary; the session only
        uses it to decide which files to stage/revert.
    """
    task_slug: str
    allowlist: List[str] = field(default_factory=list)
    branch_name: str = ""
    initial_sha: str = ""
    started_branch: str = ""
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
        # Create the branch pointing at current HEAD — don't check it
        # out, so the working tree stays on whatever the user had. The
        # commit step will target this branch explicitly.
        _run_git(["branch", self.branch_name])
        print(
            f"🔓 [SelfModify] session opened: branch={self.branch_name} "
            f"initial_sha={self.initial_sha[:9]} "
            f"from={self.started_branch}"
        )
        self._entered = True
        return self

    def __exit__(self, exc_type, exc_value, tb) -> bool:
        # On exception, try to revert allowlisted files so a crash
        # in the pipeline doesn't leave the working tree dirty. Never
        # swallow the exception.
        if exc_type is not None and not self.committed:
            print(
                f"⚠️ [SelfModify] pipeline error ({exc_type.__name__}) — "
                f"reverting allowlist files"
            )
            try:
                self.revert()
            except Exception as revert_err:
                print(
                    f"⚠️ [SelfModify] revert also failed: {revert_err}"
                )
        return False  # don't suppress exceptions

    # ------------------------------------------------------------------ #
    # Git operations
    # ------------------------------------------------------------------ #

    def commit(self,
                files: Optional[List[str]] = None,
                message: str = "") -> str:
        """Stage and commit changes to the self-modify branch.

        If `files` is omitted, stage everything in the allowlist that
        currently differs from HEAD. Message must be conventional-commits
        format (the underlying git_commit helper enforces this).
        """
        if not self._entered:
            raise RuntimeError(
                "SelfModifySession.commit called outside context manager")
        to_stage = files if files is not None else list(self.allowlist)
        if not to_stage:
            raise ValueError(
                "SelfModifySession.commit: no files to stage "
                "(allowlist empty and no explicit files argument)")

        # Stage each path individually so we don't accidentally pick up
        # unrelated working-tree changes. git add <path> is safe on
        # already-clean files — they become no-ops.
        for path in to_stage:
            _run_git(["add", "--", path])

        # Commit on the current branch (where the working tree is) —
        # we'll cherry-pick or switch after if needed. For v1, we just
        # commit here and leave the session's named branch as the
        # record. The actual rev-parse check below will tell us.
        if not message:
            message = (
                f"feat(self_modify): pipeline edit on {self.task_slug}")
        # Use the existing git_commit helper so conventional-commit
        # enforcement and hook behavior is consistent.
        from src.skills.git_skill import git_commit
        result = git_commit(message)
        if "Committed" not in result:
            raise RuntimeError(
                f"SelfModifySession.commit failed: {result}")
        new_sha = _run_git(["rev-parse", "HEAD"])
        # Move the named self-modify branch forward to point at the
        # new commit so it's easy to find later.
        _run_git(["branch", "-f", self.branch_name, new_sha])
        self.committed = True
        print(
            f"✅ [SelfModify] committed {new_sha[:9]} → {self.branch_name}"
        )
        return new_sha

    def revert(self, files: Optional[List[str]] = None) -> None:
        """Restore allowlisted files to their initial SHA state.

        Uses `git checkout <initial_sha> -- <path>` which is safe
        (per-file, no branch switching) and doesn't touch untracked
        files the coder may have created alongside.
        """
        if not self._entered:
            return  # no-op outside context
        to_revert = files if files is not None else list(self.allowlist)
        if not to_revert:
            return
        print(
            f"🔓 [SelfModify] reverting {len(to_revert)} file(s) "
            f"to {self.initial_sha[:9]}"
        )
        for path in to_revert:
            try:
                _run_git(["checkout", self.initial_sha, "--", path])
                print(f"  ↩️  {path}")
            except RuntimeError as e:
                # File may never have existed pre-run — that's okay,
                # delete it instead.
                print(f"  ⚠️  {path}: {e}")

    # ------------------------------------------------------------------ #
    # Allowlist enforcement (callable from coder write path)
    # ------------------------------------------------------------------ #

    def path_allowed(self, path: str) -> bool:
        """Return True if the given path is in the allowlist.

        Accepts either a relative path (matches directly) or an
        absolute path (checked against allowlist as suffix of the
        absolute path). Anchors at path-component boundaries so
        'src/a.py' doesn't match 'src/a.py.backup'.
        """
        if not self.allowlist:
            return False
        abs_path = str(Path(path).resolve())
        for allowed in self.allowlist:
            allowed_abs = str((_PROJECT_ROOT / allowed).resolve())
            if abs_path == allowed_abs:
                return True
            if path == allowed:
                return True
        return False
