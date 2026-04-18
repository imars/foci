"""Regression test for scoped git_commit staging.

Bug context: the pipeline once produced a commit whose message claimed
"implement tip-calculator.html" but which actually bundled unrelated
live edits from src/ and tests/, because `git_commit` unconditionally
called `repo.git.add(all=True)`. See commit 278a9a4 on the
unruffled-franklin-e0284b worktree for the original incident.

The fix: when `paths` is passed, only those paths are staged, so
concurrent edits elsewhere in the worktree stay out of the commit.
"""
from pathlib import Path

import git
import pytest

from src.skills.git_skill import git_commit


def _init_repo(tmp_path: Path) -> git.Repo:
    repo = git.Repo.init(tmp_path)
    repo.git.config("user.email", "test@example.com")
    repo.git.config("user.name", "Test")
    (tmp_path / "seed.txt").write_text("seed\n")
    repo.git.add("seed.txt")
    repo.index.commit("chore: seed")
    return repo


def test_scoped_paths_excludes_unrelated_dirty_files(tmp_path):
    repo = _init_repo(tmp_path)

    # Coder output under out/{slug}/v1/ — this is what we want committed.
    out_dir = tmp_path / "out" / "tip-calculator" / "v1"
    out_dir.mkdir(parents=True)
    (out_dir / "tip-calculator.html").write_text("<html/>")

    # Concurrent unrelated edits the user is making in src/ and tests/.
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "loki_planner.py").write_text("# unrelated in-progress edit\n")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_loki.py").write_text("# unrelated test edit\n")

    result = git_commit(
        "feat(foci): implement tip-calculator.html",
        repo_path=str(tmp_path),
        paths=["out/tip-calculator/"],
    )
    assert "Committed" in result, result

    files = list(repo.head.commit.stats.files.keys())
    assert files == ["out/tip-calculator/v1/tip-calculator.html"], files

    status = repo.git.status(short=True).splitlines()
    # The unrelated files must still be untracked after the commit —
    # git --short summarises whole untracked dirs as `?? src/`, so match
    # on the directory prefix.
    assert any(line.startswith("??") and "src/" in line for line in status), status
    assert any(line.startswith("??") and "tests/" in line for line in status), status


def test_scoped_paths_no_changes_reports_clean(tmp_path):
    _init_repo(tmp_path)
    result = git_commit(
        "feat(foci): noop",
        repo_path=str(tmp_path),
        paths=["out/"],
    )
    assert "No changes to commit" in result, result


def test_empty_paths_list_rejected(tmp_path):
    _init_repo(tmp_path)
    result = git_commit(
        "feat(foci): noop",
        repo_path=str(tmp_path),
        paths=[],
    )
    assert "paths list is empty" in result, result


def test_paths_none_preserves_legacy_sweep_behaviour(tmp_path):
    """Backward-compat: callers that pass no `paths` still get `add -A`."""
    repo = _init_repo(tmp_path)
    (tmp_path / "new_file.txt").write_text("hello\n")
    result = git_commit(
        "chore: sweep",
        repo_path=str(tmp_path),
    )
    assert "Committed" in result, result
    files = list(repo.head.commit.stats.files.keys())
    assert "new_file.txt" in files
