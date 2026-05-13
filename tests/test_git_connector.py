#!/usr/bin/env python3
"""Unit tests for tools/git_connector.py

Covers all methods required by git_expert.yaml integration.
Run with: pytest tests/test_git_connector.py -q
"""

import tempfile
import subprocess
from pathlib import Path
import pytest

from tools.git_connector import (
    git_status,
    classify_status,
    list_stale_branches,
    worktree_list,
    git_branch,
    pre_commit_secret_scan,
    find_lost_commits,
    reflog,
    ALLOWED_REPOS,
)


@pytest.fixture

def temp_git_repo():
    """Create a temporary git repo for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        # Temporarily allow this repo for testing
        original_allowed = ALLOWED_REPOS.copy()
        ALLOWED_REPOS.add(str(repo.resolve()))
        try:
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "README.md").write_text("test content")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "initial"], check=True)
            yield str(repo)
        finally:
            ALLOWED_REPOS.clear()
            ALLOWED_REPOS.update(original_allowed)


def test_git_status(temp_git_repo):
    status = git_status(temp_git_repo)
    assert "## master" in status or "## main" in status
    assert "nothing to commit" in status.lower() or status.strip() == ""

def test_classify_status(temp_git_repo):
    result = classify_status(temp_git_repo)
    assert result["clean"] is True
    assert "current_branch" not in result  # classify_status focuses on status

def test_list_stale_branches(temp_git_repo):
    stale = list_stale_branches(temp_git_repo, days=1)
    assert isinstance(stale, list)
    # In a fresh repo the only branch is not stale
    assert len(stale) == 0 or "master" in stale or "main" in stale

def test_worktree_list(temp_git_repo):
    worktrees = worktree_list(temp_git_repo)
    assert any("master" in w or "main" in w for w in worktrees)

def test_git_branch(temp_git_repo):
    branch = git_branch(temp_git_repo)
    assert branch in ("master", "main")

def test_pre_commit_secret_scan(temp_git_repo):
    result = pre_commit_secret_scan(temp_git_repo)
    assert "staged_files" in result
    assert isinstance(result["staged_files"], list)

def test_reflog(temp_git_repo):
    log = reflog(temp_git_repo, limit=5)
    assert len(log) >= 1
    assert "initial" in " ".join(log).lower()

def test_find_lost_commits(temp_git_repo):
    lost = find_lost_commits(temp_git_repo, since_minutes=60)
    assert isinstance(lost, list)
