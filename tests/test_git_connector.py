#!/usr/bin/env python3
"""Unit tests for tools/git_connector.py (mocked git)

Recommended Git mocking libraries:
- pytest-subprocess (best for declarative subprocess/git mocking)
- unittest.mock (current, zero-dependency, sufficient)
- GitPython + mock (if switching to high-level GitPython client)

Current implementation uses unittest.mock for speed and isolation.
"""

from unittest.mock import patch, MagicMock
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
)


@pytest.fixture
def mock_run():
    """Mock subprocess.run for all git calls."""
    with patch("tools.git_connector.subprocess.run") as mock:
        yield mock


def test_git_status(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="## main\n M modified.txt\n",
        stderr=""
    )
    result = git_status(".")
    assert "## main" in result
    assert mock_run.called

def test_classify_status(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="## main\n",
        stderr=""
    )
    result = classify_status(".")
    assert result["clean"] is True
    assert result["ahead"] is False

def test_list_stale_branches(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="old-branch 2024-01-01\nmain 2026-05-13\n",
        stderr=""
    )
    stale = list_stale_branches(".", days=30)
    assert "old-branch" in stale

def test_worktree_list(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="/tmp/test  abc123 [main]\n",
        stderr=""
    )
    worktrees = worktree_list(".")
    assert len(worktrees) == 1

def test_git_branch(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="main", stderr="")
    branch = git_branch(".")
    assert branch == "main"

def test_pre_commit_secret_scan(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="file1.py\nfile2.txt", stderr="")
    result = pre_commit_secret_scan(".")
    assert len(result["staged_files"]) == 2

def test_reflog(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="abc123 HEAD@{0}: commit: initial\n",
        stderr=""
    )
    log = reflog(".", limit=5)
    assert len(log) == 1

def test_find_lost_commits(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="def456 HEAD@{1}: commit: lost commit\n",
        stderr=""
    )
    lost = find_lost_commits(".", since_minutes=60)
    assert len(lost) == 1
