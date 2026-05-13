#!/usr/bin/env python3
"""Unit tests for tools/git_connector.py (mocked git)

Recommended Git mocking libraries:
- pytest-subprocess (best for declarative subprocess/git mocking)
- unittest.mock (current, zero-dependency, sufficient)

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
    mock_run.return_value = MagicMock(returncode=0, stdout="## main\n", stderr="")
    result = git_status(".")
    assert "## main" in result

def test_classify_status(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="## main\n", stderr="")
    result = classify_status(".")
    assert result["clean"] is True

def test_list_stale_branches(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="old-branch|2024-01-01T00:00:00+00:00\nmain|2026-05-13T00:00:00+00:00\n",
        stderr=""
    )
    stale = list_stale_branches(".", days=30)
    assert "old-branch" in stale

def test_worktree_list(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="/tmp/test abc123 [main]\n", stderr="")
    assert len(worktree_list(".")) == 1

def test_git_branch(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="main", stderr="")
    assert git_branch(".") == "main"

def test_pre_commit_secret_scan(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="file1.py\n", stderr="")
    result = pre_commit_secret_scan(".")
    assert len(result["staged_files"]) == 1

def test_reflog(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="abc123 HEAD@{0}: commit: initial\n", stderr="")
    assert len(reflog(".", limit=5)) == 1

def test_find_lost_commits(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="def456 HEAD@{1}: commit: lost\n", stderr="")
    assert len(find_lost_commits(".", since_minutes=60)) == 1

def test_permission_error_on_disallowed_repo():
    with pytest.raises(PermissionError):
        git_status("/tmp/not-allowed-repo")
