#!/usr/bin/env python3
"""Unit tests for tools/git_connector.py (mocked git)

Includes detailed mock assertions for new features.
"""

from unittest.mock import patch, MagicMock, call
import pytest
import tempfile
from pathlib import Path

from tools.git_connector import (
    git_status,
    classify_status,
    list_stale_branches,
    worktree_list,
    git_branch,
    pre_commit_secret_scan,
    find_lost_commits,
    reflog,
    install_hooks,
    resolve_conflict,
)


@pytest.fixture
def mock_run():
    with patch("tools.git_connector.subprocess.run") as mock:
        yield mock


def test_git_status(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="## main\n", stderr="")
    assert "## main" in git_status(".")

def test_classify_status(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="## main\n", stderr="")
    assert classify_status(".")["clean"] is True

def test_list_stale_branches(mock_run):
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="old|2024-01-01T00:00:00+00:00\nmain|2026-05-13T00:00:00+00:00\n",
        stderr=""
    )
    assert "old" in list_stale_branches(".", days=30)

def test_worktree_list(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="/tmp/test abc123 [main]\n", stderr="")
    assert len(worktree_list(".")) == 1

def test_git_branch(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="main", stderr="")
    assert git_branch(".") == "main"

def test_pre_commit_secret_scan(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="file.py\n", stderr="")
    assert len(pre_commit_secret_scan(".")["staged_files"]) == 1

def test_reflog(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="abc123 HEAD@{0}: commit\n", stderr="")
    assert len(reflog(".", limit=5)) == 1

def test_find_lost_commits(mock_run):
    mock_run.return_value = MagicMock(returncode=0, stdout="def456 HEAD@{1}: commit\n", stderr="")
    assert len(find_lost_commits(".", since_minutes=60)) == 1

def test_permission_error_on_disallowed_repo():
    with pytest.raises(PermissionError):
        git_status("/tmp/not-allowed")

# --- Detailed mock assertions ---
@patch("pathlib.Path.write_text")
@patch("pathlib.Path.chmod")
def test_install_hooks_detailed(mock_chmod, mock_write):
    with tempfile.TemporaryDirectory() as tmp:
        repo = str(Path(tmp))
        from tools.git_connector import ALLOWED_REPOS
        ALLOWED_REPOS.add(repo)
        try:
            result = install_hooks(repo, hooks=["pre-commit"])
            assert "Installed hooks" in result

            # Detailed assertions
            expected_script = "#!/bin/sh\npython -m tools.git_connector pre_commit_secret_scan " + repo + "\n"
            mock_write.assert_called_once_with(expected_script)
            mock_chmod.assert_called_once_with(0o755)
        finally:
            ALLOWED_REPOS.discard(repo)

def test_resolve_conflict():
    result = resolve_conflict("file.py", "<<<<<<< HEAD\nold\n=======\nnew\n>>>>>>> branch")
    assert "merged" in result
    assert result["confidence"] == "medium"
