"""Tests for Phase-5 GitExpertAgent: commit_flow, stale_cleanup deletion,
ci_inspect stuck-pending detection, worktree_cleanup, shallow-clone hint.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import git
import pytest

from src.agents.git_expert import (
    GitExpertAgent,
    _is_stuck_check,
    _validate_conventional_message,
)


# --- helpers --------------------------------------------------------------

def _init_repo(tmp_path: Path) -> git.Repo:
    repo = git.Repo.init(tmp_path, initial_branch="main")
    repo.git.config("user.email", "test@example.com")
    repo.git.config("user.name", "Test")
    (tmp_path / "seed.txt").write_text("seed\n")
    repo.git.add("seed.txt")
    repo.index.commit("chore: seed")
    return repo


@pytest.fixture
def agent():
    return GitExpertAgent()


# --- classifier additions -----------------------------------------------

@pytest.mark.parametrize("task,expected", [
    ("commit my staged changes", "commit_flow"),
    ("make a commit", "commit_flow"),
    ("list worktrees", "worktree_cleanup"),
    ("prune worktree", "worktree_cleanup"),
    ("delete stale branches", "stale_cleanup"),
    ("cleanup branches", "stale_cleanup"),
])
def test_phase5_classifier(agent, task, expected):
    assert agent.classify_intent(task) == expected


# --- helpers unit --------------------------------------------------------

@pytest.mark.parametrize("msg,expected", [
    ("feat: x", True),
    ("fix(scope): y", True),
    ("chore!: breaking", True),
    ("random text", False),
    ("", False),
])
def test_conventional_validator(msg, expected):
    assert _validate_conventional_message(msg) is expected


@pytest.mark.parametrize("check,stuck", [
    # Terminal state → not stuck.
    ({"status": "COMPLETED", "conclusion": "SUCCESS"}, False),
    ({"status": "COMPLETED", "conclusion": "FAILURE"}, False),
    # Pending status, no conclusion → stuck.
    ({"status": "IN_PROGRESS", "conclusion": None}, True),
    ({"status": "QUEUED", "conclusion": ""}, True),
    ({"status": "PENDING", "conclusion": None}, True),
    # Empty status with no conclusion → also degenerate (treat as stuck).
    ({"status": "", "conclusion": None}, True),
    # Unusual status but no conclusion → not flagged.
    ({"status": "SOMETHING_WEIRD", "conclusion": None}, False),
])
def test_is_stuck_check(check, stuck):
    assert _is_stuck_check(check) is stuck


# --- commit_flow end-to-end ---------------------------------------------

def test_commit_flow_requires_message(agent, tmp_path):
    _init_repo(tmp_path)
    out = agent.process(
        "commit my changes", context={"repo_path": str(tmp_path)},
    )
    assert out["ok"] is False
    assert "message" in out["error"]


def test_commit_flow_rejects_non_conventional_message(agent, tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "new.txt").write_text("hi\n")
    out = agent.process(
        "commit my changes",
        context={
            "repo_path": str(tmp_path),
            "message": "just a random thing",
        },
    )
    r = out["commit_result"]
    assert r["ok"] is False
    assert "conventional" in r["error"]


def test_commit_flow_commits_and_returns_short_sha(agent, tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "new.txt").write_text("hi\n")
    out = agent.process(
        "commit changes",
        context={
            "repo_path": str(tmp_path),
            "message": "feat: add new.txt",
            "paths": ["new.txt"],
        },
    )
    r = out["commit_result"]
    assert r["ok"] is True
    assert r["sha_short"] and len(r["sha_short"]) == 9
    # HEAD commit message reflects the new commit.
    assert repo.head.commit.message.strip() == "feat: add new.txt"
    hints = " ".join(out["next_actions"])
    assert "committed" in hints


def test_commit_flow_blocks_on_secrets(agent, tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "config.py").write_text(
        'API_KEY = "abcdef1234567890abcdef"\n'
    )
    out = agent.process(
        "commit changes",
        context={
            "repo_path": str(tmp_path),
            "message": "feat: config",
            "paths": ["config.py"],
        },
    )
    r = out["commit_result"]
    assert r["ok"] is False
    assert "secret" in r["error"].lower()
    assert len(r["secrets"]) >= 1
    hints = " ".join(out["next_actions"])
    assert "secret" in hints.lower()


def test_commit_flow_blocks_on_secret_in_directory_path(agent, tmp_path):
    """When ctx['paths'] includes a directory, recursion into the subtree
    must still catch a secret inside a nested file."""
    _init_repo(tmp_path)
    subdir = tmp_path / "bundle"
    subdir.mkdir()
    (subdir / "nested.py").write_text(
        'API_KEY = "abcdef1234567890abcdef"\n'
    )
    out = agent.process(
        "commit changes",
        context={
            "repo_path": str(tmp_path),
            "message": "feat: bundle",
            "paths": ["bundle"],
        },
    )
    r = out["commit_result"]
    assert r["ok"] is False
    assert "secret" in r["error"].lower()
    assert any("nested.py" in f["path"] for f in r["secrets"])


def test_commit_flow_skip_secret_scan_overrides_block(agent, tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "config.py").write_text(
        'API_KEY = "abcdef1234567890abcdef"\n'
    )
    out = agent.process(
        "commit changes",
        context={
            "repo_path": str(tmp_path),
            "message": "feat: config",
            "paths": ["config.py"],
            "skip_secret_scan": True,
        },
    )
    r = out["commit_result"]
    assert r["ok"] is True
    assert r["secrets"]  # findings still reported


# --- stale_cleanup deletion ---------------------------------------------

def _with_stale_branches(tmp_path: Path) -> git.Repo:
    repo = _init_repo(tmp_path)
    # Two stale-enough branches (days=0 in the test gets everything).
    repo.create_head("stale-a")
    repo.create_head("stale-b")
    # One fresh branch we don't ask to delete.
    repo.create_head("fresh")
    return repo


def test_stale_cleanup_list_only_by_default(agent, tmp_path):
    _with_stale_branches(tmp_path)
    out = agent.process(
        "list stale branches",
        context={"repo_path": str(tmp_path)},
    )
    assert out["ok"] is True
    # No cleanup_result when no delete_branches requested.
    assert out.get("cleanup_result") in (None, {"deleted": [], "failed": []})


def test_stale_cleanup_deletes_local_branches(agent, tmp_path, monkeypatch):
    repo = _with_stale_branches(tmp_path)
    # Force list_stale_branches to return our two stale names (default
    # days=30 filter would exclude them since they were just created).
    monkeypatch.setattr(
        agent.git, "list_stale_branches",
        lambda **kw: [
            {"name": "stale-a", "last_commit_sha": "x", "last_commit_age_days": 99},
            {"name": "stale-b", "last_commit_sha": "y", "last_commit_age_days": 99},
        ],
    )
    out = agent.process(
        "delete stale branches",
        context={
            "repo_path": str(tmp_path),
            "delete_branches": ["stale-a", "stale-b"],
        },
    )
    r = out["cleanup_result"]
    assert len(r["deleted"]) == 2
    assert r["failed"] == []
    names = [b.name for b in repo.heads]
    assert "stale-a" not in names and "stale-b" not in names
    assert "fresh" in names  # not requested


def test_stale_cleanup_refuses_branch_not_in_list(agent, tmp_path, monkeypatch):
    _with_stale_branches(tmp_path)
    monkeypatch.setattr(
        agent.git, "list_stale_branches",
        lambda **kw: [
            {"name": "stale-a", "last_commit_sha": "x", "last_commit_age_days": 99},
        ],
    )
    out = agent.process(
        "delete stale branches",
        context={
            "repo_path": str(tmp_path),
            "delete_branches": ["fresh"],  # not in the stale list
        },
    )
    r = out["cleanup_result"]
    assert r["deleted"] == []
    assert r["failed"] == [
        {"branch": "fresh", "error": "not in the stale-branches list; refusing"},
    ]


def test_stale_cleanup_refuses_protected_branch(agent, tmp_path, monkeypatch):
    _with_stale_branches(tmp_path)
    # Spoof the list so "main" appears stale — delete_local_branch should
    # still refuse on the protected-branch guard in the primitive.
    monkeypatch.setattr(
        agent.git, "list_stale_branches",
        lambda **kw: [
            {"name": "main", "last_commit_sha": "x", "last_commit_age_days": 99},
        ],
    )
    out = agent.process(
        "delete stale branches",
        context={
            "repo_path": str(tmp_path),
            "delete_branches": ["main"],
        },
    )
    failed = out["cleanup_result"]["failed"]
    assert len(failed) == 1
    assert "protected" in failed[0]["error"].lower()


def test_stale_cleanup_delete_remote_too(agent, tmp_path, monkeypatch):
    _with_stale_branches(tmp_path)
    monkeypatch.setattr(
        agent.git, "list_stale_branches",
        lambda **kw: [
            {"name": "stale-a", "last_commit_sha": "x", "last_commit_age_days": 99},
        ],
    )
    remote_calls = []
    monkeypatch.setattr(
        agent.git, "delete_remote_branch",
        lambda **kw: (remote_calls.append(kw) or f"Deleted origin/{kw['branch']}"),
    )
    out = agent.process(
        "delete stale branches",
        context={
            "repo_path": str(tmp_path),
            "delete_branches": ["stale-a"],
            "delete_remote": True,
        },
    )
    assert len(remote_calls) == 1
    assert remote_calls[0]["branch"] == "stale-a"
    assert out["cleanup_result"]["deleted"][0]["remote"].startswith("Deleted")


# --- worktree_cleanup ----------------------------------------------------

def test_worktree_cleanup_list_only_by_default(agent, tmp_path):
    _init_repo(tmp_path)
    out = agent.process(
        "list worktrees",
        context={"repo_path": str(tmp_path)},
    )
    assert out["ok"] is True
    assert out["cleanup_result"] == {"pruned": False,
                                      "reason": "prune not requested"}
    hints = " ".join(out["next_actions"])
    assert "worktree" in hints


def test_worktree_cleanup_prune_when_requested(agent, tmp_path, monkeypatch):
    _init_repo(tmp_path)
    calls = []
    monkeypatch.setattr(
        agent.git, "worktree_prune",
        lambda **kw: (calls.append(kw) or "Pruned 1 worktree"),
    )
    out = agent.process(
        "prune worktrees",
        context={"repo_path": str(tmp_path), "prune": True},
    )
    r = out["cleanup_result"]
    assert r["pruned"] is True
    assert "Pruned" in r["prune_output"]
    assert len(calls) == 1


# --- ci_inspect stuck-pending detection ---------------------------------

def test_ci_inspect_surfaces_stuck_pending(agent, monkeypatch):
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: [
        {"name": "build", "status": "COMPLETED", "conclusion": "SUCCESS"},
        {"name": "cf-pages", "status": "IN_PROGRESS", "conclusion": None},
        {"name": "cf-deploy", "status": "QUEUED", "conclusion": None},
    ])
    out = agent.process("check ci on pr 42")
    hints = " ".join(out["next_actions"])
    assert "2 stuck check" in hints
    assert "cf-pages" in hints


def test_ci_inspect_separates_failing_from_stuck(agent, monkeypatch):
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: [
        {"name": "build", "status": "COMPLETED", "conclusion": "FAILURE"},
        {"name": "cf-pages", "status": "IN_PROGRESS", "conclusion": None},
    ])
    out = agent.process("check ci on pr 42")
    hints = " ".join(out["next_actions"])
    assert "1 failing check" in hints
    assert "1 stuck check" in hints


def test_ci_inspect_all_green_still_passes(agent, monkeypatch):
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: [
        {"name": "build", "status": "COMPLETED", "conclusion": "SUCCESS"},
    ])
    out = agent.process("check ci on pr 42")
    hints = " ".join(out["next_actions"])
    assert "all checks passing" in hints


# --- inspect shallow-clone hint ------------------------------------------

def test_inspect_surfaces_shallow_clone(agent, tmp_path):
    repo = _init_repo(tmp_path)
    # git validates .git/shallow entries, so we need a real sha
    # (otherwise `git status` itself fails with "bad shallow line").
    shallow = Path(tmp_path) / ".git" / "shallow"
    shallow.write_text(f"{repo.head.commit.hexsha}\n")

    out = agent.process(
        "inspect repo",
        context={"repo_path": str(tmp_path)},
    )
    hints = " ".join(out["next_actions"])
    assert "shallow clone" in hints
    assert "fetch --unshallow" in hints


# --- git_skill primitive tests ------------------------------------------

def test_delete_local_branch_refuses_protected(tmp_path):
    from src.skills.git_skill import delete_local_branch
    _init_repo(tmp_path)
    out = delete_local_branch("main", repo_path=str(tmp_path))
    assert "protected" in out.lower()


def test_delete_local_branch_refuses_current(tmp_path):
    from src.skills.git_skill import delete_local_branch
    repo = _init_repo(tmp_path)
    repo.create_head("feature")
    repo.heads["feature"].checkout()
    out = delete_local_branch("feature", repo_path=str(tmp_path))
    assert "currently checked-out" in out


def test_delete_local_branch_unmerged_requires_force(tmp_path):
    from src.skills.git_skill import delete_local_branch
    repo = _init_repo(tmp_path)
    repo.create_head("feature")
    repo.heads["feature"].checkout()
    (tmp_path / "f.txt").write_text("x\n")
    repo.git.add("f.txt")
    repo.index.commit("feat: feature work")
    repo.heads["main"].checkout()

    out = delete_local_branch("feature", force=False, repo_path=str(tmp_path))
    assert "not fully merged" in out

    out = delete_local_branch("feature", force=True, repo_path=str(tmp_path))
    assert out.startswith("Deleted")
    assert "feature" not in [b.name for b in repo.heads]


def test_is_shallow_clone_false_by_default(tmp_path):
    from src.skills.git_skill import is_shallow_clone
    _init_repo(tmp_path)
    assert is_shallow_clone(repo_path=str(tmp_path)) is False


def test_is_shallow_clone_detects_marker(tmp_path):
    from src.skills.git_skill import is_shallow_clone
    repo = _init_repo(tmp_path)
    # is_shallow_clone only checks for the file's existence — any
    # content works here because we never invoke a git command that
    # validates it.
    (Path(tmp_path) / ".git" / "shallow").write_text(
        f"{repo.head.commit.hexsha}\n"
    )
    assert is_shallow_clone(repo_path=str(tmp_path)) is True


def test_classify_status_includes_is_shallow(tmp_path):
    from src.skills.git_skill import classify_status
    repo = _init_repo(tmp_path)
    status = classify_status(repo_path=str(tmp_path))
    assert status.get("is_shallow") is False
    (Path(tmp_path) / ".git" / "shallow").write_text(
        f"{repo.head.commit.hexsha}\n"
    )
    status = classify_status(repo_path=str(tmp_path))
    assert status.get("is_shallow") is True
