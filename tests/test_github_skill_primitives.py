"""Tests for Phase-1b github_skill primitives.

No live gh calls — `_run_gh` is monkey-patched with recorded-style fixtures.
We test the argument construction and response parsing; the shell-out is
gitpython-equivalent and covered by the gh CLI itself.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from src.skills import github_skill as gs_mod
from src.skills.github_skill import GitHubSkill


class FakeGH:
    """Stand-in for `_run_gh` that records calls and replays scripted replies."""

    def __init__(self, replies: List[Dict[str, Any]]):
        self.replies = list(replies)
        self.calls: List[List[str]] = []

    def __call__(self, args, input_text=None):
        self.calls.append(list(args))
        if not self.replies:
            return {"ok": True, "stdout": "", "stderr": ""}
        reply = self.replies.pop(0)
        return {
            "ok": reply.get("ok", True),
            "stdout": reply.get("stdout", ""),
            "stderr": reply.get("stderr", ""),
        }


@pytest.fixture
def skill(monkeypatch):
    """Fresh GitHubSkill with gh considered available and no permission gate."""
    monkeypatch.setattr(GitHubSkill, "_check_gh", lambda self: True)
    s = GitHubSkill()

    # Disable permission matrix for these tests — we cover it elsewhere.
    def noop_enforce(self, action):
        return None
    monkeypatch.setattr(GitHubSkill, "_enforce", noop_enforce)
    return s


# --- pr_mergeable_detail --------------------------------------------------

def test_pr_mergeable_detail_builds_expected_args(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps({
        "state": "OPEN", "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN", "reviewDecision": "APPROVED",
        "isDraft": False, "statusCheckRollup": [],
        "headRefName": "topic", "baseRefName": "main",
        "title": "x", "url": "https://github.com/o/r/pull/42",
    })}])
    monkeypatch.setattr(skill, "_run_gh", fake)

    detail = skill.pr_mergeable_detail(42)
    assert detail["mergeStateStatus"] == "CLEAN"
    assert detail["reviewDecision"] == "APPROVED"
    args = fake.calls[0]
    assert args[0:3] == ["pr", "view", "42"]
    assert "mergeStateStatus" in args[-1]
    assert "reviewDecision" in args[-1]


def test_pr_checks_returns_list(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps([
        {"name": "build", "state": "COMPLETED", "conclusion": "SUCCESS"},
        {"name": "test",  "state": "COMPLETED", "conclusion": "FAILURE"},
    ])}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    checks = skill.pr_checks(7)
    assert len(checks) == 2
    assert checks[1]["conclusion"] == "FAILURE"


def test_pr_files_extracts_files_array(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps({
        "files": [{"path": "a.py", "additions": 3, "deletions": 1}],
    })}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    files = skill.pr_files(7)
    assert files == [{"path": "a.py", "additions": 3, "deletions": 1}]


def test_pr_diff_returns_stdout(skill, monkeypatch):
    fake = FakeGH([{"stdout": "diff --git a/x b/x\n+hi"}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    assert "diff --git" in skill.pr_diff(7)


# --- review threads -------------------------------------------------------

def test_pr_review_threads_unwraps_graphql(skill, monkeypatch):
    # First call: _current_repo → nameWithOwner. Second: GraphQL threads.
    fake = FakeGH([
        {"stdout": json.dumps({"nameWithOwner": "acme/app"})},
        {"stdout": json.dumps({
            "data": {"repository": {"pullRequest": {"reviewThreads": {
                "nodes": [
                    {"id": "T1", "isResolved": False, "path": "a.py",
                     "line": 10, "comments": {"nodes": [
                         {"id": "C1", "author": {"login": "alice"},
                          "body": "nit"}]}},
                ],
            }}}}
        })},
    ])
    monkeypatch.setattr(skill, "_run_gh", fake)

    threads = skill.pr_review_threads(42)
    assert len(threads) == 1
    assert threads[0]["id"] == "T1"
    assert threads[0]["comments"]["nodes"][0]["body"] == "nit"
    # Assert GraphQL args were formed correctly.
    graphql_call = fake.calls[1]
    assert graphql_call[0:2] == ["api", "graphql"]
    assert any("num=42" in a for a in graphql_call)


def test_pr_review_threads_graceful_on_empty(skill, monkeypatch):
    fake = FakeGH([
        {"stdout": json.dumps({"nameWithOwner": "acme/app"})},
        {"ok": False, "stderr": "boom"},
    ])
    monkeypatch.setattr(skill, "_run_gh", fake)
    assert skill.pr_review_threads(42) == []


# --- submit review --------------------------------------------------------

def test_pr_submit_review_maps_event_to_flag(skill, monkeypatch):
    fake = FakeGH([{"stdout": "reviewed"}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_submit_review(42, event="approve", body="lgtm")
    assert out["ok"] is True
    args = fake.calls[0]
    assert "--approve" in args
    assert "--body" in args and "lgtm" in args


def test_pr_submit_review_rejects_bad_event(skill, monkeypatch):
    monkeypatch.setattr(skill, "_run_gh", FakeGH([]))
    out = skill.pr_submit_review(42, event="nope")
    assert out["ok"] is False
    assert "invalid event" in out["error"]


# --- inline review comment ------------------------------------------------

def test_pr_add_review_comment_posts_rest_with_commit_sha(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps({"id": 1})}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_add_review_comment(
        42, path="a.py", line=5, body="nit", side="RIGHT",
        commit_sha="deadbeef", repo="acme/app",
    )
    assert out["ok"] is True
    args = fake.calls[0]
    assert args[0] == "api"
    assert "repos/acme/app/pulls/42/comments" in args[1]
    assert "-X" in args and "POST" in args
    assert any("path=a.py" in a for a in args)
    assert any("line=5" in a for a in args)
    assert any("commit_id=deadbeef" in a for a in args)


def test_pr_add_review_comment_errors_without_sha_detection(skill, monkeypatch):
    # _current_repo returns None, so repo not determined.
    fake = FakeGH([{"stdout": ""}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_add_review_comment(42, path="a.py", line=1, body="x")
    assert out["ok"] is False


# --- thread mutations -----------------------------------------------------

def test_pr_reply_to_thread_graphql(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps({"data": {}})}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_reply_to_thread("T1", "thanks")
    assert out["ok"] is True
    args = fake.calls[0]
    assert args[0:2] == ["api", "graphql"]
    assert any("tid=T1" in a for a in args)
    assert any("body=thanks" in a for a in args)


def test_pr_resolve_thread_graphql(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps({"data": {}})}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_resolve_thread("T2")
    assert out["ok"] is True
    assert any("tid=T2" in a for a in fake.calls[0])


# --- PR metadata ----------------------------------------------------------

def test_pr_update_requires_some_field(skill, monkeypatch):
    monkeypatch.setattr(skill, "_run_gh", FakeGH([]))
    out = skill.pr_update(42)
    assert out["ok"] is False


def test_pr_update_builds_edit_args(skill, monkeypatch):
    fake = FakeGH([{"stdout": "updated"}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_update(42, title="new", body="body", base="main")
    assert out["ok"] is True
    args = fake.calls[0]
    assert args[0:3] == ["pr", "edit", "42"]
    assert "--title" in args and "new" in args
    assert "--base" in args and "main" in args


def test_pr_request_reviewers_requires_someone(skill, monkeypatch):
    monkeypatch.setattr(skill, "_run_gh", FakeGH([]))
    out = skill.pr_request_reviewers(42)
    assert out["ok"] is False


def test_pr_request_reviewers_joins_csv(skill, monkeypatch):
    fake = FakeGH([{"stdout": ""}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    skill.pr_request_reviewers(42, users=["alice", "bob"], teams=["core"])
    args = fake.calls[0]
    assert "alice,bob" in args
    assert "core" in args


def test_pr_ready_for_review_and_mark_draft(skill, monkeypatch):
    fake = FakeGH([{"stdout": "ready"}, {"stdout": "draft"}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    assert skill.pr_ready_for_review(42)["ok"] is True
    assert skill.pr_mark_draft(42)["ok"] is True
    assert fake.calls[0] == ["pr", "ready", "42"]
    assert fake.calls[1] == ["pr", "ready", "42", "--undo"]


# --- rerun failed checks --------------------------------------------------

def test_pr_rerun_failed_checks_no_failures(skill, monkeypatch):
    # pr_checks → no failures.
    fake = FakeGH([{"stdout": json.dumps([
        {"name": "a", "conclusion": "SUCCESS", "link": ""},
    ])}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_rerun_failed_checks(42)
    assert out["ok"] is True
    assert "no failed" in out["message"]


def test_pr_rerun_failed_checks_reruns_failing(skill, monkeypatch):
    link = "https://github.com/o/r/actions/runs/999/job/123"
    fake = FakeGH([
        # pr_checks reply
        {"stdout": json.dumps([
            {"name": "a", "conclusion": "FAILURE", "link": link},
        ])},
        # _current_repo reply
        {"stdout": json.dumps({"nameWithOwner": "o/r"})},
        # rerun-failed-jobs reply
        {"stdout": json.dumps({"ok": True})},
    ])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.pr_rerun_failed_checks(42)
    assert out["ok"] is True
    assert out["reran"] == ["999"]
    rerun_call = fake.calls[2]
    assert "repos/o/r/actions/runs/999/rerun-failed-jobs" in rerun_call[1]


# --- branch protection & dedup -------------------------------------------

def test_branch_protection_rules_handles_404(skill, monkeypatch):
    fake = FakeGH([
        {"stdout": json.dumps({"nameWithOwner": "o/r"})},
        {"ok": False, "stderr": "HTTP 404: Branch not protected"},
    ])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.branch_protection_rules("main")
    assert out == {"protected": False}


def test_branch_protection_rules_parses_payload(skill, monkeypatch):
    fake = FakeGH([
        {"stdout": json.dumps({"nameWithOwner": "o/r"})},
        {"stdout": json.dumps({
            "required_status_checks": {"contexts": ["test"]},
            "enforce_admins": {"enabled": True},
        })},
    ])
    monkeypatch.setattr(skill, "_run_gh", fake)
    out = skill.branch_protection_rules("main")
    assert out["enforce_admins"]["enabled"] is True


def test_issue_dedup_search_uses_long_tokens(skill, monkeypatch):
    fake = FakeGH([{"stdout": json.dumps([
        {"number": 1, "title": "Rebase driver bug", "state": "open", "url": ""}
    ])}])
    monkeypatch.setattr(skill, "_run_gh", fake)
    hits = skill.issue_dedup_search("Rebase driver loses stash on abort")
    assert len(hits) == 1
    args = fake.calls[0]
    assert "--search" in args
    query = args[args.index("--search") + 1]
    # Longest tokens from the title should dominate the query.
    for token in ("Rebase", "driver"):
        assert token in query


def test_issue_dedup_search_empty_title_returns_empty(skill, monkeypatch):
    monkeypatch.setattr(skill, "_run_gh", FakeGH([]))
    assert skill.issue_dedup_search("!! ** $$") == []


# --- permission gating ---------------------------------------------------

def test_destructive_ops_honour_permission_denied(monkeypatch):
    """pr_submit_review surfaces PermissionDenied as a structured error."""
    monkeypatch.setattr(GitHubSkill, "_check_gh", lambda self: True)
    s = GitHubSkill()

    class _Denied(Exception):
        pass
    _Denied.__name__ = "PermissionDenied"

    def deny(skill, action, proactivity, **kw):
        raise _Denied(f"denied {skill}.{action}")

    monkeypatch.setattr("src.skills.permissions.enforce", deny)
    monkeypatch.setattr("src.skills.permissions.current_proactivity", lambda: 0)

    out = s.pr_submit_review(42, event="approve", body="nope")
    assert out["ok"] is False
    assert "denied" in out["error"].lower()
