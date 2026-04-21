"""Tests for Phase-3 GitExpertAgent additions: merge-readiness classifier,
review flow (with and without an LLM), and gated pr_merge.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.agents.git_expert import GitExpertAgent


@pytest.fixture
def agent():
    return GitExpertAgent()


def _stub_github(agent, **overrides):
    """Replace selected methods on agent.github with canned returns."""
    for name, value in overrides.items():
        setattr(agent.github, name, value)


# --- Classifier covers the new intents -----------------------------------

@pytest.mark.parametrize("task,expected", [
    ("what is blocking pr 42", "merge_readiness"),
    ("is pr 5 ready to merge", "merge_readiness"),
    ("can i merge PR 100", "merge_readiness"),
    ("merge pr 77", "pr_merge"),
    ("squash and merge", "pr_merge"),
    ("draft a review for pr 50", "review_flow"),
])
def test_phase3_classifier(agent, task, expected):
    assert agent.classify_intent(task) == expected


# --- classify_blockers unit ---------------------------------------------

def _mk_steps(detail=None, checks=None, threads=None):
    steps = []
    if detail is not None:
        steps.append({"method": "pr_mergeable_detail", "result": detail})
    if checks is not None:
        steps.append({"method": "pr_checks", "result": checks})
    if threads is not None:
        steps.append({"method": "pr_review_threads", "result": threads})
    return steps


def test_blockers_clean_pr_has_none(agent):
    steps = _mk_steps(
        detail={"mergeStateStatus": "CLEAN", "reviewDecision": "APPROVED",
                "isDraft": False},
        checks=[{"name": "build", "conclusion": "SUCCESS"}],
        threads=[{"id": "T", "isResolved": True}],
    )
    assert agent.classify_blockers(steps) == []


def test_blockers_draft_surfaces(agent):
    steps = _mk_steps(detail={"isDraft": True, "mergeStateStatus": "CLEAN"})
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert "draft" in codes


def test_blockers_conflict_preempts_blocked_catchall(agent):
    steps = _mk_steps(detail={"mergeStateStatus": "DIRTY"})
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert codes == ["conflict"]


def test_blockers_behind_reports_out_of_date(agent):
    steps = _mk_steps(detail={"mergeStateStatus": "BEHIND"})
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert codes == ["out_of_date"]


def test_blockers_failing_checks(agent):
    steps = _mk_steps(
        detail={"mergeStateStatus": "CLEAN"},
        checks=[
            {"name": "a", "conclusion": "SUCCESS"},
            {"name": "b", "conclusion": "FAILURE"},
        ],
    )
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert "failing_check" in codes


def test_blockers_unresolved_thread(agent):
    steps = _mk_steps(
        detail={"mergeStateStatus": "CLEAN"},
        threads=[{"id": "T", "isResolved": False}],
    )
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert "unresolved_thread" in codes


def test_blockers_missing_review(agent):
    steps = _mk_steps(
        detail={"mergeStateStatus": "CLEAN", "reviewDecision": "REVIEW_REQUIRED"},
    )
    codes = [b["code"] for b in agent.classify_blockers(steps)]
    assert "missing_review" in codes


def test_blockers_carry_fix_hints(agent):
    steps = _mk_steps(detail={"mergeStateStatus": "DIRTY"})
    [block] = agent.classify_blockers(steps)
    assert block["description"]
    assert "rebase" in block["fix_hint"].lower()


# --- merge_readiness end-to-end through process() -----------------------

def test_merge_readiness_returns_blocker_list_and_hints(agent):
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {
            "mergeStateStatus": "DIRTY", "isDraft": False,
            "reviewDecision": "APPROVED",
        },
        pr_checks=lambda number: [
            {"name": "build", "conclusion": "FAILURE", "link": ""},
        ],
        pr_review_threads=lambda number: [
            {"id": "T1", "isResolved": False},
        ],
        branch_protection_rules=lambda branch: {"protected": False},
    )
    out = agent.process("what is blocking pr 42")
    assert out["ok"] is True
    assert out["intent"] == "merge_readiness"
    codes = {b["code"] for b in out["blockers"]}
    assert {"conflict", "failing_check", "unresolved_thread"} <= codes
    hints = " ".join(out["next_actions"])
    assert "blocker" in hints
    assert "conflict" in hints


def test_merge_readiness_clean_pr_reports_ready(agent):
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {
            "mergeStateStatus": "CLEAN", "isDraft": False,
            "reviewDecision": "APPROVED",
        },
        pr_checks=lambda number: [
            {"name": "build", "conclusion": "SUCCESS", "link": ""},
        ],
        pr_review_threads=lambda number: [],
        branch_protection_rules=lambda branch: {"protected": False},
    )
    out = agent.process("is pr 42 ready to merge")
    assert out["blockers"] == []
    assert "ready to merge" in " ".join(out["next_actions"])


# --- pr_merge gate -------------------------------------------------------

def test_pr_merge_refuses_when_blockers_present(agent):
    calls = []
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {"mergeStateStatus": "DIRTY"},
        pr_checks=lambda number: [],
        pr_review_threads=lambda number: [],
        branch_protection_rules=lambda branch: {"protected": False},
        merge_pr=lambda **kw: (calls.append(kw) or {"ok": True}),
    )
    out = agent.process("merge pr 42")
    assert out["intent"] == "pr_merge"
    assert out["dry_run"] is False
    assert out["merge_result"]["ok"] is False
    assert "refusing to merge" in out["merge_result"]["error"]
    assert calls == [], "merge_pr must not be called when blockers exist"


def test_pr_merge_proceeds_when_clean(agent):
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {
            "mergeStateStatus": "CLEAN", "isDraft": False,
            "reviewDecision": "APPROVED",
        },
        pr_checks=lambda number: [
            {"name": "build", "conclusion": "SUCCESS", "link": ""},
        ],
        pr_review_threads=lambda number: [],
        branch_protection_rules=lambda branch: {"protected": False},
        merge_pr=lambda **kw: {"ok": True, "message": f"merged #{kw['number']} ({kw['method']})"},
    )
    out = agent.process("merge pr 42")
    assert out["merge_result"]["ok"] is True
    assert "merged #42" in out["merge_result"]["message"]
    assert "merge completed" in " ".join(out["next_actions"])


def test_pr_merge_respects_merge_method_context(agent):
    seen = {}
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {"mergeStateStatus": "CLEAN"},
        pr_checks=lambda number: [],
        pr_review_threads=lambda number: [],
        branch_protection_rules=lambda branch: {"protected": False},
        merge_pr=lambda **kw: (seen.update(kw) or {"ok": True}),
    )
    out = agent.process(
        "merge pr 42", context={"merge_method": "rebase"},
    )
    assert out["merge_result"]["ok"] is True
    assert seen["method"] == "rebase"


def test_pr_merge_dry_run_on_execute_false(agent):
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {"mergeStateStatus": "CLEAN"},
        pr_checks=lambda number: [],
        pr_review_threads=lambda number: [],
        branch_protection_rules=lambda branch: {"protected": False},
    )
    out = agent.process("merge pr 42", execute=False)
    assert out["dry_run"] is True
    assert "merge_result" not in out


# --- review_flow deterministic path (no LLM) -----------------------------

def _stub_review(agent, diff: str, files: List[Dict[str, Any]]):
    _stub_github(
        agent,
        pr_mergeable_detail=lambda number: {
            "title": "feat: thing", "isDraft": False,
            "mergeStateStatus": "CLEAN",
        },
        pr_files=lambda number: files,
        pr_diff=lambda number: diff,
        pr_review_threads=lambda number: [],
    )


def test_review_flow_secret_scan_surfaces_in_findings(agent):
    diff = (
        "diff --git a/config.py b/config.py\n"
        "+API_KEY = \"abcdef1234567890abcdef\"\n"
        "+normal = 1\n"
    )
    _stub_review(agent, diff, [{"path": "config.py", "additions": 2}])
    out = agent.process("review pr 42", context={"skip_llm": True})
    assert out["ok"] is True
    assert out["intent"] == "review_flow"
    draft = out["review_draft"]
    assert draft["severity"] == "request_changes"
    assert len(draft["findings"]["secrets"]) >= 1
    hints = " ".join(out["next_actions"])
    assert "possible secret" in hints


def test_review_flow_unrelated_paths_detected(agent):
    diff = "diff --git a/src/a.py b/src/a.py\n+x\n"
    files = [
        {"path": "src/a.py"},
        {"path": "docs/b.md"},
        {"path": "tests/c.py"},
        {"path": "scripts/d.sh"},
    ]
    _stub_review(agent, diff, files)
    out = agent.process("review pr 42", context={"skip_llm": True})
    findings = out["review_draft"]["findings"]
    assert findings["unrelated_paths"] is True
    assert len(findings["top_level_dirs"]) == 4


def test_review_flow_clean_diff_is_comment_severity(agent):
    diff = "diff --git a/docs/x.md b/docs/x.md\n+clean text\n"
    _stub_review(agent, diff, [{"path": "docs/x.md"}])
    out = agent.process("review pr 42", context={"skip_llm": True})
    assert out["review_draft"]["severity"] == "comment"
    assert out["review_draft"]["findings"]["secrets"] == []


def test_review_flow_does_not_submit_by_default(agent):
    calls = []
    diff = "diff --git a/docs/x.md b/docs/x.md\n+hi\n"
    _stub_review(agent, diff, [{"path": "docs/x.md"}])
    agent.github.pr_submit_review = (
        lambda **kw: calls.append(kw) or {"ok": True}
    )
    out = agent.process("review pr 42", context={"skip_llm": True})
    assert "submit_result" not in out
    assert calls == []


def test_review_flow_submits_when_opted_in(agent):
    calls = []
    diff = "diff --git a/docs/x.md b/docs/x.md\n+hi\n"
    _stub_review(agent, diff, [{"path": "docs/x.md"}])
    agent.github.pr_submit_review = (
        lambda **kw: (calls.append(kw) or {"ok": True, "message": "reviewed"})
    )
    out = agent.process(
        "review pr 42",
        context={"skip_llm": True, "submit": "approve",
                 "review_body": "lgtm"},
    )
    assert out["submit_result"]["ok"] is True
    assert out["submit_result"]["event"] == "APPROVE"
    assert len(calls) == 1
    assert calls[0]["event"] == "APPROVE"
    assert calls[0]["body"] == "lgtm"


def test_review_flow_rejects_unknown_submit_value(agent):
    diff = "+hi\n"
    _stub_review(agent, diff, [{"path": "docs/x.md"}])
    out = agent.process(
        "review pr 42", context={"skip_llm": True, "submit": "bogus"},
    )
    assert out["submit_result"]["ok"] is False
    assert "invalid submit" in out["submit_result"]["error"]


# --- review_flow with a mocked LLM --------------------------------------

class _FakeLLM:
    def __init__(self, payload: str):
        self.payload = payload
        self.prompts: List[str] = []

    def invoke(self, messages):
        # messages[0] is SystemMessage with the filled prompt
        self.prompts.append(messages[0].content)
        return SimpleNamespace(content=self.payload)


def test_review_flow_parses_llm_json(agent):
    fake = _FakeLLM(json.dumps({
        "summary": "Small tweak, looks fine.",
        "severity": "approve",
        "inline_comments": [
            {"path": "docs/x.md", "line": 2, "body": "nit: wording"},
        ],
    }))
    agent._llm = fake

    diff = "diff --git a/docs/x.md b/docs/x.md\n@@\n+hi\n"
    _stub_review(agent, diff, [{"path": "docs/x.md"}])
    out = agent.process("review pr 42")
    draft = out["review_draft"]
    assert draft["severity"] == "approve"
    assert "Small tweak" in draft["summary"]
    assert draft["inline_comments"][0]["path"] == "docs/x.md"
    # Diff + title made it into one of the filled prompts (the classifier
    # invocation also hits the LLM, so check across all prompts).
    review_prompt = next(p for p in fake.prompts if "DIFF:" in p)
    assert "hi" in review_prompt
    assert "feat: thing" in review_prompt


def test_review_flow_ignores_llm_junk_and_falls_back(agent):
    agent._llm = _FakeLLM("not json at all")
    diff = "+benign\n"
    _stub_review(agent, diff, [{"path": "a.py"}])
    out = agent.process("review pr 42")
    assert out["review_draft"]["severity"] == "comment"


def test_review_flow_submit_posts_inline_comments_when_requested(agent):
    fake = _FakeLLM(json.dumps({
        "summary": "rough",
        "severity": "request_changes",
        "inline_comments": [
            {"path": "a.py", "line": 3, "body": "bug here"},
        ],
    }))
    agent._llm = fake

    submit_calls = []
    inline_calls = []
    diff = "diff --git a/a.py b/a.py\n+x\n"
    _stub_review(agent, diff, [{"path": "a.py"}])
    agent.github.pr_submit_review = (
        lambda **kw: submit_calls.append(kw) or {"ok": True}
    )
    agent.github.pr_add_review_comment = (
        lambda **kw: inline_calls.append(kw) or {"ok": True}
    )

    out = agent.process(
        "review pr 42",
        context={
            "submit": "request_changes",
            "post_inline_comments": True,
        },
    )
    assert out["submit_result"]["ok"] is True
    assert out["submit_result"]["inline_posted"] == 1
    assert submit_calls[0]["event"] == "REQUEST_CHANGES"
    assert inline_calls[0]["path"] == "a.py"
    assert inline_calls[0]["line"] == 3
