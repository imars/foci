"""Tests for the Phase-2 GitExpertAgent scaffold.

Covers:
- Keyword classifier across all eight intents + default fallback.
- PR number extraction from free text.
- Required-input validation.
- Read-only flows running end-to-end against a tmp repo / mocked github.
- Dry-run gate for destructive flows (no execution until Phase 3/4).
- execute=False override forcing dry-run for any intent.
- Access-model guard for push-to-main.
- next_actions hints surfacing useful state.
"""
from __future__ import annotations

from pathlib import Path

import git
import pytest

from src.agents.git_expert import GitExpertAgent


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


# --- classifier -----------------------------------------------------------

@pytest.mark.parametrize("task,expected", [
    ("what is the status of my repo", "inspect"),
    ("inspect my working tree", "inspect"),
    ("why is PR #42 not merging", "pr_inspect"),
    ("check the mergeable state of pr 77", "pr_inspect"),
    ("check ci on pr 77", "ci_inspect"),
    ("why are checks failing on PR 50", "ci_inspect"),
    ("list stale branches", "stale_cleanup"),
    ("prune branches that are old", "stale_cleanup"),
    ("rebase onto main", "sync_flow"),
    ("commit my changes", "commit_flow"),
    ("review PR 100", "review_flow"),
    ("find my lost commits from the reset", "recover_flow"),
    ("hello nothing matches here", "inspect"),
])
def test_classifier_maps_keywords_to_intents(agent, task, expected):
    assert agent.classify_intent(task) == expected


# --- PR number extraction -------------------------------------------------

@pytest.mark.parametrize("task,expected", [
    ("why is PR #42 not merging", 42),
    ("check ci on pr 77", 77),
    ("https://github.com/foo/bar/pull/123", 123),
    ("review pr 500 please", 500),
    ("no number here", None),
])
def test_pr_number_extraction(agent, task, expected):
    assert agent._extract_pr_number(task) == expected


# --- requires validation --------------------------------------------------

def test_pr_inspect_without_pr_number_returns_error(agent):
    out = agent.process("is the pr mergeable")
    assert out["ok"] is False
    assert "pr_number" in out["error"]


# --- inspect flow end-to-end ---------------------------------------------

def test_inspect_flow_runs_end_to_end(tmp_path, agent):
    _init_repo(tmp_path)
    (tmp_path / "dirty.txt").write_text("x\n")

    out = agent.process(
        "what's the status of my working tree",
        context={"repo_path": str(tmp_path)},
    )
    assert out["ok"] is True
    assert out["intent"] == "inspect"
    assert out["dry_run"] is False
    methods = [s["method"] for s in out["steps"]]
    assert methods == ["classify_status", "branch_info"]
    status = out["steps"][0]["result"]
    assert status["branch"] == "main"
    assert "dirty.txt" in status["untracked"]


def test_inspect_flow_hints_on_detached_head(tmp_path, agent):
    repo = _init_repo(tmp_path)
    (tmp_path / "two.txt").write_text("x\n")
    repo.git.add("two.txt")
    repo.index.commit("chore: two")
    repo.git.checkout("HEAD~1")

    out = agent.process("inspect repo", context={"repo_path": str(tmp_path)})
    assert out["ok"] is True
    hints = " ".join(out["next_actions"])
    assert "detached HEAD" in hints


# --- pr_inspect flow with mocked GitHubSkill -----------------------------

def test_pr_inspect_flow_collects_three_signals(agent, monkeypatch):
    mergeable_detail = {
        "state": "OPEN", "mergeable": "CONFLICTING",
        "mergeStateStatus": "DIRTY", "reviewDecision": "APPROVED",
        "isDraft": False,
    }
    checks = [{"name": "build", "conclusion": "SUCCESS", "link": ""}]
    threads = [{"id": "T1", "isResolved": False}]

    monkeypatch.setattr(agent.github, "pr_mergeable_detail",
                        lambda number: mergeable_detail)
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: checks)
    monkeypatch.setattr(agent.github, "pr_review_threads",
                        lambda number: threads)

    out = agent.process("why is PR #42 not merging")
    assert out["ok"] is True
    assert out["intent"] == "pr_inspect"
    methods = [s["method"] for s in out["steps"]]
    assert methods == ["pr_mergeable_detail", "pr_checks", "pr_review_threads"]
    assert out["steps"][0]["args"] == {"number": 42}
    hints = " ".join(out["next_actions"])
    assert "DIRTY" in hints


# --- ci_inspect flow -----------------------------------------------------

def test_ci_inspect_flow_surfaces_failing_count(agent, monkeypatch):
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: [
        {"name": "build", "conclusion": "SUCCESS", "link": ""},
        {"name": "test",  "conclusion": "FAILURE", "link": ""},
        {"name": "lint",  "conclusion": "FAILURE", "link": ""},
    ])
    out = agent.process("check ci on PR 100", context={"pr_number": 100})
    assert out["ok"] is True
    assert out["intent"] == "ci_inspect"
    hints = " ".join(out["next_actions"])
    assert "2 failing check" in hints
    assert "test" in hints and "lint" in hints


def test_ci_inspect_all_green(agent, monkeypatch):
    monkeypatch.setattr(agent.github, "pr_checks", lambda number: [
        {"name": "build", "conclusion": "SUCCESS", "link": ""},
    ])
    out = agent.process("checks", context={"pr_number": 1})
    assert "all checks passing" in " ".join(out["next_actions"])


# --- stale_cleanup flow --------------------------------------------------

def test_stale_cleanup_empty_repo_returns_empty(tmp_path, agent):
    _init_repo(tmp_path)
    out = agent.process(
        "list stale branches", context={"repo_path": str(tmp_path)},
    )
    assert out["ok"] is True
    assert out["steps"][0]["result"] == []
    assert "no stale branches" in " ".join(out["next_actions"])


# --- dry-run gate for destructive intents --------------------------------

def test_no_destructive_stubs_remain(agent):
    """Every destructive intent in the YAML is now live — no stubs left.

    The dry-run gate still works (verified via execute=False elsewhere),
    but no intent is gated on `phase:` any more. This guards against a
    future regression that silently demotes a live intent back to stub
    status by forgetting `live: true`.
    """
    import yaml as _yaml
    from src.agents.git_expert import BOOTSTRAP_PATH

    cfg = _yaml.safe_load(open(BOOTSTRAP_PATH))
    stubs = [
        i["name"] for i in cfg["intents"]
        if i.get("destructive") and not i.get("live")
    ]
    assert stubs == [], (
        f"expected no destructive stubs after Phase 5; found {stubs}"
    )


def test_execute_false_forces_dry_run_for_any_intent(tmp_path, agent):
    _init_repo(tmp_path)
    out = agent.process(
        "status", context={"repo_path": str(tmp_path)}, execute=False,
    )
    assert out["ok"] is True
    assert out["dry_run"] is True
    assert "plan" in out
    # No "steps" because we didn't execute.
    assert "steps" not in out


# --- access-model guard --------------------------------------------------

def test_may_push_to_main_allowed_user(agent):
    assert agent.may_push_to_main("imars", None) is True


def test_may_push_to_main_blocks_unknown_user(agent):
    assert agent.may_push_to_main("nobody", None) is False
    assert agent.may_push_to_main(None, None) is False


def test_may_push_to_main_accepts_email(agent):
    assert agent.may_push_to_main(None, "imars@protonmail.com") is True
    assert agent.may_push_to_main(None, "ian@foqi.org") is True


# --- executor error surfacing --------------------------------------------

def test_unknown_method_produces_error(agent, monkeypatch):
    # Force a recipe that points to a non-existent method.
    agent.git = type("BadGit", (), {})()
    out = agent.process("status")
    assert out["ok"] is False
    assert "method" in out["error"] or "skill" in out["error"]


# --- wiring sanity -------------------------------------------------------

def test_agent_exposes_git_and_github_skills(agent):
    from src.skills.git_skill import GitSkill
    from src.skills.github_skill import GitHubSkill
    assert isinstance(agent.git, GitSkill)
    assert isinstance(agent.github, GitHubSkill)
