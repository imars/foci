"""Tests for Phase-4 GitExpertAgent: sync_flow rebase driver and
recover_flow.

The rebase/conflict tests drive a real git_skill against tmp_path repos;
the LLM paths are exercised with a FakeLLM to avoid network calls.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import git
import pytest

from src.agents.git_expert import GitExpertAgent


# --- helpers --------------------------------------------------------------

def _init_repo(tmp_path: Path) -> git.Repo:
    repo = git.Repo.init(tmp_path, initial_branch="main")
    repo.git.config("user.email", "test@example.com")
    repo.git.config("user.name", "Test")
    (tmp_path / "seed.txt").write_text("seed\n")
    repo.git.add("seed.txt")
    repo.index.commit("chore: seed")
    return repo


def _seed_divergence(tmp_path: Path) -> git.Repo:
    """Two branches that differ on the SAME line — rebasing `topic` onto
    `main` will produce a text conflict on `file.txt`.
    """
    repo = _init_repo(tmp_path)
    (tmp_path / "file.txt").write_text("base\n")
    repo.git.add("file.txt")
    repo.index.commit("chore: base")

    repo.create_head("topic")
    repo.heads["topic"].checkout()
    (tmp_path / "file.txt").write_text("topic side\n")
    repo.git.add("file.txt")
    repo.index.commit("feat: topic")

    repo.heads["main"].checkout()
    (tmp_path / "file.txt").write_text("main side\n")
    repo.git.add("file.txt")
    repo.index.commit("feat: main")

    repo.heads["topic"].checkout()
    return repo


def _seed_clean_fast_forward(tmp_path: Path) -> git.Repo:
    """`topic` behind `main` by one clean commit — rebase should succeed
    without conflicts.
    """
    repo = _init_repo(tmp_path)
    repo.create_head("topic")
    repo.heads["topic"].checkout()
    (tmp_path / "topic_only.txt").write_text("t\n")
    repo.git.add("topic_only.txt")
    repo.index.commit("feat: topic change")

    repo.heads["main"].checkout()
    (tmp_path / "main_only.txt").write_text("m\n")
    repo.git.add("main_only.txt")
    repo.index.commit("feat: main change")

    repo.heads["topic"].checkout()
    return repo


@pytest.fixture
def agent():
    return GitExpertAgent()


# --- classifier ----------------------------------------------------------

@pytest.mark.parametrize("task,expected", [
    ("rebase onto main", "sync_flow"),
    ("rebase my branch", "sync_flow"),
    ("continue rebase", "sync_flow"),
    ("abort rebase", "sync_flow"),
    ("skip rebase", "sync_flow"),
    ("find lost commits from yesterday's reset", "recover_flow"),
    ("recover commit from reflog", "recover_flow"),
])
def test_phase4_classifier(agent, task, expected):
    assert agent.classify_intent(task) == expected


# --- sync_flow: clean rebase ---------------------------------------------

def test_sync_flow_clean_rebase_no_conflicts(tmp_path, agent):
    _seed_clean_fast_forward(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main"},
    )
    assert out["ok"] is True
    assert out["intent"] == "sync_flow"
    r = out["rebase_result"]
    assert r["ok"] is True
    assert r["status"] == "clean"
    assert r["base"] == "main"
    hints = " ".join(out["next_actions"])
    assert "cleanly" in hints


def test_sync_flow_stashes_dirty_worktree_then_pops(tmp_path, agent):
    _seed_clean_fast_forward(tmp_path)
    # Create an unrelated dirty file on topic.
    dirty = tmp_path / "scratch.txt"
    dirty.write_text("in-progress\n")

    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main"},
    )
    r = out["rebase_result"]
    assert r["status"] == "clean"
    assert r.get("stashed") is True
    # Stash should have been popped after clean rebase.
    assert dirty.read_text() == "in-progress\n"
    repo = git.Repo(tmp_path)
    assert repo.git.stash("list") == ""


def test_sync_flow_refuses_dirty_worktree_when_skip_stash(tmp_path, agent):
    _seed_clean_fast_forward(tmp_path)
    (tmp_path / "scratch.txt").write_text("in-progress\n")

    out = agent.process(
        "rebase onto main",
        context={
            "repo_path": str(tmp_path), "base": "main", "skip_stash": True,
        },
    )
    r = out["rebase_result"]
    assert r["ok"] is False
    assert "dirty worktree" in r["error"]


# --- sync_flow: conflict pause ------------------------------------------

def test_sync_flow_pauses_on_conflicts(tmp_path, agent):
    _seed_divergence(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={
            "repo_path": str(tmp_path), "base": "main", "skip_llm": True,
        },
    )
    r = out["rebase_result"]
    assert r["status"] == "conflicts"
    assert len(r["conflicts"]) == 1
    c = r["conflicts"][0]
    assert c["path"] == "file.txt"
    assert c["kind"] == "text"
    assert c["recommended_strategy"] == "merge"
    assert c.get("generated") is not True
    hints = " ".join(out["next_actions"])
    assert "paused on 1 conflict" in hints
    assert "context=" in hints  # suggested continue


def test_sync_flow_continue_after_manual_resolution(tmp_path, agent):
    repo = _seed_divergence(tmp_path)
    # Start → pauses on conflict.
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "skip_llm": True},
    )
    assert out["rebase_result"]["status"] == "conflicts"

    # User resolves manually: write a clean version + stage.
    (tmp_path / "file.txt").write_text("merged\n")
    repo.git.add("file.txt")

    out = agent.process(
        "continue rebase",
        context={"repo_path": str(tmp_path), "action": "continue"},
    )
    assert out["rebase_result"]["status"] == "clean"


def test_sync_flow_abort_restores_original_tip(tmp_path, agent):
    repo = _seed_divergence(tmp_path)
    original_head = repo.head.commit.hexsha
    agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "skip_llm": True},
    )
    out = agent.process(
        "abort rebase",
        context={"repo_path": str(tmp_path), "action": "abort"},
    )
    assert out["rebase_result"]["status"] == "aborted"
    assert git.Repo(tmp_path).head.commit.hexsha == original_head


def test_sync_flow_rejects_invalid_action(tmp_path, agent):
    _init_repo(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "action": "explode"},
    )
    r = out["rebase_result"]
    assert r["ok"] is False
    assert "invalid action" in r["error"]


def test_sync_flow_start_refuses_mid_conflict_state(tmp_path, agent):
    _seed_divergence(tmp_path)
    agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "skip_llm": True},
    )
    # Second start without resolving → should refuse.
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "action": "start", "skip_llm": True},
    )
    r = out["rebase_result"]
    assert r["ok"] is False
    assert "mid-conflict" in r["error"]


# --- conflict classification --------------------------------------------

def test_conflict_classifier_flags_generated_lockfile(tmp_path, agent):
    repo = _init_repo(tmp_path)
    (tmp_path / "package-lock.json").write_text('{"name":"a"}\n')
    repo.git.add("package-lock.json")
    repo.index.commit("chore: lock")

    repo.create_head("topic")
    repo.heads["topic"].checkout()
    (tmp_path / "package-lock.json").write_text('{"name":"a","v":1}\n')
    repo.git.add("package-lock.json")
    repo.index.commit("feat: topic")

    repo.heads["main"].checkout()
    (tmp_path / "package-lock.json").write_text('{"name":"a","v":2}\n')
    repo.git.add("package-lock.json")
    repo.index.commit("feat: main")

    repo.heads["topic"].checkout()

    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "skip_llm": True},
    )
    r = out["rebase_result"]
    assert r["status"] == "conflicts"
    c = r["conflicts"][0]
    assert c["generated"] is True
    assert c["recommended_strategy"] == "regenerate"
    hints = " ".join(out["next_actions"])
    assert "regenerate" in hints


# --- LLM conflict suggestions -------------------------------------------

class _FakeLLM:
    def __init__(self, payload: str):
        self.payload = payload
        self.prompts: List[str] = []

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        return SimpleNamespace(content=self.payload)


def test_llm_conflict_suggestion_parses_and_attaches(tmp_path, agent):
    agent._llm = _FakeLLM(json.dumps({
        "merged": "merged\n",
        "confidence": "high",
        "notes": "simple union",
    }))
    _seed_divergence(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main"},
    )
    r = out["rebase_result"]
    c = r["conflicts"][0]
    assert "llm_suggestion" in c
    sug = c["llm_suggestion"]
    assert sug["confidence"] == "high"
    assert sug["merged"] == "merged\n"
    # Prompt carried the path and the raw content (with markers).
    review_prompt = next(
        p for p in agent._llm.prompts if "PATH: file.txt" in p
    )
    assert "<<<<<<<" in review_prompt


def test_llm_conflict_suggestion_rejects_output_with_markers(tmp_path, agent):
    agent._llm = _FakeLLM(json.dumps({
        "merged": "still has <<<<<<< HEAD\n======\n>>>>>>> topic\n",
        "confidence": "high",
        "notes": "",
    }))
    _seed_divergence(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main"},
    )
    c = out["rebase_result"]["conflicts"][0]
    sug = c["llm_suggestion"]
    assert sug["confidence"] == "low"
    assert "discarded" in sug["notes"]
    assert "merged" not in sug


def test_llm_conflict_suggestion_falls_back_on_garbage(tmp_path, agent):
    agent._llm = _FakeLLM("not json at all")
    _seed_divergence(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main"},
    )
    c = out["rebase_result"]["conflicts"][0]
    assert "llm_suggestion" not in c


def test_skip_llm_context_suppresses_llm_path(tmp_path, agent):
    agent._llm = _FakeLLM(json.dumps({
        "merged": "merged\n", "confidence": "high", "notes": "",
    }))
    _seed_divergence(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": "main",
                 "skip_llm": True},
    )
    c = out["rebase_result"]["conflicts"][0]
    assert "llm_suggestion" not in c


# --- recover_flow ---------------------------------------------------------

def _seed_lost_commit(tmp_path: Path) -> str:
    repo = _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("a\n")
    repo.git.add("a.txt")
    repo.index.commit("chore: a")
    lost = repo.head.commit.hexsha
    repo.git.reset("--hard", "HEAD~1")
    return lost


def test_recover_flow_finds_lost_commit(tmp_path, agent):
    lost = _seed_lost_commit(tmp_path)
    out = agent.process(
        "find lost commits",
        context={"repo_path": str(tmp_path), "since_minutes": 60},
    )
    assert out["ok"] is True
    r = out["recover_result"]
    assert r["count"] >= 1
    assert any(e["full_sha"] == lost for e in r["lost"])
    hints = " ".join(out["next_actions"])
    assert "lost commit" in hints


def test_recover_flow_empty_window_reports_none(tmp_path, agent):
    _init_repo(tmp_path)
    out = agent.process(
        "find lost commits",
        context={"repo_path": str(tmp_path), "since_minutes": 60},
    )
    r = out["recover_result"]
    assert r["count"] == 0
    assert "no lost commits" in " ".join(out["next_actions"])


def test_recover_flow_restores_lost_commit_to_new_branch(tmp_path, agent):
    lost = _seed_lost_commit(tmp_path)
    out = agent.process(
        "find lost commits",
        context={
            "repo_path": str(tmp_path),
            "since_minutes": 60,
            "restore": {"sha": lost, "branch": "rescued"},
        },
    )
    rr = out["recover_result"]["restore_result"]
    assert rr["ok"] is True
    assert rr["branch"] == "rescued"
    repo = git.Repo(tmp_path)
    assert "rescued" in [b.name for b in repo.heads]
    assert repo.heads["rescued"].commit.hexsha == lost


def test_recover_flow_refuses_sha_not_in_lost_list(tmp_path, agent):
    _seed_lost_commit(tmp_path)
    out = agent.process(
        "find lost commits",
        context={
            "repo_path": str(tmp_path),
            "since_minutes": 60,
            "restore": {"sha": "0" * 40, "branch": "sneaky"},
        },
    )
    rr = out["recover_result"]["restore_result"]
    assert rr["ok"] is False
    assert "not in the lost-commits list" in rr["error"]
    repo = git.Repo(tmp_path)
    assert "sneaky" not in [b.name for b in repo.heads]


def test_recover_flow_rejects_incomplete_restore_spec(tmp_path, agent):
    _seed_lost_commit(tmp_path)
    out = agent.process(
        "find lost commits",
        context={
            "repo_path": str(tmp_path), "since_minutes": 60,
            "restore": {"sha": "abc"},  # missing branch
        },
    )
    rr = out["recover_result"]["restore_result"]
    assert rr["ok"] is False
    assert "branch" in rr["error"]


def test_recover_flow_refuses_existing_branch(tmp_path, agent):
    lost = _seed_lost_commit(tmp_path)
    repo = git.Repo(tmp_path)
    repo.create_head("already-here")
    out = agent.process(
        "find lost commits",
        context={
            "repo_path": str(tmp_path), "since_minutes": 60,
            "restore": {"sha": lost, "branch": "already-here"},
        },
    )
    rr = out["recover_result"]["restore_result"]
    assert rr["ok"] is False
    assert "already exists" in rr["error"]


# --- Phase-4 promotion check vs Phase-2 stub regression ------------------

def test_phase4_promoted_intents_are_not_dry_run_stubs(agent):
    """sync_flow and recover_flow shouldn't short-circuit into the
    'destructive intent is planned for Phase X' dry-run any more.
    """
    out_recover = agent.process(
        "find lost commits", context={"repo_path": ".", "since_minutes": 60},
    )
    assert "dry_run" not in out_recover or out_recover["dry_run"] is False
    # sync_flow needs an explicit context to actually run, but the
    # Phase-2 stub would have returned dry_run=True unconditionally.
    # Here it should at least reach the recipe execution.
    assert out_recover["intent"] == "recover_flow"


# --- Phase-4.1 polish: hardening the edge cases flagged in #406 review --

@pytest.mark.parametrize("bad_base", ["--exec", "--strategy=theirs", "-i", "-"])
def test_sync_flow_rejects_flag_like_base(tmp_path, agent, bad_base):
    """Belt-and-suspenders: gitpython passes args as argv so this isn't
    a shell-injection surface, but a flag-like `base` would still be
    interpreted as a git option."""
    _init_repo(tmp_path)
    out = agent.process(
        "rebase onto main",
        context={"repo_path": str(tmp_path), "base": bad_base},
    )
    r = out["rebase_result"]
    assert r["ok"] is False
    assert "must not start with '-'" in r["error"]


def test_recover_flow_rejects_entry_with_empty_sha_prefix(tmp_path, agent,
                                                         monkeypatch):
    """Defensive: an entry whose short `sha` is empty must not match any
    requested sha (startswith('') is True for every string)."""
    _init_repo(tmp_path)
    # Force find_lost_commits to return a crafted entry with empty sha
    # so we can exercise the membership guard in isolation.
    def _fake_find(**kwargs):
        return [{"sha": "", "full_sha": "", "subject": "phantom"}]
    monkeypatch.setattr(agent.git, "find_lost_commits", _fake_find)

    out = agent.process(
        "find lost commits",
        context={
            "repo_path": str(tmp_path),
            "restore": {"sha": "deadbeef" * 5, "branch": "attacker"},
        },
    )
    rr = out["recover_result"]["restore_result"]
    assert rr["ok"] is False
    assert "not in the lost-commits list" in rr["error"]
    repo = git.Repo(tmp_path)
    assert "attacker" not in [b.name for b in repo.heads]


def test_resolve_args_drops_none_so_skill_default_applies(tmp_path, agent):
    """Contract guard: when a placeholder resolves to None, the argument
    must be dropped so the skill method's own default kicks in. The
    recover_flow recipe's `{since_minutes}` placeholder is the canonical
    consumer — omitting `since_minutes` from ctx should let
    `find_lost_commits` default to 60.
    """
    _init_repo(tmp_path)
    seen = {}
    real = agent.git.find_lost_commits

    def _wrapped(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    # Use the real impl but capture the kwargs actually passed by the
    # resolver. If None-drop regressed, we'd see since_minutes=None.
    import unittest.mock as _mock
    with _mock.patch.object(agent.git, "find_lost_commits",
                            side_effect=_wrapped):
        agent.process(
            "find lost commits",
            context={"repo_path": str(tmp_path)},  # deliberately no since_minutes
        )
    assert "since_minutes" not in seen, (
        "None-valued placeholder must be dropped so the skill default "
        f"can apply; got kwargs={seen!r}"
    )
