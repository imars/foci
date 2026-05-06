"""Tests for the post-PR-#501 grounding-failure follow-up (2026-05-07).

Two failures observed in production after #501 merged:

1. Article body request lost grounding. User: "show me text of 'X'" /
   "show me the text" / "what does 'X' say" — _OWN_WORK_INQUIRY_RE
   missed all three (the noun was "text"/"body" not "article"). The
   pre-injected article block didn't fire, the L1 guessed a wrong
   path, the read failed, the L1 declared the article didn't exist.

2. "Our researcher's reports" → researcher dispatch + fabricated
   report. _redirect_researcher_to_lookup only fired when the task
   contained an explicit path; phrases like "look at our researcher's
   reports" or "audit past research" had no path so the redirect
   didn't engage. CORE_PROMPT warned against this pattern but the L1
   ignored the warning.

These tests pin both fixes.
"""
import pytest

from src.api.intent import classify
from src.api.loki_planner import (
    LokiActionPlan,
    _researcher_task_is_inspection,
    _redirect_researcher_to_lookup,
)


# ── Fix 1: widened OWN_WORK_INQUIRY ────────────────────────────────────────

class TestOwnWorkInquiryWidened:
    @pytest.mark.parametrize("prompt", [
        # The actual failing prompt from session 380ba179.
        "Can you show me text of 'Loki in steady state: May 2026'?",
        # The follow-up bare-pronoun version.
        "Can you show me the text?",
        "Great! Can you show me the text?",
        # Other content nouns.
        "show me the body",
        "give me the contents",
        "give me the words",
        # New verbs.
        "open the latest article",
        "fetch me the post",
        "display the most recent piece",
        # what does X say
        "what does 'Loki in steady state' say?",
        "what does \"the steady-state piece\" say",
        "what is in 'the article'",
        # text of pattern
        "the text of 'Loki in steady state'",
        "body of the latest dispatch",
        "contents of that draft",
    ])
    def test_widened_patterns_match(self, prompt):
        r = classify(prompt)
        assert r.is_about_existing_prose, (
            f"is_about_existing_prose=False for: {prompt!r}")

    @pytest.mark.parametrize("prompt", [
        "fix the typo in src/foo.py",
        "build a hello world",
        "what is the weather today",
        "research the GPT-5 announcement",
        "find recent papers on transformers",
    ])
    def test_no_false_positives(self, prompt):
        r = classify(prompt)
        assert not r.is_about_existing_prose, (
            f"unexpected is_about_existing_prose=True for: {prompt!r}")


# ── Fix 2: widened researcher-redirect ────────────────────────────────────

class TestResearcherInspectionDetection:
    @pytest.mark.parametrize("task", [
        "inspect our researcher's reports",
        "look at our researcher's reports, in recent sessions",
        "review the researcher reports",
        "look at recent research reports",
        "audit past research",
        "review our recent reports",
        "review previous reports",
        "review prior reports",
        "what did the researcher find last time",
        "what did our researcher find",
        "are the research reports hallucinated",
        "is our research report accurate",
    ])
    def test_inspection_phrases_detected(self, task):
        assert _researcher_task_is_inspection(task), (
            f"expected inspection-phrase detection for: {task!r}")

    @pytest.mark.parametrize("task", [
        "research the GPT-5 announcement",
        "find recent papers on transformer architectures",
        "fetch information about FastAPI 0.115",
        "look up the latest in webgpu",
        "summarize today's tech news",
    ])
    def test_fresh_research_not_flagged(self, task):
        assert not _researcher_task_is_inspection(task), (
            f"unexpected inspection flag for fresh-research task: {task!r}")


class TestRedirectResearcherToLookup:
    def test_inspection_phrase_redirects_to_glob(self):
        plan = LokiActionPlan(actions=[{
            "agent": "researcher",
            "task": "look at our researcher's reports, in recent sessions",
        }])
        n = _redirect_researcher_to_lookup(plan)
        assert n == 1
        assert plan.actions == []
        assert len(plan.lookups) == 1
        assert plan.lookups[0]["tool"] == "glob"
        assert "research_reports" in plan.lookups[0]["args"]["pattern"]

    def test_path_in_task_still_redirects_to_read_file(self):
        """Existing PR #1d behaviour preserved — explicit path still
        produces a read_file lookup."""
        plan = LokiActionPlan(actions=[{
            "agent": "researcher",
            "task": "audit out/foo/research_reports/2026.yaml",
        }])
        n = _redirect_researcher_to_lookup(plan)
        assert n == 1
        assert plan.lookups[0]["tool"] == "read_file"
        assert plan.lookups[0]["args"]["path"] == "out/foo/research_reports/2026.yaml"

    def test_fresh_research_dispatch_preserved(self):
        """Counter-test: a real research request must NOT be redirected."""
        plan = LokiActionPlan(actions=[{
            "agent": "researcher",
            "task": "research the latest in transformer architectures",
        }])
        n = _redirect_researcher_to_lookup(plan)
        assert n == 0
        assert len(plan.actions) == 1
        assert plan.actions[0]["agent"] == "researcher"

    def test_mixed_redirect(self):
        """Mixed bag: one inspection task + one fresh task. Inspection
        gets redirected, fresh research survives."""
        plan = LokiActionPlan(actions=[
            {"agent": "researcher",
             "task": "audit our recent research reports"},
            {"agent": "researcher",
             "task": "find new papers on quantum computing"},
            {"agent": "writer", "task": "draft an op-ed"},
        ])
        n = _redirect_researcher_to_lookup(plan)
        assert n == 1
        agents = [a.get("agent") for a in plan.actions]
        # Surviving: the fresh-research dispatch + the writer
        assert "researcher" in agents
        assert "writer" in agents
        # Redirected glob lookup added
        assert any(lk.get("tool") == "glob" for lk in plan.lookups)
