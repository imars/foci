"""Tests for L1 planner routing guards (PR 1c + 1d).

PR 1c: git_expert listed as a standalone dispatch target in CORE_PROMPT.
PR 1d: structural redirect — researcher dispatches that reference a local
       file path get rewritten as read_file lookups in the lookup loop.
"""
import pytest

from src.api import loki_planner as lp
from src.api.loki_planner import (
    CORE_PROMPT,
    LokiActionPlan,
    _extract_local_path,
    _redirect_researcher_to_lookup,
)


# ── PR 1c — git_expert exposure in CORE_PROMPT ─────────────────────────────

class TestGitExpertExposure:
    def test_git_expert_listed_as_agent(self):
        """CORE_PROMPT must list git_expert so the LLM knows to dispatch it."""
        assert "git_expert" in CORE_PROMPT
        # The description must distinguish git_expert from developer
        # (the previous catch-all path) — the whole point of PR 1c.
        assert "single-shot" in CORE_PROMPT.lower() or "SINGLE-SHOT" in CORE_PROMPT

    def test_git_expert_dispatch_shape_documented(self):
        """The example dispatch shape must be in the prompt so the LLM
        emits the right JSON envelope."""
        assert '"agent":"git_expert"' in CORE_PROMPT


# ── PR 1d — _extract_local_path ────────────────────────────────────────────

class TestExtractLocalPath:
    @pytest.mark.parametrize("task,expected", [
        ("read src/api/loki_planner.py", "src/api/loki_planner.py"),
        ("inspect tests/test_runtime_wrapper.py please", "tests/test_runtime_wrapper.py"),
        ("look at out/loki/research_reports/2026-05-04.yaml",
         "out/loki/research_reports/2026-05-04.yaml"),
        ("summarize loki-site/articles/news/2026-05-04-foo.md",
         "loki-site/articles/news/2026-05-04-foo.md"),
        ("review config/agents/writer.md", "config/agents/writer.md"),
        ("audit scripts/regression_test.py", "scripts/regression_test.py"),
    ])
    def test_path_detected(self, task, expected):
        assert _extract_local_path(task) == expected

    @pytest.mark.parametrize("task", [
        "find recent papers on transformers",
        "what's the weather in NYC",
        "summarise yesterday's tech news",
        "research the GPT-5 announcement",
        "",
        None,
    ])
    def test_no_path_in_task(self, task):
        assert _extract_local_path(task) is None

    def test_path_without_known_extension_ignored(self):
        # "src/api/loki_planner" has no extension — don't match;
        # we only redirect when there's a clear file.
        assert _extract_local_path("look at src/api/loki_planner") is None

    def test_path_with_unknown_extension_ignored(self):
        # Exotic extensions aren't in the allowlist (we keep redirect
        # tight); fall through to whatever the planner originally chose.
        assert _extract_local_path("read src/foo.exotic") is None


# ── PR 1d — _redirect_researcher_to_lookup ─────────────────────────────────

class TestRedirectResearcherToLookup:
    def test_redirects_researcher_with_local_path(self):
        plan = LokiActionPlan(
            actions=[{"agent": "researcher", "task": "audit src/api/loki_planner.py for hallucinations"}]
        )
        n = _redirect_researcher_to_lookup(plan)
        assert n == 1
        assert plan.actions == []
        assert len(plan.lookups) == 1
        assert plan.lookups[0]["tool"] == "read_file"
        assert plan.lookups[0]["args"]["path"] == "src/api/loki_planner.py"

    def test_keeps_researcher_when_no_local_path(self):
        plan = LokiActionPlan(
            actions=[{"agent": "researcher", "task": "find recent transformer papers"}]
        )
        n = _redirect_researcher_to_lookup(plan)
        assert n == 0
        assert len(plan.actions) == 1
        assert plan.actions[0]["agent"] == "researcher"
        assert plan.lookups == []

    def test_keeps_non_researcher_actions(self):
        plan = LokiActionPlan(
            actions=[
                {"agent": "writer", "task": "draft an op-ed about src/foo.py"},
                {"agent": "analyst", "task": "show signal counts in src/foo.py"},
            ]
        )
        n = _redirect_researcher_to_lookup(plan)
        assert n == 0
        # Writer/analyst with paths in their tasks are NOT redirected —
        # the guard is researcher-specific (writer/analyst paths often
        # signal context, not file-read intent).
        assert len(plan.actions) == 2

    def test_mixed_actions_partial_redirect(self):
        plan = LokiActionPlan(
            actions=[
                {"agent": "researcher", "task": "look at out/foo/research_reports/2026.yaml"},
                {"agent": "researcher", "task": "find recent papers"},
                {"agent": "writer", "task": "summarize the report"},
            ]
        )
        n = _redirect_researcher_to_lookup(plan)
        assert n == 1
        # Surviving actions: the second researcher (no path) + the writer.
        assert len(plan.actions) == 2
        agents = [a.get("agent") for a in plan.actions]
        assert "writer" in agents
        assert "researcher" in agents  # the path-free one survived
        assert len(plan.lookups) == 1

    def test_empty_actions_is_noop(self):
        plan = LokiActionPlan(actions=[])
        assert _redirect_researcher_to_lookup(plan) == 0
        assert plan.actions == []
        assert plan.lookups == []
