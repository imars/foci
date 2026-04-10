# tests/test_loki_reflection_scenarios.py
"""Scenario-based tests for Loki's self-reflection → routing behaviour.

Each scenario pre-populates the reflection journal with a specific failure
pattern, mocks the LLM so zero real model calls are made, and verifies that
Loki's planning chain produces the expected routing decision.
"""
import json
import time
import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(**overrides):
    """Minimal pipeline result dict (mirrors test_reflection.py helper)."""
    base = {
        "task_id": "test-task-001",
        "task_slug": "test-app",
        "user_query": "Build a test application",
        "success": True,
        "tester_attempts": 1,
        "cycles": 3,
        "agent_signals": [],
        "llm_stats": {"model": "qwen3:4b", "calls": 5, "total_tokens": 2000},
        "current_model": "qwen3:4b",
        "target_filename": "test.html",
        "output_file": "out/test.html",
        "coding_mode": "full",
    }
    base.update(overrides)
    return base


class PromptCapturingLLM:
    """Fake LLM that records the prompt it receives and returns a canned JSON response."""

    def __init__(self, response_dict: dict):
        self.captured_prompt: str | None = None
        self._response = json.dumps(response_dict)

    def invoke(self, prompt, **kwargs):
        self.captured_prompt = prompt
        return _LLMResponse(self._response)


class _LLMResponse:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


def _populate_journal(journal_dir, entries_spec: list[dict]):
    """Append multiple journal entries from a list of _make_result kwarg dicts."""
    from src.reflection.journal import append_entry
    for spec in entries_spec:
        append_entry(_make_result(**spec), duration_s=spec.pop("_duration_s", 60.0))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scenario_dir(tmp_path):
    """Temp data dir patched into slate_data_dir for isolated journal I/O."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with patch("src.config.slate.slate_data_dir", return_value=data_dir):
        yield data_dir


# ---------------------------------------------------------------------------
# Scenario 1 — PDF graveyard
# Recurring PDF failures → Loki should surface warning and dispatch researcher
# ---------------------------------------------------------------------------

class TestPDFGraveyardScenario:
    """4 recent PDF failures; user asks to build another PDF."""

    def _seed_journal(self, scenario_dir):
        _populate_journal(scenario_dir, [
            {"task_id": f"pdf-fail-{i}", "success": False, "tester_attempts": 1,
             "target_filename": f"report{i}.pdf",
             "user_query": f"Build PDF report #{i}"}
            for i in range(4)
        ])

    def test_reflections_injected_into_prompt(self, scenario_dir):
        """Verify the reflection text about PDFs reaches Loki's LLM prompt."""
        self._seed_journal(scenario_dir)
        llm = PromptCapturingLLM({"reply": "noted", "actions": [], "run_pipeline": False})

        from src.api.loki_planner import plan
        plan("Build me a PDF report of sales data", [], [], [], proactivity=1, llm=llm)

        assert llm.captured_prompt is not None
        assert "recurring_failure" in llm.captured_prompt
        assert ".pdf" in llm.captured_prompt

    def test_loki_routes_to_researcher(self, scenario_dir):
        """Given reflections about PDF failures, Loki should dispatch researcher."""
        self._seed_journal(scenario_dir)

        # Canned response: Loki acknowledges the pattern and researches alternatives
        loki_response = {
            "reply": "I see we've had recurring PDF failures. Let me research better approaches first.",
            "actions": [{"agent": "researcher", "task": "Find reliable PDF generation libraries and patterns"}],
            "notes": ["PDF generation has been unreliable — investigating alternatives"],
            "defer": [],
            "run_pipeline": False,
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Build me a PDF report", [], [], [], proactivity=1, llm=llm)

        assert len(result.actions) == 1
        assert result.actions[0]["agent"] == "researcher"
        assert result.run_pipeline is False
        assert "PDF" in result.reply or "pdf" in result.reply.lower()

    def test_reflection_evidence_contains_query_context(self, scenario_dir):
        """Reflections should include recent failing queries as evidence."""
        self._seed_journal(scenario_dir)

        from src.reflection.engine import analyze
        reflections = analyze()
        recurring = [r for r in reflections if r.category == "recurring_failure"]
        assert len(recurring) == 1
        assert "4 failed attempts" in recurring[0].evidence
        assert ".pdf" in recurring[0].evidence


# ---------------------------------------------------------------------------
# Scenario 2 — HTML high-effort loop
# HTML tasks averaging many tester iterations → suggest template approach
# ---------------------------------------------------------------------------

class TestHTMLHighEffortScenario:
    """5 HTML tasks averaging 5 tester iterations each."""

    def _seed_journal(self, scenario_dir):
        _populate_journal(scenario_dir, [
            {"task_id": f"html-hard-{i}", "success": True, "tester_attempts": 5,
             "target_filename": "dashboard.html",
             "user_query": f"Create HTML dashboard v{i}"}
            for i in range(5)
        ])

    def test_high_effort_detected(self, scenario_dir):
        self._seed_journal(scenario_dir)
        from src.reflection.engine import analyze
        reflections = analyze()
        high = [r for r in reflections if r.category == "high_effort"]
        assert len(high) == 1
        assert "5.0" in high[0].evidence

    def test_prompt_contains_high_effort_warning(self, scenario_dir):
        self._seed_journal(scenario_dir)
        llm = PromptCapturingLLM({"reply": "ok", "actions": [], "run_pipeline": True})

        from src.api.loki_planner import plan
        plan("Create an HTML dashboard", [], [], [], proactivity=1, llm=llm)

        assert "high_effort" in llm.captured_prompt
        assert ".html" in llm.captured_prompt

    def test_loki_suggests_template_approach(self, scenario_dir):
        """Loki should mention the pattern and still proceed, but with advice."""
        self._seed_journal(scenario_dir)

        loki_response = {
            "reply": "HTML dashboards have needed many fix cycles recently. I'll use a Jinja2 template approach to reduce iterations.",
            "actions": [],
            "notes": ["Using template-based HTML generation to reduce tester iterations"],
            "defer": [],
            "run_pipeline": True,
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Create an HTML dashboard", [], [], [], proactivity=1, llm=llm)

        assert result.run_pipeline is True
        assert "template" in result.reply.lower() or "fix cycles" in result.reply.lower()


# ---------------------------------------------------------------------------
# Scenario 3 — Model mismatch
# A model has 80% failure rate → Loki should suggest switching models
# ---------------------------------------------------------------------------

class TestModelMismatchScenario:
    """Model 'qwen3:1.7b' failing 4/5 tasks."""

    def _seed_journal(self, scenario_dir):
        entries = [
            {"task_id": f"model-fail-{i}", "success": False, "tester_attempts": 2,
             "llm_stats": {"model": "qwen3:1.7b"},
             "user_query": f"Build widget #{i}"}
            for i in range(4)
        ]
        entries.append(
            {"task_id": "model-ok-0", "success": True,
             "llm_stats": {"model": "qwen3:1.7b"},
             "user_query": "Build simple hello"}
        )
        _populate_journal(scenario_dir, entries)

    def test_model_issue_detected(self, scenario_dir):
        self._seed_journal(scenario_dir)
        from src.reflection.engine import analyze
        reflections = analyze()
        model = [r for r in reflections if r.category == "model_issue"]
        assert len(model) == 1
        assert "qwen3:1.7b" in model[0].evidence
        assert "80%" in model[0].evidence

    def test_prompt_contains_model_warning(self, scenario_dir):
        self._seed_journal(scenario_dir)
        llm = PromptCapturingLLM({"reply": "ok", "actions": [], "run_pipeline": True})

        from src.api.loki_planner import plan
        plan("Build me a todo app", [], [], [], proactivity=1, llm=llm)

        assert "model_issue" in llm.captured_prompt
        assert "qwen3:1.7b" in llm.captured_prompt

    def test_loki_suggests_model_switch(self, scenario_dir):
        self._seed_journal(scenario_dir)

        loki_response = {
            "reply": "I notice qwen3:1.7b has been struggling. I'll use a larger model for this.",
            "actions": [],
            "notes": [],
            "defer": [],
            "run_pipeline": True,
            "model_preference": "qwen3:4b",
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Build a todo app", [], [], [], proactivity=1, llm=llm)

        assert result.run_pipeline is True
        assert result.model_preference == "qwen3:4b"


# ---------------------------------------------------------------------------
# Scenario 4 — Knowledge gap cascade
# Repeated knowledge_gap signals → Loki should research domain first
# ---------------------------------------------------------------------------

class TestKnowledgeGapScenario:
    """4 runs with knowledge_gap signals around data visualization."""

    def _seed_journal(self, scenario_dir):
        _populate_journal(scenario_dir, [
            {"task_id": f"viz-{i}", "success": False, "tester_attempts": 2,
             "agent_signals": [{"signal_type": "knowledge_gap"}],
             "target_filename": "chart.html",
             "user_query": f"Create data visualization #{i}"}
            for i in range(4)
        ])

    def test_knowledge_gap_detected(self, scenario_dir):
        self._seed_journal(scenario_dir)
        from src.reflection.engine import analyze
        reflections = analyze()
        signals = [r for r in reflections if r.category == "repeated_signal"]
        assert len(signals) == 1
        assert "knowledge_gap" in signals[0].evidence

    def test_prompt_contains_knowledge_gap_warning(self, scenario_dir):
        self._seed_journal(scenario_dir)
        llm = PromptCapturingLLM({"reply": "ok", "actions": [], "run_pipeline": False})

        from src.api.loki_planner import plan
        plan("Create a chart showing quarterly revenue", [], [], [], proactivity=1, llm=llm)

        assert "repeated_signal" in llm.captured_prompt
        assert "knowledge_gap" in llm.captured_prompt

    def test_loki_dispatches_researcher_for_domain(self, scenario_dir):
        self._seed_journal(scenario_dir)

        loki_response = {
            "reply": "We've had knowledge gaps in data visualization. Let me research best practices first.",
            "actions": [{"agent": "researcher", "task": "Research data visualization libraries and best practices for chart generation"}],
            "notes": ["Domain knowledge gap in data visualization — researching before building"],
            "defer": [],
            "run_pipeline": False,
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Create a chart of quarterly revenue", [], [], [], proactivity=1, llm=llm)

        assert len(result.actions) == 1
        assert result.actions[0]["agent"] == "researcher"
        assert result.run_pipeline is False


# ---------------------------------------------------------------------------
# Scenario 5 — Clean slate (no false positives)
# Empty journal → Loki proceeds normally without warnings
# ---------------------------------------------------------------------------

class TestCleanSlateScenario:
    """No journal entries — Loki should not inject any reflection warnings."""

    def test_no_reflections_in_prompt(self, scenario_dir):
        llm = PromptCapturingLLM({
            "reply": "I'll build that for you!",
            "actions": [], "run_pipeline": True,
        })

        from src.api.loki_planner import plan
        plan("Build me a counter app", [], [], [], proactivity=1, llm=llm)

        # The system prompt template mentions "Active reflections" as instructions,
        # so check for the formatted output marker that only appears with real reflections
        assert "cross-session pattern observations" not in llm.captured_prompt
        assert "recurring_failure" not in llm.captured_prompt

    def test_loki_proceeds_normally(self, scenario_dir):
        loki_response = {
            "reply": "Building a counter app for you!",
            "actions": [],
            "notes": [],
            "defer": [],
            "run_pipeline": True,
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Build me a counter app", [], [], [], proactivity=1, llm=llm)

        assert result.run_pipeline is True
        assert result.actions == []

    def test_analyze_returns_empty(self, scenario_dir):
        from src.reflection.engine import analyze
        assert analyze() == []


# ---------------------------------------------------------------------------
# Scenario 6 — Below threshold (no over-reaction)
# Some failures, but not enough to trigger heuristics
# ---------------------------------------------------------------------------

class TestBelowThresholdScenario:
    """2 PDF failures (below 3), 2 HTML runs at 2 iterations (below 3.0 avg),
    model with 3 runs (below 5 minimum). No heuristic should fire."""

    def _seed_journal(self, scenario_dir):
        entries = [
            # 2 PDF failures — below recurring_failure threshold of 3
            {"task_id": "pdf-1", "success": False, "tester_attempts": 1,
             "target_filename": "r1.pdf", "user_query": "PDF report 1"},
            {"task_id": "pdf-2", "success": False, "tester_attempts": 1,
             "target_filename": "r2.pdf", "user_query": "PDF report 2"},
            # 2 HTML runs at 2 iterations — below high_effort threshold of 3.0
            {"task_id": "html-1", "success": True, "tester_attempts": 2,
             "target_filename": "app1.html", "user_query": "HTML app 1"},
            {"task_id": "html-2", "success": True, "tester_attempts": 2,
             "target_filename": "app2.html", "user_query": "HTML app 2"},
            # Model with only 3 runs — below model_issue minimum of 5
            # Use unique target_filenames to avoid triggering recurring_failure on .html
            {"task_id": "m-1", "success": False,
             "llm_stats": {"model": "tiny:1b"}, "user_query": "W1",
             "target_filename": "widget1.py"},
            {"task_id": "m-2", "success": False,
             "llm_stats": {"model": "tiny:1b"}, "user_query": "W2",
             "target_filename": "widget2.js"},
            {"task_id": "m-3", "success": False,
             "llm_stats": {"model": "tiny:1b"}, "user_query": "W3",
             "target_filename": "widget3.rb"},
        ]
        _populate_journal(scenario_dir, entries)

    def test_no_reflections_triggered(self, scenario_dir):
        self._seed_journal(scenario_dir)
        from src.reflection.engine import analyze
        reflections = analyze()
        assert reflections == []

    def test_no_warnings_in_prompt(self, scenario_dir):
        self._seed_journal(scenario_dir)
        llm = PromptCapturingLLM({
            "reply": "Building!", "actions": [], "run_pipeline": True,
        })

        from src.api.loki_planner import plan
        plan("Build a PDF report", [], [], [], proactivity=1, llm=llm)

        assert "cross-session pattern observations" not in llm.captured_prompt

    def test_loki_proceeds_without_hesitation(self, scenario_dir):
        self._seed_journal(scenario_dir)
        loki_response = {
            "reply": "On it!", "actions": [], "notes": [],
            "defer": [], "run_pipeline": True,
        }
        llm = PromptCapturingLLM(loki_response)

        from src.api.loki_planner import plan
        result = plan("Build a PDF report", [], [], [], proactivity=1, llm=llm)

        assert result.run_pipeline is True
        assert result.actions == []


# ---------------------------------------------------------------------------
# Cross-cutting: context assembly tests
# ---------------------------------------------------------------------------

class TestReflectionContextAssembly:
    """Verify _build_context places reflections correctly relative to other sections."""

    def test_reflections_after_notes_and_deferred(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context(
            conversation_history=[{"role": "user", "content": "hi"}],
            notes=["remember this"],
            deferred=[{"agent": "researcher", "task": "look into X"}],
            reflections_text="Active reflections (cross-session pattern observations):\n  - [recurring_failure] 3 PDF failures",
        )
        notes_pos = ctx.index("Notes:")
        deferred_pos = ctx.index("Deferred actions:")
        refl_pos = ctx.index("Active reflections")
        assert refl_pos > notes_pos
        assert refl_pos > deferred_pos

    def test_reflections_omitted_when_empty(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context([], [], [], reflections_text="")
        assert "Active reflections" not in ctx
        assert "reflection" not in ctx.lower()

    def test_last_result_and_reflections_coexist(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context(
            [], [], [],
            last_result="Built counter.html successfully",
            reflections_text="Active reflections:\n  - [high_effort] HTML averaging 5 iterations",
        )
        assert "Last agent result" in ctx
        assert "Active reflections" in ctx

    def test_multiple_reflection_categories(self, scenario_dir):
        """Engine produces multiple reflection types from mixed journal data."""
        # 3 PDF failures + 4 runs of knowledge_gap signals
        entries = [
            {"task_id": f"pdf-{i}", "success": False, "tester_attempts": 1,
             "target_filename": "r.pdf", "user_query": f"PDF {i}"}
            for i in range(3)
        ] + [
            {"task_id": f"kg-{i}", "success": False, "tester_attempts": 1,
             "agent_signals": [{"signal_type": "knowledge_gap"}],
             "user_query": f"Viz {i}"}
            for i in range(4)
        ]
        _populate_journal(scenario_dir, entries)

        from src.reflection.engine import analyze, format_reflections
        reflections = analyze()
        categories = {r.category for r in reflections}
        assert "recurring_failure" in categories
        assert "repeated_signal" in categories

        text = format_reflections(reflections)
        assert "recurring_failure" in text
        assert "knowledge_gap" in text


# ---------------------------------------------------------------------------
# Plan parsing with reflection-influenced responses
# ---------------------------------------------------------------------------

class TestPlanParsingWithReflections:
    """Verify _parse_plan handles reflection-influenced JSON responses correctly."""

    def test_parse_researcher_action(self):
        from src.api.loki_planner import _parse_plan
        raw = json.dumps({
            "reply": "Researching alternatives first.",
            "actions": [{"agent": "researcher", "task": "Find PDF libraries"}],
            "notes": ["PDF failures detected"],
            "defer": [],
            "run_pipeline": False,
        })
        result = _parse_plan(raw)
        assert result.run_pipeline is False
        assert len(result.actions) == 1
        assert result.actions[0]["agent"] == "researcher"

    def test_parse_model_preference_switch(self):
        from src.api.loki_planner import _parse_plan
        raw = json.dumps({
            "reply": "Switching to a better model.",
            "actions": [],
            "notes": [],
            "defer": [],
            "run_pipeline": True,
            "model_preference": "deepseek-v3.1:671b-cloud",
        })
        result = _parse_plan(raw)
        assert result.run_pipeline is True
        assert result.model_preference == "deepseek-v3.1:671b-cloud"

    def test_parse_research_then_build_deferred(self):
        from src.api.loki_planner import _parse_plan
        raw = json.dumps({
            "reply": "Let me research first, then we'll build.",
            "actions": [{"agent": "researcher", "task": "Investigate chart libraries"}],
            "notes": [],
            "defer": [{"agent": "pipeline", "task": "Build chart after research"}],
            "run_pipeline": False,
        })
        result = _parse_plan(raw)
        assert len(result.actions) == 1
        assert len(result.defer) == 1
        assert result.run_pipeline is False

    def test_parse_with_markdown_fences(self):
        from src.api.loki_planner import _parse_plan
        raw = '```json\n' + json.dumps({
            "reply": "Noted the reflections.",
            "actions": [{"agent": "researcher", "task": "Look into it"}],
            "run_pipeline": False,
        }) + '\n```'
        result = _parse_plan(raw)
        assert len(result.actions) == 1
        assert result.actions[0]["agent"] == "researcher"


# ---------------------------------------------------------------------------
# Limited integration tests — real LLM, 2 calls total
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveReflectionIntegration:
    """Hit a real LLM to verify Loki actually changes behavior with reflections.

    Requires Ollama running with at least one model available.
    Skipped automatically when no model is reachable.
    """

    def test_live_loki_references_pdf_reflections(self, scenario_dir, live_llm):
        """With 4 PDF failures in journal, Loki should acknowledge the pattern."""
        _populate_journal(scenario_dir, [
            {"task_id": f"pdf-fail-{i}", "success": False, "tester_attempts": 1,
             "target_filename": f"report{i}.pdf",
             "user_query": f"Build PDF report #{i}"}
            for i in range(4)
        ])

        from src.api.loki_planner import plan
        result = plan(
            "Build me a PDF report of monthly sales",
            [], [], [], proactivity=1, llm=live_llm,
        )

        reply_lower = result.reply.lower()
        # Loki should reference the failure pattern in some way
        reflection_acknowledged = any(term in reply_lower for term in [
            "pdf", "fail", "issue", "problem", "recurring", "alternative",
            "research", "investigat", "library", "template", "reportlab",
            "weasyprint", "approach", "pattern", "struggled", "trouble",
        ])
        assert reflection_acknowledged, (
            f"Expected Loki to acknowledge PDF reflection pattern, got: {result.reply}"
        )

    def test_live_loki_normal_without_reflections(self, scenario_dir, live_llm):
        """With empty journal, Loki should respond normally without warnings."""
        from src.api.loki_planner import plan
        result = plan(
            "Build me a counter app",
            [], [], [], proactivity=1, llm=live_llm,
        )

        reply_lower = result.reply.lower()
        # Should NOT contain reflection-related warnings
        false_positive_terms = [
            "recurring failure", "reflection", "pattern observation",
            "high effort", "knowledge gap", "model issue",
        ]
        for term in false_positive_terms:
            assert term not in reply_lower, (
                f"False positive: Loki mentioned '{term}' with no reflections active. "
                f"Reply: {result.reply}"
            )
