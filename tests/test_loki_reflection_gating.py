"""Tests for the focus_018+ inc.5 reflection-gating filter.

Reflections are no longer prepended to every prompt. They appear only
when high-impact (recurring_failure / model_issue) OR when the user
message is actionable (build / diagnostic intent). Pure chat turns get
no reflection preamble.
"""
import time
from typing import List

import pytest

from src.api import loki_planner
from src.reflection.engine import Reflection


def _refl(category: str, evidence: str = "ev", suggestion: str = "do X") -> Reflection:
    return Reflection(category=category, evidence=evidence, suggestion=suggestion)


# ─── _should_include_reflections logic ──────────────────────────────────────

class TestGatingLogic:
    def test_no_reflections_means_no_inclusion(self):
        assert loki_planner._should_include_reflections("hi", []) is False

    def test_high_impact_always_included_even_on_chat_message(self):
        refls = [_refl("recurring_failure", ".pdf failed 4 times")]
        assert loki_planner._should_include_reflections("hi", refls) is True

    def test_model_issue_always_included(self):
        refls = [_refl("model_issue", "qwen3:1.7b 80% failure")]
        assert loki_planner._should_include_reflections("how are you", refls) is True

    def test_low_impact_excluded_on_chat_message(self):
        refls = [_refl("high_effort", "html avg 5 iter")]
        assert loki_planner._should_include_reflections("hi", refls) is False

    def test_low_impact_included_on_build_message(self):
        refls = [_refl("high_effort", "html avg 5 iter")]
        assert loki_planner._should_include_reflections(
            "build me a page", refls) is True

    def test_low_impact_included_on_diagnostic_message(self):
        refls = [_refl("knowledge_gap", "no DSP examples")]
        assert loki_planner._should_include_reflections(
            "what's the system health?", refls) is True

    @pytest.mark.parametrize("msg", [
        "check my email",
        "tell me a joke",
        "thanks",
        "hi there",
    ])
    def test_low_impact_excluded_on_pure_chat(self, msg):
        refls = [_refl("high_effort", "ev")]
        assert loki_planner._should_include_reflections(msg, refls) is False

    def test_expired_reflections_dont_force_inclusion(self):
        old = _refl("recurring_failure")
        # Force expiration by setting created_at deep in the past.
        old.created_at = time.time() - (100 * 86400)
        old.ttl_days = 7
        assert loki_planner._should_include_reflections("hi", [old]) is False

    def test_mixed_reflections_high_impact_wins(self):
        refls = [
            _refl("high_effort", "low"),
            _refl("recurring_failure", "high"),
        ]
        assert loki_planner._should_include_reflections("hi", refls) is True


# ─── Integration: plan() respects the gate ─────────────────────────────────

class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _CapturingLLM:
    model_name = "fake"
    def __init__(self, response: str):
        self.response = response
        self.captured_prompt = None
    def invoke(self, prompt: str) -> _FakeResponse:
        self.captured_prompt = prompt
        return _FakeResponse(self.response)


def _patch_reflections(monkeypatch, refls):
    monkeypatch.setattr("src.reflection.engine.analyze",
                        lambda max_age_days=7: refls, raising=False)


def test_plan_omits_low_impact_reflections_on_chat(monkeypatch):
    _patch_reflections(monkeypatch, [_refl("high_effort", "html ev")])
    llm = _CapturingLLM('{"reply": "hi", "lookups": []}')
    loki_planner.plan(
        user_prompt="hello there", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm,
    )
    assert "Active reflections" not in llm.captured_prompt
    assert "high_effort" not in llm.captured_prompt


def test_plan_includes_high_impact_reflections_even_on_chat(monkeypatch):
    _patch_reflections(monkeypatch, [
        _refl("recurring_failure", ".pdf failed 4 times — try ReportLab")
    ])
    llm = _CapturingLLM('{"reply": "hi", "lookups": []}')
    loki_planner.plan(
        user_prompt="hello", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm,
    )
    assert "Active reflections" in llm.captured_prompt
    assert "recurring_failure" in llm.captured_prompt


def test_plan_includes_low_impact_when_user_asks_to_build(monkeypatch):
    _patch_reflections(monkeypatch, [_refl("high_effort", "html avg 5 iter")])
    llm = _CapturingLLM('{"reply": "ok", "lookups": []}')
    loki_planner.plan(
        user_prompt="build me a counter app", conversation_history=[],
        notes=[], deferred=[], proactivity=1, llm=llm,
    )
    assert "Active reflections" in llm.captured_prompt
    assert "high_effort" in llm.captured_prompt


def test_plan_includes_low_impact_when_user_asks_diagnostic(monkeypatch):
    _patch_reflections(monkeypatch, [_refl("knowledge_gap", "no DSP exemplars")])
    llm = _CapturingLLM('{"reply": "ok", "lookups": []}')
    loki_planner.plan(
        user_prompt="how is the system health?", conversation_history=[],
        notes=[], deferred=[], proactivity=1, llm=llm,
    )
    assert "Active reflections" in llm.captured_prompt
    assert "knowledge_gap" in llm.captured_prompt
