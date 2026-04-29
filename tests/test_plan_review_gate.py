"""Tests for the plan-review gate (PR #442 follow-up).

The gate fires in Loki Gold mode (proactivity 1) when the session has
loki-owned todos AND the user replies with a build affirmation
("let's go", "build it", "yes"). Instead of dispatching the pipeline,
Loki re-renders the existing plan and asks the user to confirm. The
NEXT affirmation is what actually launches the pipeline — with the
todos appended to the brief.

Coverage:
  * `_wants_plan_confirmation` detector — hits + misses
  * `_compose_prompt` includes PLAN_CONFIRMATION_GUIDANCE on gate-firing
    turns and suppresses it once the gate has been answered.
  * `plan()` force-stamps the parsed plan to chat shape on a gate-firing
    turn, regardless of what the LLM emitted (defense in depth).
  * `plan()` uses a deterministic re-render of the todos when the LLM
    returns an empty reply.
"""
from typing import List
from unittest.mock import patch

import pytest

from src.api import loki_planner
from src.api.loki_planner import (
    BUILD_GUIDANCE,
    PLAN_CONFIRMATION_GUIDANCE,
    LokiActionPlan,
    _compose_prompt,
    _wants_plan_confirmation,
)


# ─── Detector ───────────────────────────────────────────────────────────────


def _todo(content: str, status: str = "pending", owner: str = "loki") -> dict:
    return {"content": content, "status": status, "owner": owner}


class TestPlanConfirmationDetection:
    def test_fires_on_build_keyword_with_active_todos(self):
        todos = [_todo("Tighten temperature"), _todo("Add schema check")]
        assert _wants_plan_confirmation(
            "build from the plan", todos, plan_review_active=False)

    def test_fires_on_affirmation_with_active_todos(self):
        todos = [_todo("Tighten temperature")]
        for prompt in (
            "yes", "let's go", "make it so", "go ahead", "engage",
            "build from the plan", "do it",
        ):
            assert _wants_plan_confirmation(
                prompt, todos, plan_review_active=False), \
                f"should fire on {prompt!r}"

    def test_no_fire_without_todos(self):
        assert not _wants_plan_confirmation(
            "build it", [], plan_review_active=False)

    def test_no_fire_when_todos_all_done(self):
        # A completed plan should not block fresh builds.
        todos = [_todo("a", status="done"), _todo("b", status="done")]
        assert not _wants_plan_confirmation(
            "let's go", todos, plan_review_active=False)

    def test_no_fire_when_already_active(self):
        # Gate has already been shown to the user — this turn IS the
        # answer to it, not a re-trigger.
        todos = [_todo("Tighten temperature")]
        assert not _wants_plan_confirmation(
            "yes", todos, plan_review_active=True)

    def test_no_fire_on_chat_messages(self):
        todos = [_todo("Tighten temperature")]
        for prompt in (
            "what do you think of those todos?",
            "actually let me ask first",
            "hmm",
        ):
            assert not _wants_plan_confirmation(
                prompt, todos, plan_review_active=False), \
                f"should not fire on chat prompt {prompt!r}"

    def test_filters_out_non_loki_todos(self):
        # Pipeline-seeded planner todos should not gate user requests.
        planner_todos = [
            {"content": "Run the architect", "status": "pending",
             "owner": "planner"},
            {"content": "Run the coder", "status": "pending",
             "owner": "planner"},
        ]
        assert not _wants_plan_confirmation(
            "build it", planner_todos, plan_review_active=False)


# ─── Compose prompt ─────────────────────────────────────────────────────────


def test_gate_firing_includes_plan_confirmation_guidance():
    todos = [
        _todo("Tighten researcher temperature from 0.7 to 0.3"),
        _todo("Add citation schema check"),
    ]
    prompt = _compose_prompt(
        "build from the plan", "no prior context.",
        proactivity=1, loki_todos=todos, plan_review_active=False,
    )
    assert "[PLAN-REVIEW GATE" in prompt
    # The existing todos are listed verbatim so the LLM can re-render them.
    assert "Tighten researcher temperature from 0.7 to 0.3" in prompt
    assert "Add citation schema check" in prompt
    # And BUILD_GUIDANCE is suppressed — the user is approving an
    # existing plan, not asking for a fresh build.
    assert BUILD_GUIDANCE not in prompt


def test_gate_active_suppresses_guidance():
    """Once we've asked the user to confirm, the next affirmation should
    flow through BUILD_GUIDANCE (so it actually dispatches), not retrigger
    the gate."""
    todos = [_todo("Tighten temperature")]
    prompt = _compose_prompt(
        "yes", "no prior context.",
        proactivity=1, loki_todos=todos, plan_review_active=True,
    )
    assert "[PLAN-REVIEW GATE" not in prompt
    assert BUILD_GUIDANCE in prompt


def test_no_gate_without_todos():
    prompt = _compose_prompt(
        "build a hello world app", "no prior context.",
        proactivity=1, loki_todos=[], plan_review_active=False,
    )
    assert "[PLAN-REVIEW GATE" not in prompt
    assert BUILD_GUIDANCE in prompt


# ─── plan(): force-chat-shape on gate-firing turn ───────────────────────────


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _ScriptedLLM:
    model_name = "fake-llm"

    def __init__(self, responses: List[str]):
        self._responses = list(responses)
        self.calls: List[str] = []

    def invoke(self, prompt: str) -> _FakeResponse:
        self.calls.append(prompt)
        if not self._responses:
            raise AssertionError("LLM called more times than scripted")
        return _FakeResponse(self._responses.pop(0))


def _no_reflections(monkeypatch):
    monkeypatch.setattr(
        "src.reflection.engine.analyze", lambda: [], raising=False)
    monkeypatch.setattr(
        "src.reflection.engine.format_reflections", lambda _r: "", raising=False)


def test_gate_forces_chat_shape_regardless_of_llm(monkeypatch):
    """Even if the LLM ignores the guidance and returns run_pipeline=true
    with architect actions, the runtime relies on plan_review_pending —
    so plan() must force chat-shape before returning."""
    _no_reflections(monkeypatch)

    todos = [_todo("Tighten researcher temperature")]
    # LLM goes rogue: tries to dispatch architect.
    rogue = (
        '{"reply": "On it.",'
        ' "actions": [{"agent": "architect", "task": "build it"}],'
        ' "notes": [], "defer": [], "run_pipeline": true,'
        ' "lookups": [], "todos": []}'
    )
    llm = _ScriptedLLM([rogue])

    plan = loki_planner.plan(
        user_prompt="build from the plan",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=todos, plan_review_active=False,
    )
    # Force-stamp wins. The runtime trusts plan_review_pending.
    assert plan.plan_review_pending is True
    assert plan.run_pipeline is False
    assert plan.actions == []
    assert plan.todos == []
    assert plan.lookups == []
    # The LLM's reply (even if non-ideal) is preserved when non-empty.
    assert plan.reply == "On it."
    # Single LLM call: the gate short-circuits the lookup loop.
    assert len(llm.calls) == 1


def test_gate_renders_fallback_reply_if_llm_empty(monkeypatch):
    """If the LLM returns an empty reply, plan() falls back to a
    deterministic re-render so the user always sees the plan + question."""
    _no_reflections(monkeypatch)

    todos = [
        _todo("Tighten researcher temperature"),
        _todo("Add citation schema check"),
    ]
    empty = (
        '{"reply": "", "actions": [], "notes": [], "defer": [],'
        ' "run_pipeline": false, "lookups": [], "todos": []}'
    )
    llm = _ScriptedLLM([empty])

    plan = loki_planner.plan(
        user_prompt="let's go",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=todos, plan_review_active=False,
    )
    assert plan.plan_review_pending is True
    # Deterministic re-render: numbered list + confirmation question.
    assert "Tighten researcher temperature" in plan.reply
    assert "Add citation schema check" in plan.reply
    assert ("confirm" in plan.reply.lower()
            or "as-is" in plan.reply.lower()
            or "amend" in plan.reply.lower())


def test_gate_inactive_when_already_answered(monkeypatch):
    """When plan_review_active=True (the user is answering the prior
    confirmation prompt), plan() must NOT short-circuit — it should run
    the normal flow so the affirmation can drive a real dispatch."""
    _no_reflections(monkeypatch)

    todos = [_todo("Tighten temperature")]
    confirmed = (
        '{"reply": "Engaging.",'
        ' "actions": [], "notes": [], "defer": [], "run_pipeline": true,'
        ' "lookups": [], "todos": []}'
    )
    llm = _ScriptedLLM([confirmed])

    plan = loki_planner.plan(
        user_prompt="yes",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=todos, plan_review_active=True,
    )
    # No gate — the LLM's run_pipeline=true is honored.
    assert plan.plan_review_pending is False
    assert plan.run_pipeline is True
    assert plan.reply == "Engaging."


def test_no_gate_without_todos_returns_normal_plan(monkeypatch):
    """No loki-owned todos in the session → no gate, plan flows normally."""
    _no_reflections(monkeypatch)

    normal = (
        '{"reply": "On it.", "actions": [],'
        ' "notes": [], "defer": [], "run_pipeline": true,'
        ' "lookups": [], "todos": []}'
    )
    llm = _ScriptedLLM([normal])

    plan = loki_planner.plan(
        user_prompt="build a hello world app",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=[], plan_review_active=False,
    )
    assert plan.plan_review_pending is False
    assert plan.run_pipeline is True


# ─── LokiActionPlan default ─────────────────────────────────────────────────


def test_plan_review_pending_defaults_to_false():
    plan = LokiActionPlan()
    assert plan.plan_review_pending is False
