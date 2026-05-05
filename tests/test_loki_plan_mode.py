"""Tests for Phase 2 plan-mode (!plan escape hatch).

Covers:
  * PLAN_MODE_GUIDANCE injection in _compose_prompt when plan_only=True
  * Suppression when plan_only=False
  * The constant exists and is non-empty
"""
import pytest

from src.api.loki_planner import (
    PLAN_MODE_GUIDANCE,
    BUILD_GUIDANCE,
    EDIT_GUIDANCE,
    _compose_prompt,
)


# ── Constant exists ────────────────────────────────────────────────────────

def test_plan_mode_guidance_constant_present():
    assert isinstance(PLAN_MODE_GUIDANCE, str)
    assert len(PLAN_MODE_GUIDANCE) > 100
    # The contract: forbid actions, run_pipeline, write tools.
    assert "FORBIDDEN" in PLAN_MODE_GUIDANCE
    assert "actions" in PLAN_MODE_GUIDANCE.lower()
    assert "run_pipeline" in PLAN_MODE_GUIDANCE.lower()
    assert "todos" in PLAN_MODE_GUIDANCE.lower()


# ── Injection / suppression ────────────────────────────────────────────────

def test_plan_only_injects_plan_mode_guidance():
    prompt = _compose_prompt(
        "migrate auth to OAuth", "ctx", proactivity=1, plan_only=True)
    assert PLAN_MODE_GUIDANCE in prompt


def test_plan_only_false_suppresses_plan_mode_guidance():
    prompt = _compose_prompt(
        "migrate auth to OAuth", "ctx", proactivity=1, plan_only=False)
    assert PLAN_MODE_GUIDANCE not in prompt


def test_plan_only_default_is_false():
    """Default behaviour must NOT inject plan mode — only the explicit
    escape hatch triggers it."""
    prompt = _compose_prompt("build me a thing", "ctx", proactivity=1)
    assert PLAN_MODE_GUIDANCE not in prompt


def test_plan_only_appears_after_other_guidance():
    """PLAN_MODE_GUIDANCE comes last so it overrides any earlier section
    that suggests dispatching agents or writing files."""
    prompt = _compose_prompt(
        "fix the typo in src/foo.py", "ctx",
        proactivity=1, plan_only=True)
    # Both EDIT_GUIDANCE (iterative keyword "fix") and PLAN_MODE_GUIDANCE
    # are present, but PLAN_MODE_GUIDANCE comes after.
    assert EDIT_GUIDANCE in prompt
    assert PLAN_MODE_GUIDANCE in prompt
    assert prompt.index(PLAN_MODE_GUIDANCE) > prompt.index(EDIT_GUIDANCE)


def test_plan_only_clears_actions_in_plan():
    """End-to-end via plan(): plan_only=True must result in empty
    actions / run_pipeline=False / proposed_writes=[] regardless of
    what the LLM emits. Uses a stub LLM that returns a build-shape
    plan; the runtime guard must scrub it."""
    from src.api.loki_planner import plan, LokiActionPlan

    class _Resp:
        def __init__(self, text): self.content = text
    class _StubLLM:
        def invoke(self, prompt):
            return _Resp(
                '{"reply":"Building it.",'
                '"actions":[{"agent":"researcher","task":"find OAuth docs"}],'
                '"run_pipeline":true,'
                '"todos":[{"content":"Step 1","active_form":"Stepping","status":"pending"}],'
                '"lookups":[]}'
            )

    result = plan(
        user_prompt="migrate auth to OAuth",
        conversation_history=[],
        notes=[], deferred=[],
        proactivity=1,
        llm=_StubLLM(),
        plan_only=True,
    )
    assert result.actions == [], (
        f"plan_only must scrub actions, got: {result.actions}")
    assert result.run_pipeline is False
    assert result.proposed_writes == []
    # Todos are PRESERVED — they're the plan output.
    assert len(result.todos) >= 1


def test_plan_only_false_preserves_actions():
    """Sanity counter-test: without plan_only, the same LLM output
    flows through unchanged so we know the scrub above is the cause."""
    from src.api.loki_planner import plan

    class _Resp:
        def __init__(self, text): self.content = text
    class _StubLLM:
        def invoke(self, prompt):
            return _Resp(
                '{"reply":"Building it.",'
                '"actions":[{"agent":"researcher","task":"find OAuth docs"}],'
                '"run_pipeline":true,'
                '"todos":[],"lookups":[]}'
            )

    result = plan(
        user_prompt="build something",
        conversation_history=[],
        notes=[], deferred=[],
        proactivity=1,
        llm=_StubLLM(),
        plan_only=False,
    )
    # Without plan_only, the LLM's actions survive (the runtime may
    # still scrub them later for other reasons, but the planner doesn't).
    assert len(result.actions) == 1
    assert result.run_pipeline is True


def test_plan_only_with_build_intent_still_blocks_dispatch():
    """Even when the prompt looks like a build request (which would
    normally inject BUILD_GUIDANCE), plan_only's guidance trails so
    the LLM ends with the no-dispatch instruction in working memory."""
    prompt = _compose_prompt(
        "build a hello world app", "ctx",
        proactivity=1, plan_only=True)
    assert BUILD_GUIDANCE in prompt
    assert PLAN_MODE_GUIDANCE in prompt
    assert prompt.index(PLAN_MODE_GUIDANCE) > prompt.index(BUILD_GUIDANCE)
