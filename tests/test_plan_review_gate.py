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


def test_compose_prompt_accepts_gate_firing_kwarg():
    """The pre-computed gate_firing kwarg overrides auto-detection.

    plan() detects the gate once at the top of the call and passes the
    boolean down so the detector doesn't re-run in _compose_prompt. This
    test pins the contract: when gate_firing=True is supplied, the
    PLAN_CONFIRMATION_GUIDANCE block is included even though the
    detector itself (with loki_todos=[]) would say False.
    """
    # Sanity: with these args, the detector returns False — so any
    # PLAN_CONFIRMATION_GUIDANCE in the result has to come from the
    # explicit kwarg, not auto-detection.
    assert not _wants_plan_confirmation(
        "build it", [], plan_review_active=False)

    prompt = _compose_prompt(
        "build it", "no prior context.",
        proactivity=1, loki_todos=[], plan_review_active=False,
        gate_firing=True,
    )
    assert "[PLAN-REVIEW GATE" in prompt
    assert BUILD_GUIDANCE not in prompt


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


def test_gate_short_circuits_before_llm_call(monkeypatch):
    """The gate is fully deterministic (numbered todos + canonical
    confirmation question), so plan() must NOT call the LLM on a
    gate-firing turn. The fluffy/rogue LLM responses below are never
    reached because the short-circuit returns first."""
    _no_reflections(monkeypatch)

    todos = [_todo("Tighten researcher temperature")]
    # LLM is scripted with a rogue response, but the short-circuit
    # should return before it's invoked. Empty list = AssertionError
    # raised inside _ScriptedLLM.invoke if it gets called.
    llm = _ScriptedLLM([])

    plan = loki_planner.plan(
        user_prompt="build from the plan",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=todos, plan_review_active=False,
    )
    # Plan shape is force-stamped by the short-circuit constructor.
    assert plan.plan_review_pending is True
    assert plan.run_pipeline is False
    assert plan.actions == []
    assert plan.todos == []
    assert plan.lookups == []
    # Deterministic reply: numbered todos + canonical question.
    assert "Tighten researcher temperature" in plan.reply
    assert "Run this plan as-is, amend it, or cancel?" in plan.reply
    # ZERO LLM calls — the short-circuit fires before the loop.
    assert len(llm.calls) == 0, (
        "gate-firing turn should skip the LLM entirely; the reply is "
        "deterministic and the LLM call would only produce text we "
        "discard"
    )


def test_gate_reply_always_deterministic(monkeypatch):
    """The gate reply is fully deterministic (numbered todos + canonical
    confirmation question). The LLM is never invoked on a gate-firing
    turn; the reply is constructed in-process from the persisted todos.

    Pre-fix this used to test 'LLM returns a substantive but non-canonical
    reply, plan() rewrites it' — that path still exists as a defense-in-
    depth force-stamp inside the loop, but in production we short-circuit
    before the LLM call. See test_gate_short_circuits_before_llm_call."""
    _no_reflections(monkeypatch)

    todos = [
        _todo("Tighten researcher temperature"),
        _todo("Add citation schema check"),
    ]
    # Empty LLM script — invoke would raise AssertionError if called.
    llm = _ScriptedLLM([])

    plan = loki_planner.plan(
        user_prompt="let's go",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        loki_todos=todos, plan_review_active=False,
    )
    assert plan.plan_review_pending is True
    # Canonical render: each todo by content + the confirmation question.
    assert "Tighten researcher temperature" in plan.reply
    assert "Add citation schema check" in plan.reply
    assert "Run this plan as-is, amend it, or cancel?" in plan.reply
    # Status indicators are visible.
    assert "[pending]" in plan.reply
    # No LLM was consulted.
    assert len(llm.calls) == 0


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


# ─── Runtime: brief augmentation ────────────────────────────────────────────
# Verifies the ``_augment_brief_with_todos`` helper that splices loki-owned
# todos into the pipeline_query when the user confirms a previously-emitted
# chat plan. The architect sees the actually-discussed remediations instead
# of just the bare confirmation phrase ("yes" / "let's go").


from src.api.runtime_wrapper import _augment_brief_with_todos


class TestBriefAugmentation:
    def test_plan_leads_brief(self):
        todos = [
            {"content": "Tighten researcher temperature from 0.7 to 0.3"},
            {"content": "Add citation schema check"},
        ]
        result = _augment_brief_with_todos("build from the plan", todos)
        # Plan is FIRST: the architect/coder shouldn't latch onto the
        # ambiguous lead phrase ("build from the plan") and miss the
        # actual todos. Regression test for the house-construction-plan
        # failure mode observed in the e2e smoke.
        first_line = result.split("\n")[0]
        assert "Execute the following plan" in first_line
        assert "approved by the user via the plan-review gate" in first_line
        assert "1. Tighten researcher temperature from 0.7 to 0.3" in result
        assert "2. Add citation schema check" in result
        # Original prompt is demoted to a trailing context note.
        assert "build from the plan" in result
        idx_plan = result.index("1. Tighten")
        idx_original = result.index("build from the plan")
        assert idx_plan < idx_original, (
            "plan must appear before the original prompt in the brief — "
            "leading with the original prompt loses the todos"
        )

    def test_bare_yes_dropped_from_trailing_context(self):
        # Bare affirmations are noise when echoed back as the original
        # prompt. Drop them from the trailing context entirely.
        todos = [{"content": "Tighten temperature"}]
        for prompt in ("yes", "go", "make it so", "let's go", " YES "):
            result = _augment_brief_with_todos(prompt, todos)
            assert "Original chat prompt" not in result, \
                f"trailing context should be suppressed for {prompt!r}"
            assert "1. Tighten temperature" in result

    def test_no_change_when_todos_empty(self):
        assert _augment_brief_with_todos("build it", []) == "build it"
        assert _augment_brief_with_todos("build it", None) == "build it"

    def test_no_change_when_all_todos_blank(self):
        # Entries without content (or only whitespace) yield no plan block.
        todos = [{"content": ""}, {"content": "   "}, {"text": ""}]
        assert _augment_brief_with_todos("build it", todos) == "build it"

    def test_skips_blank_and_uses_legacy_text_field(self):
        todos = [
            {"content": ""},  # skipped
            {"text": "Legacy text-only todo"},  # used via fallback
            {"content": "Modern content todo"},
        ]
        result = _augment_brief_with_todos("yes", todos)
        # Numbering renumbers after filtering — no gaps.
        assert "1. Legacy text-only todo" in result
        assert "2. Modern content todo" in result
        assert "3. " not in result

    def test_strips_status_metadata(self):
        todos = [
            {"content": "Do thing", "status": "pending", "owner": "loki"},
        ]
        result = _augment_brief_with_todos("build from the plan", todos)
        assert "1. Do thing" in result
        assert "pending" not in result
        assert "loki" not in result

    def test_handles_mixed_dict_and_garbage(self):
        todos = [
            "string-not-dict",
            {"content": "Real todo"},
            42,
        ]
        result = _augment_brief_with_todos("build from the plan", todos)
        assert "1. Real todo" in result


# ─── Runtime integration: post-gate dispatch ────────────────────────────────
# Verifies the runtime's post-gate confirmation path: when ``plan_review_active``
# was True coming in AND the user's prompt is a build-shape affirmation, the
# pipeline launches with the todos appended to the brief. Avoids spinning up
# the full runtime by patching ``_loki_think`` and ``_run_pipeline_background``.


import asyncio
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def runtime_with_session(tmp_path, monkeypatch):
    """A bare EventEmittingRuntime with isolated session-store state."""
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir",
                        lambda: tmp_path, raising=False)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    from src.api.runtime_wrapper import EventEmittingRuntime
    runtime = EventEmittingRuntime()
    sid = ss_mod.get_session_store().create(title="gate-e2e")["id"]
    return runtime, sid


def test_runtime_dispatches_with_todos_brief_after_confirmation(
        runtime_with_session, monkeypatch):
    """End-to-end runtime test: with loki-owned todos persisted and
    ``plan_review_active=True`` set, a "yes" prompt should dispatch the
    pipeline with the todos appended to ``pipeline_query``."""
    runtime, sid = runtime_with_session

    # Seed loki-owned todos as if turn 1 had emitted them.
    from src.api.todo_events import write_todos
    write_todos(sid, [
        {"content": "Tighten researcher temperature from 0.7 to 0.3",
         "status": "pending", "owner": "loki"},
        {"content": "Add citation schema check",
         "status": "pending", "owner": "loki"},
    ], owner="loki")

    # Set plan_review_active=True (would have been done by turn 2 firing
    # the gate). Using the runtime helper so we exercise the same code path.
    runtime._set_plan_review_active(sid, True)
    assert runtime._load_plan_review_active(sid) is True

    # Patch the planner to return a chat-shape plan WITHOUT plan_review_pending
    # — the gate's already been answered, so the planner shouldn't re-trigger.
    async def fake_loki_think(user_prompt, session_id=None, ctx=None,
                               loki_todos=None, plan_review_active=False):
        # Sanity: the runtime should pass these through.
        assert plan_review_active is True
        assert loki_todos and len(loki_todos) == 2
        return LokiActionPlan(
            reply="Engaging.", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    monkeypatch.setattr(runtime, "_loki_think", fake_loki_think)

    # Capture the pipeline_query passed to _run_pipeline_background.
    captured = {}

    async def fake_pipeline_background(pipeline_query, task_id, ctx, task_start,
                                        **kwargs):
        captured["pipeline_query"] = pipeline_query
        captured["task_id"] = task_id

    monkeypatch.setattr(runtime, "_run_pipeline_background",
                        fake_pipeline_background)

    # Drive turn 3.
    asyncio.run(runtime.run_task("yes", session_id=sid))

    # The runtime should have dispatched the pipeline.
    assert "pipeline_query" in captured, \
        "pipeline did not dispatch — runtime missed the post-gate confirm path"
    pq = captured["pipeline_query"]
    # The plan leads the brief — architect sees the todos as the primary
    # deliverable, not whatever lead phrase _resolve_pipeline_query
    # surfaced from history.
    assert pq.startswith("Execute the following plan")
    assert "Tighten researcher temperature from 0.7 to 0.3" in pq
    assert "Add citation schema check" in pq
    # Bare "yes" is not echoed back as trailing context (noise).
    assert "Original chat prompt" not in pq
    # Flag was cleared after the user answered the gate.
    assert runtime._load_plan_review_active(sid) is False


def test_runtime_does_not_dispatch_without_prior_gate(
        runtime_with_session, monkeypatch):
    """Sanity: a bare "yes" with NO prior gate (plan_review_active=False)
    must NOT auto-dispatch on the runtime side. At Gold mode (proactivity 1)
    the LLM has to set run_pipeline=true explicitly; the runtime's
    post-gate path is gated to ``plan_review_active=True``."""
    runtime, sid = runtime_with_session

    # No prior gate state; no todos either. Just a fresh "yes" turn.
    assert runtime._load_plan_review_active(sid) is False

    async def fake_loki_think(user_prompt, session_id=None, ctx=None,
                               loki_todos=None, plan_review_active=False):
        return LokiActionPlan(
            reply="What for?", actions=[], run_pipeline=False,
            plan_review_pending=False,
        )

    monkeypatch.setattr(runtime, "_loki_think", fake_loki_think)
    pipeline_called = {"count": 0}

    async def fake_pipeline(*a, **kw):
        pipeline_called["count"] += 1

    monkeypatch.setattr(runtime, "_run_pipeline_background", fake_pipeline)

    asyncio.run(runtime.run_task("yes", session_id=sid))

    assert pipeline_called["count"] == 0, \
        "pipeline dispatched on a bare 'yes' with no prior gate — runtime " \
        "is treating the affirmation as authoritative without consent"
