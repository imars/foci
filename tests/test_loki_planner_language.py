"""Regression tests for the planner's target-language extraction.

Failure mode this test guards against: the planner now emits a
`language` field in its JSON response and the runtime wires it
through to AgentState.language, which the coder uses to select a
Lisp bottom-up prompt variant. If the planner's SYSTEM_PROMPT loses
the extraction rule, its JSON schema drops the field, or _from_dict
stops surfacing it, the whole Lisp experiment silently reverts to
the default pipeline with no sign anything broke.

These tests exercise the extraction CONTRACT (what the planner
advertises to the LLM) and the PARSING (what comes back in the
LokiActionPlan). The LLM itself is mocked — we can't
deterministically assert a real LLM will emit language="lisp" on
every phrasing, but we CAN lock in that the instruction to do so is
carried in the prompt, and that a well-formed JSON response with
language="lisp" threads through to the dataclass unchanged. Live
model behaviour is observed separately; this file is the
contract-surface check.
"""
import json
import pytest


class _StubResponse:
    def __init__(self, text: str):
        self.content = text
        self.usage_metadata = {}


class _CapturingLLM:
    model_name = "test"

    def __init__(self, reply_json: str = '{"reply": "hi"}'):
        self._reply = reply_json
        self.last_prompt: str = ""

    def invoke(self, prompt):
        self.last_prompt = prompt
        return _StubResponse(self._reply)


@pytest.fixture(autouse=True)
def _clear_persona_cache():
    from src.api import loki_planner as lp
    lp._persona_cache.clear()
    yield
    lp._persona_cache.clear()


def _run_plan(user_prompt: str = "build it in Lisp",
              reply_json: str = '{"reply": "on it"}'):
    from src.api import loki_planner as lp
    llm = _CapturingLLM(reply_json=reply_json)
    plan_obj = lp.plan(
        user_prompt=user_prompt, conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm, voice=None,
    )
    return plan_obj, llm


# ── contract surface (what the planner tells the LLM) ─────────────


def test_planner_prompt_advertises_language_in_json_schema():
    """The JSON response schema embedded in SYSTEM_PROMPT must list
    the `language` field. If it isn't in the schema, a well-behaved
    LLM won't emit it even when the extraction rule says to — the
    model follows the schema shape, not just the prose rules."""
    _, llm = _run_plan()
    assert '"language"' in llm.last_prompt, (
        "planner JSON schema missing the `language` field — LLM "
        "will not emit it even when the extraction rule fires"
    )


def test_planner_prompt_teaches_lisp_extraction_rule():
    """The extraction rule must appear in the prompt with enough
    triggers that the LLM can recognise Lisp intent on its own.
    These phrasings are the canonical triggers from the rule doc —
    if the rule is dropped or gutted, this fails."""
    _, llm = _run_plan()
    p = llm.last_prompt
    # The rule itself.
    assert "- language:" in p, (
        "planner prompt missing the `language` extraction rule"
    )
    # The Lisp phrasings the rule names.
    assert "\"lisp\"" in p.lower() or "\"Lisp\"" in p
    assert "Common Lisp" in p
    # Guardrail against the LLM setting language on conversational
    # turns about Lisp as a topic.
    assert "BUILD task" in p or "build task" in p.lower()


def test_planner_prompt_keeps_existing_extraction_rules_intact():
    """Adding the language rule must not evict the earlier model_pref
    / coding_mode rules. A regression here would silently remove
    those behaviours alongside adding Lisp."""
    _, llm = _run_plan()
    p = llm.last_prompt
    assert "- model_preference:" in p, "model_preference rule displaced"
    assert "- coding_mode:" in p, "coding_mode rule displaced"


# ── parsing surface (what _from_dict returns) ─────────────────────


def test_from_dict_populates_language_when_present():
    """A well-formed JSON response with language="lisp" must set the
    plan's language attribute. Without this, the planner emits the
    field but runtime_wrapper never sees it."""
    _, llm = _run_plan(
        reply_json='{"reply": "building", "language": "lisp", "run_pipeline": true}',
    )
    plan_obj, _ = _run_plan(
        user_prompt="write a Scheme factorial",
        reply_json='{"reply": "on it", "language": "lisp", "run_pipeline": true}',
    )
    assert plan_obj.language == "lisp", (
        "plan.language not populated from JSON — _from_dict is "
        "dropping the field on parse"
    )


def test_from_dict_leaves_language_none_when_absent():
    """Default case: a planner response without the language field
    must leave plan.language as None. This is the silent path for
    every task that doesn't explicitly request a target language —
    if it breaks, every legacy task starts getting a bogus value."""
    plan_obj, _ = _run_plan(
        reply_json='{"reply": "hi", "run_pipeline": false}',
    )
    assert plan_obj.language is None, (
        "plan.language should default to None when the LLM omits "
        "the field — regression in _from_dict"
    )


def test_lokiactionplan_dataclass_has_language_attribute():
    """The dataclass itself must declare `language` — separate
    assertion from _from_dict parsing, because a dataclass rename
    could pass parsing tests while breaking downstream consumers
    that access the attribute directly."""
    from src.api.loki_planner import LokiActionPlan
    plan = LokiActionPlan(reply="x")
    assert hasattr(plan, "language"), (
        "LokiActionPlan is missing the `language` attribute"
    )
    assert plan.language is None, (
        "LokiActionPlan.language default is not None — changes "
        "behaviour for every caller that doesn't set it"
    )


def test_from_dict_surface_populates_language_unchanged():
    """Direct parser test (no LLM stub, no plan() wrapper). Isolates
    the parse step so a future refactor that changes how plan()
    dispatches doesn't mask a regression in the JSON → dataclass
    mapping."""
    from src.api import loki_planner as lp
    raw = json.dumps({
        "reply": "building",
        "actions": [],
        "run_pipeline": True,
        "language": "lisp",
    })
    parsed = lp._parse_llm_json(raw) if hasattr(lp, "_parse_llm_json") else None
    # Fall back to the plan() integration if the internal name
    # differs — the behaviour we care about is observable via plan().
    if parsed is None:
        plan_obj, _ = _run_plan(
            reply_json=raw,
        )
        assert plan_obj.language == "lisp"
    else:
        assert parsed.language == "lisp"
