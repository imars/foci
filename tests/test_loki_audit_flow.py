"""Tests for the audit flow added in PR #442.

The audit flow lets Loki inspect on-disk artefacts (research reports,
prior agent output) via lookups, then propose remediations as in-
conversation todos — lighter than a Focus, persisted to the session
TodoPanel. These tests cover:

  * `_wants_audit` regex — hits + misses
  * `_compose_prompt` includes AUDIT_GUIDANCE only on audit prompts
  * `_parse_plan` todo normalisation (status validation, defaults,
    action→lookup promotion of misplaced LLM output)
  * The early-exit-on-todos branch in plan() — fires AFTER lookups
    have run, NOT in round 0 with empty tool_results
  * The audit-aware tool-results cap (4k → 12k)
"""
from typing import List
from unittest.mock import patch

import pytest

from src.api import loki_planner
from src.api.intent import classify as classify_intent
from src.api.loki_planner import (
    AUDIT_GUIDANCE,
    BUILD_GUIDANCE,
    SCHEDULE_GUIDANCE,
    WRITER_GUIDANCE,
    LokiActionPlan,
    _MAX_TOOL_RESULTS_CHARS,
    _MAX_TOOL_RESULTS_CHARS_AUDIT,
    _build_context,
    _compose_prompt,
    _parse_plan,
)


def _wants_audit(prompt: str) -> bool:
    """Local shim for the legacy detector — delegates to intent.classify.
    Kept so the audit-detector tests below stay readable; intent.py is
    the source of truth for the regex itself."""
    return classify_intent(prompt).has_audit_phrase


# ─── Detector ───────────────────────────────────────────────────────────────


class TestAuditDetection:
    @pytest.mark.parametrize("msg", [
        # Audit verbs (explicit)
        "audit the writer drafts",
        "scan recent reports for drift",
        # Hallucination/drift/stale keywords
        "are these reports hallucinated",
        "is this report stale",
        # Phrase patterns — these trigger even though the verb alone
        # ("look at", "review", "inspect") was dropped from the regex
        "Can you look at recent research reports and see if anything looks hallucinated?",
        "We need to look at our researcher's reports, in recent sessions.",
        "review the past research",
        "inspect prior reports",
        "what did the researcher produce last time",
    ])
    def test_audit_intent_detected(self, msg):
        assert _wants_audit(msg), f"should detect audit intent in: {msg!r}"

    @pytest.mark.parametrize("msg", [
        # Bare-verb prompts that used to over-fire — these are
        # file-read or generic chat, NOT audits.
        "Please take a look at docs/design/valhalla.md and form a plan to complete it.",
        "please review this PR",
        "check the README",
        "examine src/api/loki_planner.py",
        "inspect the bug",
        "look at the diff",
        # Standard chat / build / prose
        "Hello, Loki.",
        "Build a hello world app",
        "draft an op-ed about Loki",
        "what's the weather",
        "yes",
    ])
    def test_no_false_positive_for_non_audit(self, msg):
        assert not _wants_audit(msg), f"unexpectedly flagged as audit: {msg!r}"


# ─── Compose prompt ─────────────────────────────────────────────────────────


def test_audit_prompt_includes_audit_guidance():
    prompt = _compose_prompt(
        "audit recent research reports for hallucinations",
        "no prior context.",
        proactivity=1,
    )
    assert AUDIT_GUIDANCE in prompt


def test_chat_prompt_omits_audit_guidance():
    prompt = _compose_prompt("hi how are you", "no prior context.", proactivity=1)
    assert AUDIT_GUIDANCE not in prompt
    # And no other optional sections either — sanity check.
    assert WRITER_GUIDANCE not in prompt
    assert BUILD_GUIDANCE not in prompt
    assert SCHEDULE_GUIDANCE not in prompt


def test_build_prompt_omits_audit_guidance():
    prompt = _compose_prompt("build a hello world app", "ctx", proactivity=1)
    assert AUDIT_GUIDANCE not in prompt
    assert BUILD_GUIDANCE in prompt


# ─── Parse: todos ───────────────────────────────────────────────────────────


def test_parse_plan_normalises_todos():
    text = """
    {
      "reply": "Findings...",
      "actions": [], "lookups": [], "notes": [], "defer": [],
      "run_pipeline": false,
      "todos": [
        {"content": "Tighten researcher temperature",
         "active_form": "Tightening researcher temperature",
         "status": "pending"},
        {"content": "Add citation schema check"}
      ]
    }
    """
    plan = _parse_plan(text)
    assert len(plan.todos) == 2
    # Full shape preserved
    assert plan.todos[0]["content"] == "Tighten researcher temperature"
    assert plan.todos[0]["active_form"] == "Tightening researcher temperature"
    assert plan.todos[0]["status"] == "pending"
    # Defaults applied: active_form falls back to content, status defaults to pending
    assert plan.todos[1]["content"] == "Add citation schema check"
    assert plan.todos[1]["active_form"] == "Add citation schema check"
    assert plan.todos[1]["status"] == "pending"


def test_parse_plan_drops_malformed_todos():
    text = """
    {
      "reply": "ok", "actions": [], "lookups": [], "notes": [], "defer": [],
      "run_pipeline": false,
      "todos": [
        "string-not-dict",
        {"content": ""},
        {"active_form": "no-content"},
        {"content": "  whitespace stripped  ", "status": "completed"}
      ]
    }
    """
    plan = _parse_plan(text)
    # Only the last entry is well-formed (has non-empty content).
    assert len(plan.todos) == 1
    assert plan.todos[0]["content"] == "whitespace stripped"
    # `completed` is accepted by the parser; the session_store later
    # canonicalises to `done`.
    assert plan.todos[0]["status"] == "completed"


def test_parse_plan_invalid_status_falls_back_to_pending():
    text = """
    {
      "reply": "", "actions": [], "lookups": [], "notes": [], "defer": [],
      "run_pipeline": false,
      "todos": [
        {"content": "do thing", "status": "garbage"}
      ]
    }
    """
    plan = _parse_plan(text)
    assert plan.todos[0]["status"] == "pending"


def test_parse_plan_promotes_misplaced_actions_to_lookups():
    """Small L1 LLMs sometimes serialise lookup-shaped entries into the
    actions array. The parser promotes them so the loop keeps progressing
    instead of getting stuck."""
    text = """
    {
      "reply": "",
      "actions": [
        {"tool": "glob", "args": {"pattern": "out/*.yaml"}},
        {"agent": "analyst", "task": "real action"}
      ],
      "lookups": [],
      "notes": [], "defer": [],
      "run_pipeline": false
    }
    """
    plan = _parse_plan(text)
    # Lookup-shaped action promoted
    assert plan.lookups == [{"tool": "glob", "args": {"pattern": "out/*.yaml"}}]
    # Real action retained
    assert plan.actions == [{"agent": "analyst", "task": "real action"}]


# ─── Tool-results cap ───────────────────────────────────────────────────────


def test_audit_cap_is_larger_than_default():
    assert _MAX_TOOL_RESULTS_CHARS_AUDIT > _MAX_TOOL_RESULTS_CHARS


def test_build_context_respects_audit_cap(monkeypatch):
    """A large tool-results payload should be allowed to exceed the
    default cap when the audit cap is passed in, but still get truncated
    at the audit cap."""
    huge_lines = ["x" * 100] * 200  # ~20 KB
    fake_results = [{
        "call": {"tool": "read_file", "args": {"path": "a.yaml"}},
        "result": {"total_lines": 200, "lines": huge_lines},
    }]
    default_ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        tool_results=fake_results,
    )
    audit_ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        tool_results=fake_results,
        tool_results_cap=_MAX_TOOL_RESULTS_CHARS_AUDIT,
    )
    # Audit cap fits more bytes than the default cap.
    assert len(audit_ctx) > len(default_ctx)
    # Both still get truncated below the size of the raw input.
    raw_size = sum(len(line) for line in huge_lines)
    assert len(default_ctx) < raw_size
    assert len(audit_ctx) < raw_size


# ─── Early-exit-on-todos in plan() ──────────────────────────────────────────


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


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "out" / "research_reports").mkdir(parents=True)
    (tmp_path / "out" / "research_reports" / "r1.yaml").write_text("summary: a\n")
    (tmp_path / "out" / "research_reports" / "r2.yaml").write_text("summary: b\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _no_reflections(monkeypatch):
    monkeypatch.setattr(
        "src.reflection.engine.analyze", lambda: [], raising=False)
    monkeypatch.setattr(
        "src.reflection.engine.format_reflections", lambda _r: "", raising=False)


def test_todos_alone_does_not_short_circuit_round_0(project, monkeypatch):
    """If the LLM emits todos alongside its FIRST glob in round 0 (no
    tool_results yet), the planner must still execute the glob — todos
    without file evidence are hallucinated remediations.

    Regression guard for INF-1 / PR #442 fix-up commit."""
    _no_reflections(monkeypatch)

    # Round 0: emit BOTH todos AND a glob lookup.
    # Round 1: forced final, emits the real plan.
    round_0 = (
        '{"reply": "premature plan",'
        ' "actions": [], "notes": [], "defer": [], "run_pipeline": false,'
        ' "lookups": [{"tool": "glob", "args": '
        '{"pattern": "out/research_reports/*.yaml"}}],'
        ' "todos": [{"content": "Hallucinated todo",'
        ' "status": "pending"}]}'
    )
    round_1 = (
        '{"reply": "Real findings after reading",'
        ' "actions": [], "notes": [], "defer": [], "run_pipeline": false,'
        ' "lookups": [],'
        ' "todos": [{"content": "Grounded todo", "status": "pending"}]}'
    )
    llm = _ScriptedLLM([round_0, round_1])

    plan = loki_planner.plan(
        user_prompt="audit recent research reports for hallucinations",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
    )
    # Two LLM calls: round 0 produced lookups+todos but tool_results was
    # empty → loop continued. Round 1 produced the real plan.
    assert len(llm.calls) == 2, (
        "early-exit fired in round 0 — todos persisted without "
        "any lookup having executed (INF-1 regression)"
    )
    assert plan.todos[0]["content"] == "Grounded todo"


def test_todos_after_lookups_short_circuit(project, monkeypatch):
    """If the LLM emits todos AFTER ≥1 lookup round, the early-exit
    fires — preventing a worse forced-final round from overwriting
    a good plan."""
    _no_reflections(monkeypatch)

    # Round 0: glob.
    # Round 1: emits todos + reply + ALSO one straggler lookup.
    #          Early-exit should fire because tool_results is non-empty.
    round_0 = (
        '{"reply": "",'
        ' "actions": [], "notes": [], "defer": [], "run_pipeline": false,'
        ' "lookups": [{"tool": "glob", "args": '
        '{"pattern": "out/research_reports/*.yaml"}}], "todos": []}'
    )
    round_1 = (
        '{"reply": "Three reports look fine",'
        ' "actions": [], "notes": [], "defer": [], "run_pipeline": false,'
        ' "lookups": [{"tool": "glob", "args": {"pattern": "extra"}}],'
        ' "todos": [{"content": "First action", "status": "pending"},'
        '          {"content": "Second action", "status": "pending"}]}'
    )
    # If the early-exit fails, the loop would call round 2 (forced final).
    forced_final = (
        '{"reply": "Worse summary", "actions": [], "notes": [],'
        ' "defer": [], "run_pipeline": false, "lookups": [], "todos": []}'
    )
    llm = _ScriptedLLM([round_0, round_1, forced_final])

    plan = loki_planner.plan(
        user_prompt="audit recent research reports for hallucinations",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
    )
    # Only 2 LLM calls — early-exit fired, forced_final never ran.
    assert len(llm.calls) == 2
    # Round 1's plan was preserved.
    assert plan.reply == "Three reports look fine"
    assert len(plan.todos) == 2
    # Straggler lookup dropped.
    assert plan.lookups == []
