"""Tests for Loki consuming structured AgentError context (focus_020 inc.4)."""
import pytest


# Light stub LLM so we don't need provider bootstrap.
class _StubLLM:
    def __init__(self, reply_text: str):
        self._reply = reply_text
    def invoke(self, prompt, **kw):
        # Capture the full prompt for assertions.
        self._last_prompt = prompt
        class R:
            content = ""
            usage_metadata = {}
        R.content = self._reply
        return R()
    def bind_tools(self, _tools):
        return self


def test_context_includes_structured_error_when_provided():
    """The focus_020 headline: Loki's context carries the typed error
    without grepping content."""
    from src.api.loki_planner import _build_context

    last_error = {
        "kind": "permission_denied",
        "agent": "coder",
        "message": "git_skill.commit_and_push denied at proactivity 0",
        "retriable": False,
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        last_result=None, reflections_text="", scheduled_jobs=None,
        last_error=last_error,
    )
    assert "Last failure (structured)" in ctx
    assert "kind=permission_denied" in ctx
    assert "agent=coder" in ctx
    assert "retriable=False" in ctx


def test_context_omits_error_block_when_absent():
    from src.api.loki_planner import _build_context

    ctx = _build_context(conversation_history=[], notes=[], deferred=[])
    assert "Last failure" not in ctx


def test_plan_threads_last_error_through_to_llm_prompt():
    """End-to-end: plan() with last_error set invokes the LLM with
    the structured-error block visible in the prompt."""
    from src.api.loki_planner import plan

    llm = _StubLLM("REPLY: understood, I'll retry with a different model.")
    last_error = {
        "kind": "llm_timeout", "agent": "coder",
        "message": "call exceeded 60s", "retriable": True,
    }
    plan(
        user_prompt="continue",
        conversation_history=[],
        notes=[], deferred=[],
        proactivity=1, llm=llm,
        last_result=None,
        scheduled_jobs=None,
        last_error=last_error,
    )
    assert "kind=llm_timeout" in llm._last_prompt
    assert "retriable=True" in llm._last_prompt


def test_plan_without_last_error_omits_block():
    from src.api.loki_planner import plan
    llm = _StubLLM("REPLY: ok")
    plan(
        user_prompt="hi",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
    )
    assert "Last failure" not in llm._last_prompt


def test_plan_error_context_tolerates_missing_fields():
    """A malformed last_error dict should not crash the planner."""
    from src.api.loki_planner import plan
    llm = _StubLLM("REPLY: ok")
    plan(
        user_prompt="hi",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        last_error={},  # empty dict — no kind/agent/message
    )
    # Shouldn't raise; prompt still contains some "Last failure" block
    # but with 'unknown' fields. Assert the call completed.
    assert hasattr(llm, "_last_prompt")
