#!/usr/bin/env python3
"""Regression tests for Loki planner LLM-failure fallback (issue #517).

Pre-fix behaviour: any exception from `llm.invoke()` was swallowed by the
broad `except Exception` in `plan()` and surfaced as the canned
``"I'm here — what can I help you with?"`` reply, which read to users as
"Loki ignored my prompt." Identical prompts therefore appeared
non-deterministic at the chat layer — same prompt, different result —
because their success depended on transient provider state at the moment
of the call rather than on prompt content.

Post-fix behaviour:
- `_invoke_planner_llm` retries once on retriable errors (timeout, 429,
  connection reset). The dominant cause of the observed flakiness.
- `plan()`'s exception handler differentiates retriable vs fatal
  failures and surfaces a "had trouble reaching the model" reply for
  the retriable case. The conversational fallback is reserved for
  genuinely ambiguous internal errors.

These tests use a MagicMock LLM so they're deterministic and don't hit
any provider.
"""
import sys
from unittest.mock import MagicMock

sys.path.insert(0, '.')


def _bare_mock_llm():
    """LLM mock with the surface area `_invoke_planner_llm` reads."""
    llm = MagicMock()
    # Hide `.stream` so the streaming branch doesn't run — keeps the
    # test focused on `.invoke()` semantics.
    del llm.stream
    llm.model = "test-model"
    llm.model_name = "test-model"
    return llm


def test_retriable_failure_surfaces_explicit_reply():
    """Timeout from the LLM → user sees an explicit "try again" reply,
    not the generic conversational fallback."""
    from src.api.loki_planner import plan, LokiActionPlan

    llm = _bare_mock_llm()
    # Both attempts fail (retry exhausted) → exception bubbles to plan().
    llm.invoke.side_effect = TimeoutError("upstream stalled")

    result = plan(
        user_prompt="Show me your most recent article.",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
    )

    assert isinstance(result, LokiActionPlan)
    reply = result.reply.lower()
    assert "trouble" in reply or "try" in reply, (
        f"Expected explicit retry-suggestion reply, got: {result.reply!r}"
    )
    assert "i'm here — what can i help you with" not in reply, (
        "Should not surface the generic conversational fallback for a "
        "retriable LLM failure"
    )
    # Sanity: invoked twice — original + the one retry.
    assert llm.invoke.call_count == 2, (
        f"Expected 1 retry on retriable error, got "
        f"{llm.invoke.call_count} total invocations"
    )


def test_retriable_failure_retry_succeeds():
    """First call times out, retry succeeds → user sees the real reply."""
    from src.api.loki_planner import plan, LokiActionPlan

    llm = _bare_mock_llm()
    good_response = MagicMock()
    good_response.content = (
        '{"reply":"The most recent article is X.","actions":[],'
        '"run_pipeline":false,"lookups":[],"todos":[]}'
    )
    llm.invoke.side_effect = [TimeoutError("transient"), good_response]

    result = plan(
        user_prompt="Show me your most recent article.",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
    )

    assert isinstance(result, LokiActionPlan)
    assert "most recent article is X" in result.reply, (
        f"Retry should have produced the real reply, got: {result.reply!r}"
    )
    assert llm.invoke.call_count == 2


def test_non_retriable_failure_keeps_conversational_fallback():
    """Permission/validation/internal failures aren't retried, and the
    user-facing reply stays in the conversational register (the user
    can't act on a config-side fault by retrying)."""
    from src.api.loki_planner import plan, LokiActionPlan

    llm = _bare_mock_llm()

    class PermissionDenied(Exception):
        pass

    llm.invoke.side_effect = PermissionDenied("no access")

    result = plan(
        user_prompt="Show me your most recent article.",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
    )

    assert isinstance(result, LokiActionPlan)
    # Conversational fallback for non-retriable.
    assert result.reply == "I'm here — what can I help you with?"
    # Not retried.
    assert llm.invoke.call_count == 1


if __name__ == "__main__":
    test_retriable_failure_surfaces_explicit_reply()
    print("✅ retriable failure surfaces explicit reply")
    test_retriable_failure_retry_succeeds()
    print("✅ retriable failure retry path succeeds")
    test_non_retriable_failure_keeps_conversational_fallback()
    print("✅ non-retriable failure keeps conversational fallback")
    print("\nAll fallback tests passed.")
