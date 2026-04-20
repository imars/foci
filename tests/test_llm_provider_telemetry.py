"""Tests for EventType.PROVIDER_CALL emission in LLMWrapper (schema v2).

Scope: unit-level. Verify that the extractor maps each SDK's usage
block into the canonical shape and that _emit_provider_call writes
one well-formed observation row with the caller context attached.

We do NOT exercise _generate's fallback/race paths here — those call
real ChatOpenAI/Anthropic/Ollama instances and are integration-shaped.
Unit coverage on _extract_usage + _emit_provider_call catches the
contract regressions (token shapes, payload keys) that a typed mock
can't.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.observation import (
    ObservationWriter,
    call_context,
    reset_default_writer,
    set_default_writer,
)
from src.runtime.llm_provider import (
    _emit_provider_call,
    _extract_usage,
    _model_id_of,
)


@pytest.fixture
def tmp_writer(tmp_path):
    w = ObservationWriter(root=tmp_path)
    set_default_writer(w)
    yield w
    reset_default_writer()


# ── _extract_usage ────────────────────────────────────────────────

def test_extract_usage_langchain_anthropic_shape():
    """langchain-anthropic exposes usage_metadata with input_token_details."""
    msg = SimpleNamespace(
        content="hello",
        usage_metadata={
            "input_tokens": 1500,
            "output_tokens": 400,
            "total_tokens": 1900,
            "input_token_details": {"cache_read": 500, "cache_creation": 0},
        },
    )
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])
    u = _extract_usage(result)
    assert u["input_tokens"] == 1500
    assert u["output_tokens"] == 400
    assert u["cache_read_tokens"] == 500
    assert u["cache_creation_tokens"] == 0


def test_extract_usage_openai_compat_via_response_metadata():
    """Most ChatOpenAI-wrapped providers expose token_usage in response_metadata."""
    msg = SimpleNamespace(
        content="hi",
        usage_metadata={},
        response_metadata={
            "token_usage": {"prompt_tokens": 200, "completion_tokens": 50},
        },
    )
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])
    u = _extract_usage(result)
    assert u["input_tokens"] == 200
    assert u["output_tokens"] == 50
    assert u["cache_read_tokens"] is None
    assert u["cache_creation_tokens"] is None


def test_extract_usage_missing_block_is_zero():
    """Cloudflare / HFEndpoint / some Ollama builds don't surface usage.
    Extractor must return zeros rather than raise — the PR #350 docstring
    flags this as a known limitation."""
    msg = SimpleNamespace(content="hello", usage_metadata=None, response_metadata=None)
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])
    u = _extract_usage(result)
    assert u == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": None,
        "cache_creation_tokens": None,
    }


def test_extract_usage_handles_bare_message_not_chatresult():
    """The invoke() path yields an AIMessage, not a ChatResult."""
    msg = SimpleNamespace(
        content="x",
        usage_metadata={"input_tokens": 10, "output_tokens": 5},
    )
    u = _extract_usage(msg)
    assert u["input_tokens"] == 10
    assert u["output_tokens"] == 5


# ── _model_id_of ──────────────────────────────────────────────────

def test_model_id_of_prefers_model_attr():
    assert _model_id_of(SimpleNamespace(model="llama-3.3-70b")) == "llama-3.3-70b"
    assert _model_id_of(SimpleNamespace(model_name="gpt-4o")) == "gpt-4o"
    assert _model_id_of(SimpleNamespace(repo_id="Qwen/Qwen2.5")) == "Qwen/Qwen2.5"
    assert _model_id_of(SimpleNamespace(other="nope")) is None


# ── _emit_provider_call ───────────────────────────────────────────

def test_emit_writes_provider_call_row(tmp_writer):
    msg = SimpleNamespace(
        content="ok",
        usage_metadata={"input_tokens": 100, "output_tokens": 25},
    )
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])

    with call_context(caller="coder", session_id="s-1", turn_id="t-1",
                      pipeline_task_id="pipe-1"):
        _emit_provider_call(
            provider="cerebras",
            model="llama-3.3-70b",
            result=result,
            latency_ms=812.4,
        )

    events = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    [e] = events
    assert e["event_type"] == "provider_call"
    assert e["layer"] == "L2"
    assert e["session_id"] == "s-1"
    assert e["turn_id"] == "t-1"
    p = e["payload"]
    assert p["provider"] == "cerebras"
    assert p["model"] == "llama-3.3-70b"
    assert p["input_tokens"] == 100
    assert p["output_tokens"] == 25
    assert p["latency_ms"] == 812
    assert p["status"] == "ok"
    assert p["error_type"] is None
    assert p["caller"] == "coder"
    assert p["pipeline_task_id"] == "pipe-1"


def test_emit_increments_usage_accumulator(tmp_writer):
    msg = SimpleNamespace(
        content="ok",
        usage_metadata={"input_tokens": 100, "output_tokens": 25},
    )
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])
    with call_context(caller="tester") as usage:
        _emit_provider_call(provider="groq", model="m", result=result, latency_ms=0)
        _emit_provider_call(provider="groq", model="m", result=result, latency_ms=0)
    assert usage["input_tokens"] == 200
    assert usage["output_tokens"] == 50
    assert usage["provider_calls"] == 2
    assert usage["provider"] == "groq"


def test_emit_without_context_leaves_caller_null(tmp_writer):
    """LLMWrapper may be invoked outside any call_context block —
    the event still records, just with caller/pipeline_task_id=null."""
    msg = SimpleNamespace(content="x", usage_metadata={"input_tokens": 1, "output_tokens": 1})
    result = SimpleNamespace(generations=[SimpleNamespace(message=msg)])
    _emit_provider_call(provider="anthropic", model="claude", result=result, latency_ms=10)
    [e] = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    assert e["payload"]["caller"] is None
    assert e["payload"]["pipeline_task_id"] is None


def test_emit_never_raises(tmp_writer, monkeypatch):
    """record() must never propagate — install a writer that blows up
    and prove _emit_provider_call swallows it."""
    class ExplodingWriter(ObservationWriter):
        def write(self, obs):                                       # noqa: ARG002
            raise RuntimeError("disk on fire")
    set_default_writer(ExplodingWriter(root=tmp_writer.path_for().parent))
    try:
        _emit_provider_call(provider="x", model=None, result=None, latency_ms=0)
    finally:
        reset_default_writer()


def test_race_propagates_call_context_to_worker_threads(tmp_writer):
    """Regression: ThreadPoolExecutor workers start with an empty
    contextvars frame, so call_context(caller=…) set before _race_providers
    used to be lost — every raced provider_call emitted caller=None.
    The race path now copies the parent context per-worker via
    contextvars.copy_context(), so the caller tag survives the thread
    hop."""
    from langchain_core.messages import AIMessage
    from src.runtime.llm_provider import _race_providers

    class FakeLLM:
        def __init__(self, name):
            self.model = f"fake-{name}"

        def invoke(self, messages, **kwargs):   # noqa: ARG002
            # Emit from inside the worker thread — exactly where the
            # real wrapper would. Without context propagation, the
            # context would be empty here and caller would be None.
            from src.runtime.llm_provider import _emit_provider_call
            msg = AIMessage(
                content="ok",
                usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            )
            _emit_provider_call(provider="fake", model=self.model,
                                result=msg, latency_ms=1.0)
            return msg

    with call_context(caller="coder", session_id="s", turn_id="t",
                      pipeline_task_id="pipe"):
        race_result = _race_providers(
            [("fake1", FakeLLM("1"))], [], {}, timeout=5,
        )
    assert race_result is not None

    events = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    # Worker thread emitted at least one provider_call event; all such
    # events must carry the caller tag set on the submitting thread.
    pc_events = [e for e in events if e["event_type"] == "provider_call"]
    assert pc_events, "expected at least one provider_call event"
    for e in pc_events:
        assert e["payload"]["caller"] == "coder"
        assert e["payload"]["pipeline_task_id"] == "pipe"


def test_emit_failure_event_carries_error_type(tmp_writer):
    """Primary-provider failures in _generate emit a row with status and
    error_type set so the miner can see rate-limit incidence before
    fallback recovery masks it."""
    _emit_provider_call(
        provider="cerebras",
        model="llama-3.3-70b",
        result=None,
        latency_ms=120.0,
        status="rate_limit",
        error_type="rate_limit",
    )
    [e] = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    p = e["payload"]
    assert p["status"] == "rate_limit"
    assert p["error_type"] == "rate_limit"
    assert p["input_tokens"] == 0
    assert p["output_tokens"] == 0
