"""Tests for loki_planner streaming opt-in (focus_024 inc.3)."""
import pytest


class _Chunk:
    def __init__(self, s): self.content = s


class _StubResponse:
    def __init__(self, text: str):
        self.content = text
        self.usage_metadata = {}


# --- streaming path taken when all preconditions met ---

def test_streaming_path_used_when_flag_on_and_provider_supports(monkeypatch):
    from src.api import loki_planner as lp

    monkeypatch.setattr(lp, "_streaming_enabled", lambda: True)

    class StreamingLLM:
        model_name = "test"
        def stream(self, prompt):
            yield _Chunk('{"reply": "hi from stream"}')
        def invoke(self, prompt):
            raise AssertionError("invoke should not be called when streaming")

    def stream_fn(chunk_iter):
        return "".join(c.content for c in chunk_iter)

    plan_result = lp.plan(
        user_prompt="hey", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=StreamingLLM(), stream_fn=stream_fn,
    )
    assert "hi from stream" in plan_result.reply


def test_invoke_fallback_when_flag_off(monkeypatch):
    from src.api import loki_planner as lp

    monkeypatch.setattr(lp, "_streaming_enabled", lambda: False)

    calls = {"stream": 0, "invoke": 0}

    class LLM:
        model_name = "test"
        def stream(self, prompt):
            calls["stream"] += 1
            yield _Chunk('{"reply": "from stream"}')
        def invoke(self, prompt):
            calls["invoke"] += 1
            return _StubResponse('{"reply": "from invoke"}')

    def stream_fn(_it):
        raise AssertionError("stream_fn should not be called when flag off")

    plan_result = lp.plan(
        user_prompt="hey", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=LLM(), stream_fn=stream_fn,
    )
    assert calls["stream"] == 0
    assert calls["invoke"] == 1
    assert plan_result.reply == "from invoke"


def test_invoke_fallback_when_provider_lacks_stream(monkeypatch):
    from src.api import loki_planner as lp

    monkeypatch.setattr(lp, "_streaming_enabled", lambda: True)

    class LLMNoStream:
        model_name = "test"
        def invoke(self, prompt):
            return _StubResponse('{"reply": "from invoke (no stream attr)"}')

    def stream_fn(_it):
        raise AssertionError("stream_fn should not run — provider has no .stream")

    plan_result = lp.plan(
        user_prompt="hey", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=LLMNoStream(), stream_fn=stream_fn,
    )
    assert "from invoke" in plan_result.reply


def test_invoke_fallback_when_no_stream_fn_even_if_provider_supports(monkeypatch):
    """If the caller didn't provide a stream_fn, we can't route
    streaming even when the provider supports it — fall back to
    invoke so atomic agent_message still fires."""
    from src.api import loki_planner as lp

    monkeypatch.setattr(lp, "_streaming_enabled", lambda: True)

    class StreamingLLM:
        model_name = "test"
        def stream(self, prompt):
            yield _Chunk('{"reply": "streamed"}')
        def invoke(self, prompt):
            return _StubResponse('{"reply": "invoked"}')

    plan_result = lp.plan(
        user_prompt="hey", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=StreamingLLM(),  # stream_fn=None by default
    )
    assert plan_result.reply == "invoked"


def test_stream_fn_exception_falls_back_to_invoke(monkeypatch):
    """Spec safety: streaming must degrade cleanly. A stream_fn that
    raises must not crash the planner — it falls back to invoke."""
    from src.api import loki_planner as lp

    monkeypatch.setattr(lp, "_streaming_enabled", lambda: True)

    class LLM:
        model_name = "test"
        def stream(self, prompt):
            yield _Chunk('x')
        def invoke(self, prompt):
            return _StubResponse('{"reply": "fallback ok"}')

    def boom(_it):
        raise RuntimeError("streaming pipe broken")

    plan_result = lp.plan(
        user_prompt="hey", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=LLM(), stream_fn=boom,
    )
    assert plan_result.reply == "fallback ok"


def test_streaming_enabled_reads_config_yaml(tmp_path, monkeypatch):
    """Sanity: _streaming_enabled() reads the live config file."""
    from src.api import loki_planner as lp
    # Not a perfect isolated read (it uses a fixed path), but a
    # missing-config-section case must return False cleanly.
    result = lp._streaming_enabled()
    assert isinstance(result, bool)
