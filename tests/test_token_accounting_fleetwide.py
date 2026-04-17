"""Tests for fleet-wide token accounting via safe_invoke (focus_024 inc.1)."""
import pytest


@pytest.fixture
def fresh_memory(tmp_path, monkeypatch):
    from src.memory import simple_memory as sm_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None
    yield sm_mod.SimpleMemory()
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None


class _UsageResponse:
    def __init__(self, prompt: int, completion: int, content: str = "ok"):
        self.content = content
        self.usage_metadata = {
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
        }


# --- safe_invoke wires accumulation ---

def test_safe_invoke_accumulates_on_success(fresh_memory):
    from src.utils.llm_utils import safe_invoke

    class FakeLLM:
        model_name = "claude-sonnet-4-test"
        def invoke(self, x):
            return _UsageResponse(100, 50)

    resp = safe_invoke(FakeLLM(), "hi")
    assert resp.content == "ok"
    stats = fresh_memory.get("llm_stats", {})
    assert stats.get("total_tokens") == 150
    assert stats.get("calls") == 1
    assert stats.get("model") == "claude-sonnet-4-test"


def test_safe_invoke_compounds_across_calls(fresh_memory):
    from src.utils.llm_utils import safe_invoke

    class FakeLLM:
        model_name = "test"
        def invoke(self, x):
            return _UsageResponse(10, 5)

    llm = FakeLLM()
    safe_invoke(llm, "a")
    safe_invoke(llm, "b")
    safe_invoke(llm, "c")
    stats = fresh_memory.get("llm_stats", {})
    assert stats.get("total_tokens") == 45
    assert stats.get("calls") == 3


def test_safe_invoke_unknown_response_is_noop(fresh_memory):
    from src.utils.llm_utils import safe_invoke

    class FakeLLM:
        def invoke(self, x):
            class R:
                content = "no usage metadata"
            return R()

    safe_invoke(FakeLLM(), "hi")
    stats = fresh_memory.get("llm_stats", {})
    assert stats.get("total_tokens", 0) == 0
    # calls also stays at 0 because accumulate_token_usage early-exits
    # on empty usage
    assert stats.get("calls", 0) == 0


def test_safe_invoke_chain_dict_response_scans_for_candidate(fresh_memory):
    """LangChain chains often return dict payloads; the wrapper should
    scan dict values for a plausible usage-bearing object."""
    from src.utils.llm_utils import safe_invoke

    class FakeChain:
        def invoke(self, inp):
            return {"output": _UsageResponse(80, 20), "other": "ignored"}

    safe_invoke(FakeChain(), {"q": "hi"})
    stats = fresh_memory.get("llm_stats", {})
    assert stats.get("total_tokens") == 100


def test_safe_invoke_raises_timeout_does_not_double_count(fresh_memory, monkeypatch):
    """A timeout must not leave stale token state."""
    import concurrent.futures as cf
    from src.utils.llm_utils import safe_invoke

    class HangLLM:
        def invoke(self, x):
            import time
            time.sleep(5)
            return _UsageResponse(999, 999)

    with pytest.raises(TimeoutError):
        safe_invoke(HangLLM(), "hi", timeout_seconds=1)
    stats = fresh_memory.get("llm_stats", {})
    # Timeout → no accumulation (we never reached the wrap)
    assert stats.get("total_tokens", 0) == 0


def test_safe_invoke_accumulation_failure_does_not_break_path(fresh_memory, monkeypatch):
    """Even if accumulate_token_usage misbehaves, safe_invoke must
    return the original response."""
    from src.utils import llm_utils

    def broken(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(llm_utils, "accumulate_token_usage", broken)

    class FakeLLM:
        def invoke(self, x):
            return _UsageResponse(1, 1)

    resp = llm_utils.safe_invoke(FakeLLM(), "hi")
    # Response still returned; caller's path unbroken.
    assert hasattr(resp, "content")


# --- planner path still OK (behavioural regression check) ---

def test_planner_invoke_does_not_crash_on_string_chain_output(fresh_memory):
    """Planner's chain.invoke returns a string for most configs.
    accumulate_token_usage must tolerate that without raising."""
    from src.utils.llm_utils import accumulate_token_usage

    accumulate_token_usage("a plain string response")  # must not raise
    stats = fresh_memory.get("llm_stats", {})
    # No usage found → no accumulation.
    assert stats.get("total_tokens", 0) == 0
