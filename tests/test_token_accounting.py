"""Tests for token-accounting helpers (focus_019 inc.1)."""
import pytest


# ---- extract_token_usage shape coverage ----

def test_extractor_handles_anthropic_usage_metadata():
    from src.utils.llm_utils import extract_token_usage
    class R:
        usage_metadata = {"input_tokens": 120, "output_tokens": 80,
                           "total_tokens": 200}
    assert extract_token_usage(R()) == {"prompt": 120, "completion": 80,
                                          "total": 200}


def test_extractor_handles_openai_response_metadata():
    from src.utils.llm_utils import extract_token_usage
    class R:
        response_metadata = {"token_usage": {
            "prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90,
        }}
    assert extract_token_usage(R()) == {"prompt": 50, "completion": 40,
                                          "total": 90}


def test_extractor_handles_dict_response():
    from src.utils.llm_utils import extract_token_usage
    r = {"usage": {"prompt_tokens": 10, "completion_tokens": 5,
                    "total_tokens": 15}}
    assert extract_token_usage(r) == {"prompt": 10, "completion": 5,
                                        "total": 15}


def test_extractor_unknown_shape_returns_zeros():
    from src.utils.llm_utils import extract_token_usage
    class R:
        content = "text only, no usage metadata"
    assert extract_token_usage(R()) == {"prompt": 0, "completion": 0,
                                          "total": 0}


def test_extractor_none_input_returns_zeros():
    from src.utils.llm_utils import extract_token_usage
    assert extract_token_usage(None) == {"prompt": 0, "completion": 0,
                                           "total": 0}


def test_extractor_computes_total_when_missing():
    """Some providers omit total_tokens; derive from prompt+completion."""
    from src.utils.llm_utils import extract_token_usage
    class R:
        response_metadata = {"token_usage": {
            "prompt_tokens": 100, "completion_tokens": 25,
        }}
    assert extract_token_usage(R())["total"] == 125


# ---- accumulate_token_usage round-trip ----

@pytest.fixture
def fresh_memory(tmp_path, monkeypatch):
    from src.memory import simple_memory as sm_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None
    yield sm_mod.SimpleMemory()
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None


def test_accumulate_adds_to_total(fresh_memory):
    from src.utils.llm_utils import accumulate_token_usage
    class R:
        usage_metadata = {"input_tokens": 100, "output_tokens": 50,
                           "total_tokens": 150}
    accumulate_token_usage(R(), model_name="claude-sonnet-4-test")
    stats = fresh_memory.get("llm_stats", {})
    assert stats["total_tokens"] == 150
    assert stats["calls"] == 1
    assert stats["model"] == "claude-sonnet-4-test"
    assert stats["last_prompt_tokens"] == 100
    assert stats["last_completion_tokens"] == 50


def test_accumulate_compounds_across_calls(fresh_memory):
    from src.utils.llm_utils import accumulate_token_usage
    class R:
        usage_metadata = {"input_tokens": 10, "output_tokens": 5,
                           "total_tokens": 15}
    accumulate_token_usage(R())
    accumulate_token_usage(R())
    accumulate_token_usage(R())
    stats = fresh_memory.get("llm_stats", {})
    assert stats["total_tokens"] == 45
    assert stats["calls"] == 3


def test_accumulate_unknown_shape_is_noop(fresh_memory):
    from src.utils.llm_utils import accumulate_token_usage
    class R:
        content = "no usage"
    accumulate_token_usage(R())
    stats = fresh_memory.get("llm_stats", {})
    # Empty or unset stats — the accumulator must never write noise.
    assert stats.get("total_tokens", 0) == 0
    assert stats.get("calls", 0) == 0


# ---- context_window_for ----

def test_context_window_matches_claude_versioned_name():
    from src.utils.llm_utils import context_window_for
    assert context_window_for("claude-sonnet-4-20250514") == 200_000


def test_context_window_matches_groq_llama():
    from src.utils.llm_utils import context_window_for
    assert context_window_for("llama-3.3-70b-versatile") == 128_000


def test_context_window_matches_gemini():
    from src.utils.llm_utils import context_window_for
    assert context_window_for("gemini-1.5-pro-exp") == 1_000_000


def test_context_window_unknown_returns_zero():
    from src.utils.llm_utils import context_window_for
    assert context_window_for("no-such-model") == 0
    assert context_window_for("") == 0
    assert context_window_for(None) == 0
