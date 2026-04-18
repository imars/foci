"""Tests for FallbackLLM — rate-limit-triggered provider failover +
ProviderHealthRegistry integration."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.utils.fallback_llm import (
    FallbackLLM,
    _extract_rate_limit_info,
    _format_rate_limit_info,
    _headers_from,
    _is_rate_limit_error,
)


# ---------- rate-limit-error detection ----------


def test_rate_limit_matches_429():
    assert _is_rate_limit_error(Exception("HTTP status code: 429 too many"))


def test_rate_limit_matches_usage_limit_phrase():
    # What Ollama cloud returns on quota exhaustion:
    assert _is_rate_limit_error(
        Exception("you (imarshall) have reached your weekly usage limit"))


def test_rate_limit_matches_rate_limit_phrase():
    assert _is_rate_limit_error(Exception("rate limit exceeded"))


def test_rate_limit_matches_too_many_requests():
    assert _is_rate_limit_error(Exception("Too Many Requests"))


def test_non_rate_limit_not_matched():
    assert not _is_rate_limit_error(Exception("connection refused"))
    assert not _is_rate_limit_error(ValueError("bad prompt"))
    assert not _is_rate_limit_error(Exception("500 internal server error"))


# ---------- FallbackLLM semantics ----------


def _fake_llm(model_name: str, responses=None, raise_on_call=None):
    """Build a mock LangChain-style LLM with a .model attribute and an
    .invoke() that returns queued responses or raises a given exception."""
    m = MagicMock()
    m.model = model_name
    if raise_on_call is not None:
        m.invoke.side_effect = raise_on_call
    else:
        m.invoke.return_value = (responses or [f"resp-{model_name}"])[0]
    return m


def test_empty_providers_raises():
    with pytest.raises(ValueError, match="at least one provider"):
        FallbackLLM([])


def test_single_provider_hit():
    p = _fake_llm("primary-model", responses=["ok"])
    fb = FallbackLLM([("primary", p)])
    assert fb.invoke("hello") == "ok"
    assert fb.active_name() == "primary"


def test_primary_hit_no_fallback_called():
    p = _fake_llm("p-model", responses=["ok"])
    s = _fake_llm("s-model")
    fb = FallbackLLM([("primary", p), ("secondary", s)])
    fb.invoke("hello")
    s.invoke.assert_not_called()


def test_primary_rate_limited_promotes_secondary():
    p = _fake_llm("p-model", raise_on_call=Exception("429 usage limit"))
    s = _fake_llm("s-model", responses=["from-secondary"])
    fb = FallbackLLM([("primary", p), ("secondary", s)])

    out = fb.invoke("hello")
    assert out == "from-secondary"
    assert fb.active_name() == "secondary"


def test_after_promotion_secondary_is_tried_first():
    p = _fake_llm("p", raise_on_call=Exception("429"))
    s = _fake_llm("s", responses=["s1"])
    fb = FallbackLLM([("primary", p), ("secondary", s)])

    fb.invoke("a")
    p_calls = p.invoke.call_count
    s.invoke.return_value = "s2"
    fb.invoke("b")
    assert s.invoke.call_count == 2
    assert p.invoke.call_count == p_calls  # not re-probed


def test_non_rate_limit_error_propagates():
    p = _fake_llm("p", raise_on_call=ValueError("bad prompt"))
    s = _fake_llm("s", responses=["unreached"])
    fb = FallbackLLM([("primary", p), ("secondary", s)])

    with pytest.raises(ValueError, match="bad prompt"):
        fb.invoke("x")
    s.invoke.assert_not_called()


def test_all_providers_rate_limited_raises():
    p = _fake_llm("p", raise_on_call=Exception("429 primary"))
    s = _fake_llm("s", raise_on_call=Exception("429 secondary"))
    fb = FallbackLLM([("primary", p), ("secondary", s)])

    with pytest.raises(Exception, match="429"):
        fb.invoke("x")


def test_multiple_fallbacks_tried_in_order():
    p = _fake_llm("p", raise_on_call=Exception("429"))
    f1 = _fake_llm("f1", raise_on_call=Exception("rate limit"))
    f2 = _fake_llm("f2", responses=["f2-wins"])
    fb = FallbackLLM([("primary", p), ("fb1", f1), ("fb2", f2)])

    out = fb.invoke("x")
    assert out == "f2-wins"
    assert fb.active_name() == "fb2"
    p.invoke.assert_called_once()
    f1.invoke.assert_called_once()
    f2.invoke.assert_called_once()


def test_invoke_passes_through_kwargs():
    p = _fake_llm("p", responses=["ok"])
    fb = FallbackLLM([("primary", p)])
    fb.invoke("prompt", temperature=0.7)
    p.invoke.assert_called_once_with("prompt", temperature=0.7)


def test_model_reflects_active_provider():
    p = _fake_llm("p-model", raise_on_call=Exception("429"))
    s = _fake_llm("s-model", responses=["ok"])
    fb = FallbackLLM([("primary", p), ("secondary", s)])
    assert fb.model == "p-model"   # before any call
    fb.invoke("x")
    assert fb.model == "s-model"   # after promotion


# ---------- ProviderHealthRegistry integration ----------


class _FakeRegistry:
    """Minimal stand-in for ProviderHealthRegistry."""

    def __init__(self, unavailable=()):
        self._unavailable = set(unavailable)
        self.successes: list = []
        self.failures: list = []

    def is_available(self, name):
        return name not in self._unavailable

    def record_success(self, name, latency_ms):
        self.successes.append((name, latency_ms))

    def record_failure(self, name, error_type):
        self.failures.append((name, error_type))


def test_registry_records_success():
    p = _fake_llm("p", responses=["ok"])
    reg = _FakeRegistry()
    fb = FallbackLLM([("primary", p)], health_registry=reg)
    fb.invoke("hi")
    assert len(reg.successes) == 1
    assert reg.successes[0][0] == "primary"
    assert reg.successes[0][1] >= 0  # latency_ms


def test_registry_records_rate_limit_failure():
    p = _fake_llm("p", raise_on_call=Exception("429"))
    s = _fake_llm("s", responses=["ok"])
    reg = _FakeRegistry()
    fb = FallbackLLM([("primary", p), ("secondary", s)],
                      health_registry=reg)
    fb.invoke("x")
    assert ("primary", "rate_limit") in reg.failures
    assert ("secondary", reg.successes[0][1]) and reg.successes[0][0] == "secondary"


def test_registry_unavailable_provider_is_skipped():
    # Primary is marked unavailable by the registry; wrapper should
    # not even invoke it.
    p = _fake_llm("p", responses=["should not be called"])
    s = _fake_llm("s", responses=["ok"])
    reg = _FakeRegistry(unavailable=["primary"])
    fb = FallbackLLM([("primary", p), ("secondary", s)],
                      health_registry=reg)
    out = fb.invoke("x")
    assert out == "ok"
    p.invoke.assert_not_called()
    # No rate-limit failure recorded for primary — it wasn't even tried
    assert all(f[0] != "primary" for f in reg.failures)


def test_registry_all_unavailable_raises():
    p = _fake_llm("p", responses=["unused"])
    s = _fake_llm("s", responses=["unused"])
    reg = _FakeRegistry(unavailable=["primary", "secondary"])
    fb = FallbackLLM([("primary", p), ("secondary", s)],
                      health_registry=reg)
    with pytest.raises(RuntimeError, match="all providers"):
        fb.invoke("x")


def test_non_rate_limit_error_records_generic_failure():
    p = _fake_llm("p", raise_on_call=ValueError("bad prompt"))
    reg = _FakeRegistry()
    fb = FallbackLLM([("primary", p)], health_registry=reg)
    with pytest.raises(ValueError):
        fb.invoke("x")
    assert ("primary", "error") in reg.failures


# ---------- Rate-limit header extraction ----------


def _exc_with_headers(msg, headers):
    """Build a mock exception that carries headers the way openai /
    anthropic clients expose them: exc.response.headers."""
    exc = RuntimeError(msg)
    response = MagicMock()
    response.headers = headers
    exc.response = response
    return exc


def _exc_with_direct_headers(msg, headers):
    """Some libraries put headers directly on the exception."""
    exc = RuntimeError(msg)
    exc.headers = headers
    return exc


def test_headers_from_response_path():
    exc = _exc_with_headers("429 rate limit", {"retry-after": "60"})
    h = _headers_from(exc)
    assert h == {"retry-after": "60"}


def test_headers_from_direct_path():
    exc = _exc_with_direct_headers("rate limit", {"Retry-After": "30"})
    h = _headers_from(exc)
    # Keys are lowercased
    assert h == {"retry-after": "30"}


def test_headers_from_no_headers():
    # Ollama-style: just a string message, no response or headers attrs
    assert _headers_from(Exception("weekly usage limit")) is None


def test_extract_rate_limit_info_picks_known_keys():
    exc = _exc_with_headers("429", {
        "retry-after": "3600",
        "x-ratelimit-remaining": "0",
        "x-ratelimit-limit": "1000",
        "content-type": "application/json",   # noise — should be filtered
        "date": "Tue, 01 Jan 2030 00:00:00 GMT",
    })
    info = _extract_rate_limit_info(exc)
    assert info is not None
    assert info["retry-after"] == "3600"
    assert info["x-ratelimit-remaining"] == "0"
    assert info["x-ratelimit-limit"] == "1000"
    # Noise headers are filtered out
    assert "content-type" not in info
    assert "date" not in info


def test_extract_rate_limit_info_no_headers_returns_none():
    assert _extract_rate_limit_info(Exception("weekly usage limit")) is None


def test_extract_rate_limit_info_unknown_headers_only_returns_none():
    exc = _exc_with_headers("429", {"x-custom-stuff": "zzz"})
    # None of the keys match our known list
    assert _extract_rate_limit_info(exc) is None


def test_extract_rate_limit_info_anthropic_headers():
    exc = _exc_with_headers("429", {
        "anthropic-ratelimit-requests-remaining": "0",
        "anthropic-ratelimit-requests-reset": "2030-01-01T00:00:00Z",
    })
    info = _extract_rate_limit_info(exc)
    assert info is not None
    assert info["anthropic-ratelimit-requests-remaining"] == "0"


def test_format_rate_limit_info_retry_after_enriches():
    """retry-after in seconds gets a reset-time appendix."""
    info = {"retry-after": "3600"}
    s = _format_rate_limit_info(info)
    # Has the raw value + a reset hint
    assert "retry-after=3600" in s
    assert "reset at" in s
    assert "UTC" in s


def test_format_rate_limit_info_reset_epoch_enriches():
    """x-ratelimit-reset as unix epoch (past year 2001) gets enriched."""
    # 1893456000 = 2030-01-01T00:00:00 UTC
    info = {"x-ratelimit-reset": "1893456000"}
    s = _format_rate_limit_info(info)
    assert "1893456000" in s
    assert "reset at 00:00:00 UTC" in s
    assert "2030-01-01" in s


def test_format_rate_limit_info_reset_delta_enriches():
    """x-ratelimit-reset as seconds-from-now (small value) also enriched."""
    info = {"x-ratelimit-reset": "30"}
    s = _format_rate_limit_info(info)
    assert "x-ratelimit-reset=30" in s
    assert "reset at" in s


def test_format_rate_limit_info_non_numeric_graceful():
    """Non-numeric values don't break formatting."""
    info = {"retry-after": "Sun, 06 Apr 2031 00:00:00 GMT"}
    s = _format_rate_limit_info(info)
    # Raw value preserved; no crash even though we can't parse it
    assert "retry-after=" in s


# ---------- Integration: invoke surfaces rate-limit info ----------


def test_invoke_captures_last_rate_limit_info_even_when_fallback_succeeds():
    """Primary 429 → fallback succeeds → info from the 429 is stashed."""
    p = MagicMock()
    p.model = "p-model"
    p.invoke.side_effect = _exc_with_headers(
        "429 rate limit", {"retry-after": "90"})
    s = MagicMock()
    s.model = "s-model"
    s_ai = MagicMock(); s_ai.content = "ok"
    s.invoke.return_value = s_ai
    fb = FallbackLLM([("primary", p), ("secondary", s)])
    fb.invoke("x")
    info = fb.last_rate_limit_info()
    assert info is not None
    assert info["provider"] == "primary"
    assert info["info"] == {"retry-after": "90"}
    assert "at" in info


def test_invoke_last_rate_limit_info_updates_on_subsequent_429():
    p = MagicMock()
    p.model = "p"
    p.invoke.side_effect = [
        _exc_with_headers("429", {"retry-after": "10"}),
        _exc_with_headers("429", {"retry-after": "20"}),
    ]
    s = MagicMock()
    s.model = "s"
    ai1 = MagicMock(); ai1.content = "ok1"
    ai2 = MagicMock(); ai2.content = "ok2"
    s.invoke.side_effect = [ai1, ai2]
    fb = FallbackLLM([("primary", p), ("secondary", s)])
    fb.invoke("first")
    # After first call, stash reflects primary 429
    info1 = fb.last_rate_limit_info()
    assert info1["info"]["retry-after"] == "10"
    # Force another primary attempt by resetting active_idx back
    fb._active_idx = 0
    fb.invoke("second")
    info2 = fb.last_rate_limit_info()
    assert info2["info"]["retry-after"] == "20"
    assert info2["at"] >= info1["at"]


def test_invoke_last_rate_limit_info_none_before_any_429():
    p = MagicMock(); p.model = "p"
    ai = MagicMock(); ai.content = "ok"
    p.invoke.return_value = ai
    fb = FallbackLLM([("primary", p)])
    fb.invoke("x")
    assert fb.last_rate_limit_info() is None


def test_invoke_ollama_style_429_without_headers():
    """An Ollama-style 429 (just a message, no headers) still records
    the event — info is None but the provider name + timestamp land."""
    p = MagicMock(); p.model = "p"
    p.invoke.side_effect = Exception(
        "you (x) have reached your weekly usage limit (status code: 429)")
    s = MagicMock(); s.model = "s"
    ai = MagicMock(); ai.content = "ok"
    s.invoke.return_value = ai
    fb = FallbackLLM([("primary", p), ("secondary", s)])
    fb.invoke("x")
    info = fb.last_rate_limit_info()
    assert info is not None
    assert info["provider"] == "primary"
    assert info["info"] is None  # no headers to extract


def test_registry_exceptions_dont_break_invoke():
    # A broken registry shouldn't take down the call path.
    class _Broken:
        def is_available(self, name):
            raise RuntimeError("registry fail")

        def record_success(self, name, latency_ms):
            raise RuntimeError("registry fail")

        def record_failure(self, name, error_type):
            raise RuntimeError("registry fail")

    p = _fake_llm("p", responses=["ok"])
    fb = FallbackLLM([("primary", p)], health_registry=_Broken())
    # Should still work despite the broken registry
    assert fb.invoke("x") == "ok"
