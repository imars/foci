"""Tests for FallbackLLM — rate-limit-triggered provider failover +
ProviderHealthRegistry integration."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.utils.fallback_llm import FallbackLLM, _is_rate_limit_error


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
