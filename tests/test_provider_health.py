# tests/test_provider_health.py
"""Unit tests for ProviderHealthRegistry — circuit breaker, backoff, latency tracking."""
import threading
import time
from unittest.mock import patch
import pytest

from src.runtime.provider_health import ProviderHealthRegistry, _BACKOFF_DURATIONS


@pytest.fixture(autouse=True)
def reset_registry():
    """Reset singleton between tests."""
    ProviderHealthRegistry.reset_instance()
    yield
    ProviderHealthRegistry.reset_instance()


@pytest.fixture
def registry():
    return ProviderHealthRegistry.get_instance()


class TestSingleton:
    def test_singleton_returns_same_instance(self):
        r1 = ProviderHealthRegistry.get_instance()
        r2 = ProviderHealthRegistry.get_instance()
        assert r1 is r2

    def test_reset_creates_new_instance(self):
        r1 = ProviderHealthRegistry.get_instance()
        ProviderHealthRegistry.reset_instance()
        r2 = ProviderHealthRegistry.get_instance()
        assert r1 is not r2


class TestRecordSuccess:
    def test_records_latency(self, registry):
        registry.record_success("groq", 450.0)
        status = registry.get_status()
        assert status["groq"]["avg_latency_ms"] == 450.0
        assert status["groq"]["status"] == "healthy"
        assert status["groq"]["total_calls"] == 1

    def test_rolling_average(self, registry):
        registry.record_success("groq", 100.0)
        registry.record_success("groq", 300.0)
        status = registry.get_status()
        assert status["groq"]["avg_latency_ms"] == 200.0

    def test_resets_failure_state(self, registry):
        registry.record_failure("groq", "rate_limit")
        registry.record_failure("groq", "rate_limit")
        registry.record_failure("groq", "rate_limit")
        assert registry.get_status()["groq"]["status"] == "down"
        registry.record_success("groq", 200.0)
        assert registry.get_status()["groq"]["status"] == "healthy"
        assert registry.get_status()["groq"]["consecutive_failures"] == 0


class TestRecordFailure:
    def test_single_failure_sets_degraded(self, registry):
        registry.record_failure("cerebras", "timeout")
        s = registry.get_status()["cerebras"]
        assert s["status"] == "degraded"
        assert s["consecutive_failures"] == 1

    def test_three_failures_sets_down(self, registry):
        for _ in range(3):
            registry.record_failure("cerebras", "rate_limit")
        assert registry.get_status()["cerebras"]["status"] == "down"

    def test_backoff_applied(self, registry):
        registry.record_failure("groq", "rate_limit")
        assert not registry.is_available("groq")  # should be in backoff

    def test_exponential_backoff(self, registry):
        registry.record_failure("groq", "rate_limit")
        s1 = registry.get_status()["groq"]["backoff_until"]
        registry.record_failure("groq", "rate_limit")
        s2 = registry.get_status()["groq"]["backoff_until"]
        # Second backoff should be longer (exponential)
        assert s2 > s1

    def test_auth_error_longer_backoff(self, registry):
        registry.record_failure("openrouter", "auth")
        s = registry.get_status()["openrouter"]
        assert s["backoff_until"] is not None


class TestPermanentSessionDisable:
    def test_insufficient_balance_disables_for_session(self, registry):
        registry.record_failure("deepseek", "insufficient_balance")
        assert registry.is_available("deepseek") is False
        s = registry.get_status()["deepseek"]
        assert s["status"] == "down"
        # Backoff should be far in the future, not just the 5-min cap
        assert s["backoff_until"] > 10_000  # seconds

    def test_no_access_disables_for_session(self, registry):
        registry.record_failure("github", "no_access")
        assert registry.is_available("github") is False
        assert registry.get_status()["github"]["status"] == "down"

    def test_session_disable_survives_success(self, registry):
        """A stray race-success after disable must not re-open the provider."""
        registry.record_failure("deepseek", "insufficient_balance")
        registry.record_success("deepseek", 100.0)
        assert registry.is_available("deepseek") is False

    def test_session_disable_excluded_from_robin(self, registry):
        registry.record_failure("github", "no_access")
        registry.record_success("groq", 100.0)
        pick = registry.select_robin_provider(["github", "groq"])
        assert pick == "groq"


class TestErrorClassification:
    """Covers the _classify_error helper in llm_provider — lives here because
    mis-classification is what lets 402/403 slip past the health registry."""

    def test_402_insufficient_balance(self):
        from src.runtime.llm_provider import _classify_error
        assert _classify_error("APIStatusError: 402 Insufficient Balance") == "insufficient_balance"

    def test_403_no_access_to_model(self):
        from src.runtime.llm_provider import _classify_error
        assert _classify_error("PermissionDeniedError: 403 No access to model: openai/gpt-4o") == "no_access"

    def test_bare_403_without_access_marker_is_unknown(self):
        # A naked 403 without an access-denied marker shouldn't be permanently disabled
        from src.runtime.llm_provider import _classify_error
        assert _classify_error("403") != "no_access"


class TestIsAvailable:
    def test_unknown_provider_is_available(self, registry):
        assert registry.is_available("never_seen") is True

    def test_healthy_provider_is_available(self, registry):
        registry.record_success("groq", 100.0)
        assert registry.is_available("groq") is True

    def test_backed_off_provider_unavailable(self, registry):
        registry.record_failure("groq", "rate_limit")
        assert registry.is_available("groq") is False

    def test_backoff_expires(self, registry):
        registry.record_failure("groq", "timeout")
        # Manually expire the backoff
        with registry._lock:
            registry._providers["groq"].backoff_until = time.time() - 1
        assert registry.is_available("groq") is True

    def test_down_transitions_to_degraded_on_expiry(self, registry):
        for _ in range(3):
            registry.record_failure("groq", "rate_limit")
        assert registry.get_status()["groq"]["status"] == "down"
        # Expire backoff
        with registry._lock:
            registry._providers["groq"].backoff_until = time.time() - 1
        registry.is_available("groq")
        assert registry.get_status()["groq"]["status"] == "degraded"


class TestGetAvailableProviders:
    def test_sorted_by_latency(self, registry):
        registry.record_success("slow", 1000.0)
        registry.record_success("fast", 100.0)
        registry.record_success("medium", 500.0)
        available = registry.get_available_providers()
        assert available == ["fast", "medium", "slow"]

    def test_excludes_backed_off(self, registry):
        registry.record_success("good", 100.0)
        registry.record_failure("bad", "auth")
        available = registry.get_available_providers()
        assert "good" in available
        assert "bad" not in available


class TestGetFastestAvailable:
    def test_returns_top_n(self, registry):
        registry.record_success("a", 100.0)
        registry.record_success("b", 200.0)
        registry.record_success("c", 300.0)
        registry.record_success("d", 400.0)
        fastest = registry.get_fastest_available(2)
        assert fastest == ["a", "b"]

    def test_excludes_no_samples(self, registry):
        registry.record_success("a", 100.0)
        registry.record_failure("b", "timeout")  # no success samples
        fastest = registry.get_fastest_available(5)
        assert "b" not in fastest


class TestShouldSpread:
    def test_too_few_calls(self, registry):
        registry.record_success("groq", 100.0)
        assert registry.should_spread("groq") is False

    def test_no_spread_when_balanced(self, registry):
        for _ in range(5):
            registry.record_success("groq", 100.0)
            registry.record_success("cerebras", 100.0)
        assert registry.should_spread("groq") is False

    def test_spread_when_primary_dominant(self, registry):
        for _ in range(10):
            registry.record_success("groq", 100.0)
        registry.record_success("cerebras", 100.0)
        assert registry.should_spread("groq") is True


class TestThreadSafety:
    def test_concurrent_record(self, registry):
        errors = []

        def record_many(provider, n):
            try:
                for i in range(n):
                    registry.record_success(provider, float(i * 10))
                    registry.record_failure(provider, "timeout")
                    registry.is_available(provider)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=record_many, args=(f"p{i}", 100)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0
        # All providers should have recorded calls
        status = registry.get_status()
        for i in range(8):
            assert status[f"p{i}"]["total_calls"] == 200  # 100 success + 100 failure


class TestGetStatus:
    def test_empty_registry(self, registry):
        assert registry.get_status() == {}

    def test_includes_p50_p95(self, registry):
        for i in range(20):
            registry.record_success("groq", float(i * 50))
        s = registry.get_status()["groq"]
        assert s["p50_ms"] is not None
        assert s["p95_ms"] is not None

    def test_backoff_cleared_when_expired(self, registry):
        registry.record_failure("groq", "timeout")
        with registry._lock:
            registry._providers["groq"].backoff_until = time.time() - 1
        s = registry.get_status()["groq"]
        assert s["backoff_until"] is None  # expired, should show None
