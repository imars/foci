# src/runtime/provider_health.py
"""
ProviderHealthRegistry — Thread-safe circuit breaker + latency tracking for LLM providers.
Singleton registry that tracks provider health, applies backoff on failures,
and enables latency-aware routing for racing decisions.
"""
import threading
import time
import random
from dataclasses import dataclass, field
from typing import Optional


# Backoff durations by error type (seconds)
_BACKOFF_DURATIONS = {
    "rate_limit": 60,
    "auth": 300,
    "model_not_found": 300,
    "timeout": 30,
    "unknown": 30,
}
_MAX_BACKOFF = 300  # cap for exponential backoff
_LATENCY_WINDOW = 50  # rolling window size for latency samples
_SPREAD_THRESHOLD = 0.8  # spread traffic if primary handles > 80% of calls


@dataclass
class ProviderStatus:
    name: str
    status: str = "healthy"  # "healthy" | "degraded" | "down"
    last_failure: float = 0.0
    last_success: float = 0.0
    consecutive_failures: int = 0
    backoff_until: float = 0.0
    avg_latency_ms: float = 0.0
    latency_samples: list = field(default_factory=list)
    error_type: str = ""
    total_calls: int = 0
    calls_last_minute: int = 0
    _minute_start: float = 0.0


class ProviderHealthRegistry:
    """Thread-safe singleton for tracking LLM provider health."""
    _instance: Optional["ProviderHealthRegistry"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "ProviderHealthRegistry":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """For testing only — reset the singleton."""
        with cls._instance_lock:
            cls._instance = None

    def __init__(self):
        self._lock = threading.Lock()
        self._providers: dict[str, ProviderStatus] = {}

    def _get_or_create(self, name: str) -> ProviderStatus:
        """Get existing provider status or create a new one. Must hold _lock."""
        if name not in self._providers:
            self._providers[name] = ProviderStatus(name=name)
        return self._providers[name]

    def record_success(self, name: str, latency_ms: float) -> None:
        """Record a successful LLM call. Resets failure counters."""
        with self._lock:
            ps = self._get_or_create(name)
            ps.last_success = time.time()
            ps.consecutive_failures = 0
            ps.error_type = ""
            ps.backoff_until = 0.0
            ps.status = "healthy"
            ps.total_calls += 1
            # Rolling latency window
            ps.latency_samples.append(latency_ms)
            if len(ps.latency_samples) > _LATENCY_WINDOW:
                ps.latency_samples = ps.latency_samples[-_LATENCY_WINDOW:]
            ps.avg_latency_ms = sum(ps.latency_samples) / len(ps.latency_samples)
            # Per-minute tracking
            now = time.time()
            if now - ps._minute_start > 60:
                ps.calls_last_minute = 0
                ps._minute_start = now
            ps.calls_last_minute += 1

    def record_failure(self, name: str, error_type: str = "unknown") -> None:
        """Record a failed LLM call. Applies exponential backoff."""
        with self._lock:
            ps = self._get_or_create(name)
            ps.last_failure = time.time()
            ps.consecutive_failures += 1
            ps.error_type = error_type
            ps.total_calls += 1

            # Exponential backoff: base * 2^(failures-1), capped
            base = _BACKOFF_DURATIONS.get(error_type, _BACKOFF_DURATIONS["unknown"])
            backoff = min(base * (2 ** (ps.consecutive_failures - 1)), _MAX_BACKOFF)
            ps.backoff_until = time.time() + backoff

            # Status transitions
            if ps.consecutive_failures >= 3:
                ps.status = "down"
            elif ps.consecutive_failures >= 1:
                ps.status = "degraded"

            print(f"🔴 [Health] {name}: {error_type} (failures={ps.consecutive_failures}, backoff={backoff:.0f}s, status={ps.status})")

    def is_available(self, name: str) -> bool:
        """Check if a provider is available (not in backoff)."""
        with self._lock:
            ps = self._providers.get(name)
            if ps is None:
                return True  # unknown provider = assume available
            if ps.backoff_until <= time.time():
                # Backoff expired — allow one attempt (degraded state)
                if ps.status == "down":
                    ps.status = "degraded"
                return True
            return False

    def get_available_providers(self) -> list[str]:
        """Return available providers sorted by avg latency (ascending)."""
        with self._lock:
            now = time.time()
            available = []
            for name, ps in self._providers.items():
                if ps.backoff_until <= now:
                    available.append((name, ps.avg_latency_ms))
            available.sort(key=lambda x: x[1] if x[1] > 0 else float('inf'))
            return [name for name, _ in available]

    def get_fastest_available(self, n: int) -> list[str]:
        """Return top N available providers by p50 latency."""
        with self._lock:
            now = time.time()
            candidates = []
            for name, ps in self._providers.items():
                if ps.backoff_until <= now and ps.latency_samples:
                    sorted_samples = sorted(ps.latency_samples)
                    p50 = sorted_samples[len(sorted_samples) // 2]
                    candidates.append((name, p50))
            candidates.sort(key=lambda x: x[1])
            return [name for name, _ in candidates[:n]]

    def should_spread(self, primary_name: str) -> bool:
        """Should we spread traffic away from the primary provider?
        Returns True if primary handles > 80% of recent calls AND alternatives exist."""
        with self._lock:
            ps = self._providers.get(primary_name)
            if not ps:
                return False
            total_recent = sum(p.calls_last_minute for p in self._providers.values())
            if total_recent < 5:
                return False  # too few calls to decide
            primary_share = ps.calls_last_minute / total_recent
            if primary_share <= _SPREAD_THRESHOLD:
                return False
            # Check if alternatives are healthy
            now = time.time()
            healthy_alternatives = [
                n for n, p in self._providers.items()
                if n != primary_name and p.status == "healthy" and p.backoff_until <= now
            ]
            return len(healthy_alternatives) > 0

    def get_spread_target(self, primary_name: str) -> Optional[str]:
        """Pick a healthy alternative provider for load spreading."""
        with self._lock:
            now = time.time()
            alternatives = [
                (n, p.avg_latency_ms) for n, p in self._providers.items()
                if n != primary_name and p.status == "healthy" and p.backoff_until <= now
                and p.latency_samples  # only spread to providers we've seen succeed
            ]
            if not alternatives:
                return None
            # Weighted random by inverse latency (faster = more likely)
            alternatives.sort(key=lambda x: x[1])
            return alternatives[0][0]  # fastest alternative

    def get_status(self) -> dict:
        """Return full health status for API exposure."""
        with self._lock:
            result = {}
            for name, ps in self._providers.items():
                sorted_samples = sorted(ps.latency_samples) if ps.latency_samples else []
                result[name] = {
                    "status": ps.status,
                    "avg_latency_ms": round(ps.avg_latency_ms, 1),
                    "p50_ms": round(sorted_samples[len(sorted_samples) // 2], 1) if sorted_samples else None,
                    "p95_ms": round(sorted_samples[int(len(sorted_samples) * 0.95)], 1) if len(sorted_samples) >= 2 else None,
                    "total_calls": ps.total_calls,
                    "consecutive_failures": ps.consecutive_failures,
                    "last_error": ps.error_type or None,
                    "backoff_until": ps.backoff_until if ps.backoff_until > time.time() else None,
                }
            return result
