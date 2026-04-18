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
    # Permanent-for-session classes — retrying won't help until restart:
    "insufficient_balance": 0,  # e.g. DeepSeek 402 — provider out of credit
    "no_access": 0,             # e.g. GitHub Models 403 — PAT can't see model
}
_MAX_BACKOFF = 300  # cap for exponential backoff
# Session-permanent disable window — 10^9s ≈ 31 years, effectively "until process restart"
_SESSION_DISABLE_SECONDS = 10 ** 9
_PERMANENT_ERRORS = {"insufficient_balance", "no_access"}
_LATENCY_WINDOW = 50  # rolling window size for latency samples
_SPREAD_THRESHOLD = 0.8  # spread traffic if primary handles > 80% of calls
_ROBIN_DECAY_SECONDS = 3600  # reset usage counters every hour for fair distribution

# ── Connection Modes ─────────────────────────────────────────────────────────
# Each mode defines (headroom_weight, speed_weight, description).
# headroom_weight: how much to favor providers with remaining budget (longevity)
# speed_weight: how much to favor fast providers (performance)
CONNECTION_MODES = {
    "balanced": {
        "headroom": 0.6, "speed": 0.4,
        "description": "Default — balance longevity and speed for steady operation",
    },
    "performance": {
        "headroom": 0.15, "speed": 0.85,
        "description": "Prioritize speed — burn faster providers first, fall back when exhausted",
    },
    "endurance": {
        "headroom": 0.9, "speed": 0.1,
        "description": "Maximize longevity — strongly favor high-headroom providers, accept slower responses",
    },
    "grind": {
        "headroom": 0.0, "speed": 1.0,
        "description": "All-out speed — use the fastest provider exclusively, no budget pacing",
    },
}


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
    # True once we've seen a permanent-for-session error (e.g. 402/403).
    # Locks the provider out for the rest of the process so Robin stops picking it.
    session_disabled: bool = False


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
        # Connection mode: controls speed vs longevity tradeoff
        self._connection_mode = "balanced"
        # Round-robin state: tracks estimated token usage per provider within a decay window
        self._robin_index = 0  # simple counter for rotation
        self._robin_usage: dict[str, int] = {}  # provider -> estimated tokens used this window
        self._robin_window_start: float = time.time()
        # Free-tier capacity hints (estimated tokens/hour to stay safe)
        # Conservative: aim for 50% of advertised limits to leave headroom
        self._tier_budgets: dict[str, int] = {
            "groq":       6_000,    # 12K TPM limit, use ~50%/hr conservatively
            "cerebras":   30_000,   # 60K TPM, generous
            "mistral":    100_000,  # 500K TPM, very generous
            "google":     5_000,    # 10K TPM, tight
            "nvidia":     20_000,   # 40K TPM
            "openrouter": 5_000,    # 10K TPM, tight
            "deepinfra":  15_000,   # 30K TPM
            "cloudflare": 5_000,    # 10K TPM
            "hf":         15_000,   # 30K TPM
            "sambanova":  10_000,   # 20K TPM est, 10-30 RPM
            "github":     3_000,    # 50-150 req/day, very tight
            "deepseek":   50_000,   # No hard TPM limit, budget-gated
            "cohere":     2_000,    # 1K req/month, extremely tight — reserve for specific tasks
            "xai":        10_000,   # $25 credits, moderate burn rate
        }

    def _get_or_create(self, name: str) -> ProviderStatus:
        """Get existing provider status or create a new one. Must hold _lock."""
        if name not in self._providers:
            self._providers[name] = ProviderStatus(name=name)
        return self._providers[name]

    def record_success(self, name: str, latency_ms: float) -> None:
        """Record a successful LLM call. Resets failure counters."""
        with self._lock:
            ps = self._get_or_create(name)
            # A session-disabled provider shouldn't have been called at all; if a stray
            # success leaks through (e.g. a racing future we couldn't cancel), keep
            # the disable in place — don't re-open a provider we know is broken.
            if ps.session_disabled:
                return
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
        """Record a failed LLM call. Applies exponential backoff.
        Permanent-for-session errors (insufficient_balance, no_access) disable the
        provider for the rest of the process so Robin stops picking it and the
        L1 planner doesn't collapse to its fallback on repeat failures."""
        with self._lock:
            ps = self._get_or_create(name)
            ps.last_failure = time.time()
            ps.consecutive_failures += 1
            ps.error_type = error_type
            ps.total_calls += 1

            if error_type in _PERMANENT_ERRORS:
                # Disable for the session. Log once per provider — subsequent
                # failures of the same kind shouldn't spam the log.
                was_disabled = ps.session_disabled
                ps.session_disabled = True
                ps.status = "down"
                ps.backoff_until = time.time() + _SESSION_DISABLE_SECONDS
                if not was_disabled:
                    reason = {
                        "insufficient_balance": "402 Insufficient Balance — provider out of credit",
                        "no_access": "403 No access to configured model",
                    }[error_type]
                    print(f"🚫 [Health] {name} disabled for session: {reason}")
                return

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

    def set_tier_budget(self, name: str, tokens_per_hour: int) -> None:
        """Override the free-tier budget hint for a provider."""
        with self._lock:
            self._tier_budgets[name] = tokens_per_hour

    def set_connection_mode(self, mode: str) -> str:
        """Switch connection mode. Returns the active mode name.
        Modes: balanced, performance, endurance, grind."""
        mode = mode.lower().strip()
        if mode not in CONNECTION_MODES:
            available = ", ".join(CONNECTION_MODES.keys())
            raise ValueError(f"Unknown mode '{mode}'. Available: {available}")
        with self._lock:
            old = self._connection_mode
            self._connection_mode = mode
        desc = CONNECTION_MODES[mode]["description"]
        print(f"⚡ [Mode] Connection mode: {old} → {mode} ({desc})")
        return mode

    def get_connection_mode(self) -> dict:
        """Return current mode name and config."""
        with self._lock:
            mode = self._connection_mode
        return {"mode": mode, **CONNECTION_MODES[mode]}

    def _reset_robin_if_stale(self) -> None:
        """Reset usage counters if the decay window has elapsed. Must hold _lock."""
        now = time.time()
        if now - self._robin_window_start > _ROBIN_DECAY_SECONDS:
            self._robin_usage.clear()
            self._robin_window_start = now

    def record_robin_usage(self, name: str, estimated_tokens: int) -> None:
        """Track estimated token usage for round-robin budgeting."""
        with self._lock:
            self._reset_robin_if_stale()
            self._robin_usage[name] = self._robin_usage.get(name, 0) + estimated_tokens

    def get_robin_headroom(self, name: str) -> float:
        """Return fraction of budget remaining (1.0 = fresh, 0.0 = exhausted). Thread-safe."""
        with self._lock:
            self._reset_robin_if_stale()
            budget = self._tier_budgets.get(name, 10_000)
            used = self._robin_usage.get(name, 0)
            return max(0.0, 1.0 - used / budget)

    def select_robin_provider(self, available_names: list[str]) -> Optional[str]:
        """Weighted round-robin: pick the available provider using current connection mode.

        Score = headroom * hw + speed_score * sw  (weights from active CONNECTION_MODE)
        balanced: steady mix; performance: burn fast; endurance: conserve; grind: fastest only.
        """
        if not available_names:
            return None
        with self._lock:
            self._reset_robin_if_stale()
            mode_cfg = CONNECTION_MODES[self._connection_mode]
            hw = mode_cfg["headroom"]
            sw = mode_cfg["speed"]
            candidates = []
            for name in available_names:
                ps = self._providers.get(name)
                if ps and ps.backoff_until > time.time():
                    continue  # in backoff
                budget = self._tier_budgets.get(name, 10_000)
                used = self._robin_usage.get(name, 0)
                headroom = max(0.0, 1.0 - used / budget)
                # Speed score: inverse of avg latency, normalized
                latency = ps.avg_latency_ms if ps and ps.avg_latency_ms > 0 else 5000.0
                speed_score = min(1.0, 1000.0 / latency)  # 1s = 1.0, 5s = 0.2
                # Combined score using active mode weights
                score = headroom * hw + speed_score * sw
                candidates.append((name, score, headroom))

            if not candidates:
                return None

            # Sort by score descending; on tie, prefer more headroom
            candidates.sort(key=lambda x: (-x[1], -x[2]))
            winner = candidates[0][0]

            # Log rotation decision if interesting
            if len(candidates) > 1:
                top3 = [(n, f"{s:.2f}", f"{h:.0%}") for n, s, h in candidates[:3]]
                print(f"🔄 [Robin] Selected {winner} | top candidates: {top3}")
            return winner

    def get_diagnostics(self) -> dict:
        """Return comprehensive diagnostics for the /api/system/llm-diagnostics endpoint."""
        with self._lock:
            self._reset_robin_if_stale()
            now = time.time()
            window_elapsed = now - self._robin_window_start
            providers = {}
            for name, ps in self._providers.items():
                sorted_samples = sorted(ps.latency_samples) if ps.latency_samples else []
                budget = self._tier_budgets.get(name, 10_000)
                used = self._robin_usage.get(name, 0)
                headroom = max(0.0, 1.0 - used / budget)
                providers[name] = {
                    "status": ps.status,
                    "total_calls": ps.total_calls,
                    "calls_last_minute": ps.calls_last_minute,
                    "consecutive_failures": ps.consecutive_failures,
                    "last_error": ps.error_type or None,
                    "avg_latency_ms": round(ps.avg_latency_ms, 1),
                    "p50_ms": round(sorted_samples[len(sorted_samples) // 2], 1) if sorted_samples else None,
                    "p95_ms": round(sorted_samples[int(len(sorted_samples) * 0.95)], 1) if len(sorted_samples) >= 2 else None,
                    "backoff_until": round(ps.backoff_until - now, 1) if ps.backoff_until > now else None,
                    "last_success_ago": round(now - ps.last_success, 1) if ps.last_success > 0 else None,
                    "last_failure_ago": round(now - ps.last_failure, 1) if ps.last_failure > 0 else None,
                    # Round-robin stats
                    "budget_tokens_per_hour": budget,
                    "tokens_used_this_window": used,
                    "headroom_pct": round(headroom * 100, 1),
                }
            return {
                "round_robin": {
                    "enabled": True,
                    "mode": self._connection_mode,
                    "mode_description": CONNECTION_MODES[self._connection_mode]["description"],
                    "weights": {
                        "headroom": CONNECTION_MODES[self._connection_mode]["headroom"],
                        "speed": CONNECTION_MODES[self._connection_mode]["speed"],
                    },
                    "available_modes": {k: v["description"] for k, v in CONNECTION_MODES.items()},
                    "window_seconds": _ROBIN_DECAY_SECONDS,
                    "window_elapsed_seconds": round(window_elapsed, 1),
                },
                "providers": providers,
                "available_count": sum(
                    1 for ps in self._providers.values() if ps.backoff_until <= now
                ),
                "total_calls_all": sum(ps.total_calls for ps in self._providers.values()),
            }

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
