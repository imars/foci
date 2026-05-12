# src/runtime/chaos_engine.py
"""
ChaosEngine — Chaos Engineering for Foci resilience testing.

Intentionally inject failures (random errors, delays, agent crashes) to validate CircuitBreaker, rate limiting, and fallbacks.
Configurable via env or config (CHAOS_ENABLED, CHAOS_FAILURE_RATE).
"""
import os
import random
import time
from typing import Callable, Any

class ChaosEngine:
    def __init__(self, enabled: bool = None, failure_rate: float = 0.1, max_delay: float = 2.0):
        self.enabled = enabled if enabled is not None else os.getenv("CHAOS_ENABLED", "false").lower() == "true"
        self.failure_rate = failure_rate
        self.max_delay = max_delay
        if self.enabled:
            print("🔥 [ChaosEngine] ENABLED — injecting failures for resilience testing")

    def maybe_inject(self, func: Callable, *args, **kwargs) -> Any:
        if not self.enabled:
            return func(*args, **kwargs)

        # Random delay (chaos latency)
        if random.random() < 0.3:
            delay = random.uniform(0.1, self.max_delay)
            print(f"⏳ [Chaos] Injecting {delay:.1f}s delay")
            time.sleep(delay)

        # Random failure (chaos error)
        if random.random() < self.failure_rate:
            error_types = ["timeout", "rate_limit", "auth", "unknown"]
            err = random.choice(error_types)
            print(f"💥 [Chaos] Injecting {err} failure")
            if err == "timeout":
                raise TimeoutError("Chaos: simulated timeout")
            elif err == "rate_limit":
                raise Exception("429: Chaos rate limit")
            elif err == "auth":
                raise Exception("401: Chaos auth failure")
            else:
                raise Exception("Chaos: simulated unknown error")

        return func(*args, **kwargs)

# Global instance
_chaos = ChaosEngine()

def get_chaos_engine():
    return _chaos

def enable_chaos(failure_rate: float = 0.15):
    global _chaos
    _chaos = ChaosEngine(enabled=True, failure_rate=failure_rate)
    return _chaos