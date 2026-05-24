# src/runtime/chaos_engine.py
"""
ChaosEngine — Chaos Engineering for Foci resilience testing.

Fault Injection Strategies:
- LLM_TIMEOUT: Simulate LLM call timeouts
- RATE_LIMIT_SPIKE: Burst rate limits
- AGENT_CRASH: Random agent failure
- VECTOR_STORE_FAIL: Memory/vector errors
- NETWORK_PARTITION: Simulated disconnect

Configurable via env (CHAOS_ENABLED, CHAOS_STRATEGY) or code.

MONITORING: Injection counters + structured events (CIRCUIT_STATE_CHANGE with chaos type).
"""
import os
import random
import time
from typing import Callable, Any
from enum import Enum

try:
    from src.observation import record, Layer, EventType
except ImportError:
    record = None
    Layer = None
    EventType = None

class FaultStrategy(Enum):
    LLM_TIMEOUT = "llm_timeout"
    RATE_LIMIT_SPIKE = "rate_limit_spike"
    AGENT_CRASH = "agent_crash"
    VECTOR_STORE_FAIL = "vector_store_fail"
    NETWORK_PARTITION = "network_partition"
    RANDOM = "random"

class ChaosEngine:
    def __init__(self, enabled: bool = None, failure_rate: float = 0.1, max_delay: float = 2.0, strategy: FaultStrategy = FaultStrategy.RANDOM):
        self.enabled = enabled if enabled is not None else os.getenv("CHAOS_ENABLED", "false").lower() == "true"
        self.failure_rate = failure_rate
        self.max_delay = max_delay
        self.strategy = strategy
        self._stats = {"injections": 0, "delays": 0, "faults": 0}  # Monitoring
        if self.enabled:
            print(f"🔥 [ChaosEngine] ENABLED — strategy={self.strategy.value}, rate={failure_rate}")

    def get_chaos_stats(self) -> dict:
        """Return copy of injection monitoring stats."""
        return self._stats.copy()

    def maybe_inject(self, func: Callable, *args, **kwargs) -> Any:
        if not self.enabled:
            return func(*args, **kwargs)

        # Random delay (chaos latency)
        if random.random() < 0.3:
            delay = random.uniform(0.1, self.max_delay)
            self._stats["delays"] += 1
            print(f"⏳ [Chaos] Injecting {delay:.1f}s delay [stats: {self._stats}]")
            time.sleep(delay)

        # Fault injection based on strategy
        if random.random() < self.failure_rate:
            self._stats["injections"] += 1
            self._stats["faults"] += 1
            if record and EventType:
                record(Layer.L2, EventType.CIRCUIT_STATE_CHANGE, payload={"type": "chaos_injection", "strategy": self.strategy.value, "stats": self._stats})
            if self.strategy == FaultStrategy.LLM_TIMEOUT:
                print(f"💥 [Chaos] LLM_TIMEOUT fault [stats: {self._stats}]")
                raise TimeoutError("Chaos: LLM timeout injected")
            elif self.strategy == FaultStrategy.RATE_LIMIT_SPIKE:
                print(f"💥 [Chaos] RATE_LIMIT_SPIKE fault [stats: {self._stats}]")
                raise Exception("429: Chaos rate limit spike")
            elif self.strategy == FaultStrategy.AGENT_CRASH:
                print(f"💥 [Chaos] AGENT_CRASH fault [stats: {self._stats}]")
                raise Exception("Chaos: Agent crashed (simulated)")
            elif self.strategy == FaultStrategy.VECTOR_STORE_FAIL:
                print(f"💥 [Chaos] VECTOR_STORE_FAIL fault [stats: {self._stats}]")
                raise Exception("Chaos: Vector store unavailable")
            elif self.strategy == FaultStrategy.NETWORK_PARTITION:
                print(f"💥 [Chaos] NETWORK_PARTITION fault [stats: {self._stats}]")
                raise ConnectionError("Chaos: Network partition")
            else:  # RANDOM
                error_types = ["timeout", "rate_limit", "auth", "unknown"]
                err = random.choice(error_types)
                print(f"💥 [Chaos] RANDOM {err} fault [stats: {self._stats}]")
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

def enable_chaos(failure_rate: float = 0.15, strategy: FaultStrategy = FaultStrategy.RANDOM):
    global _chaos
    _chaos = ChaosEngine(enabled=True, failure_rate=failure_rate, strategy=strategy)
    return _chaos
