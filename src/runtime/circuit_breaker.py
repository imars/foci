# src/runtime/circuit_breaker.py
"""
CircuitBreaker — Resilience pattern for Foci agents/LLMs.

States: CLOSED, OPEN, HALF_OPEN. Configurable thresholds.
Compatible with ChaosEngine and RateLimiter (outer wrappers).

FULL INTEGRATION: Decorator wraps added in LLMProvider + HybridLLMRouter for complete #528 features.
"""
import time
from enum import Enum
from typing import Callable, Any
import os

class CircuitState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitBreaker:
    def __init__(self, name: str = "default", failure_threshold: int = None, recovery_timeout: int = None):
        self.name = name
        self.failure_threshold = failure_threshold or int(os.getenv("CIRCUIT_FAILURE_THRESHOLD", 5))
        self.recovery_timeout = recovery_timeout or int(os.getenv("CIRCUIT_RECOVERY_TIMEOUT", 30))
        self.half_open_max_calls = int(os.getenv("CIRCUIT_HALF_OPEN_MAX", 3))
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = CircuitState.CLOSED
        self.half_open_calls = 0

    def call(self, func: Callable, *args, **kwargs) -> Any:
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                self.half_open_calls = 0
                print(f"🔄 [CircuitBreaker:{self.name}] Half-open — testing recovery")
            else:
                raise Exception(f"Circuit open for {self.name} — service unavailable")

        try:
            result = func(*args, **kwargs)
            if self.state == CircuitState.HALF_OPEN:
                self.half_open_calls += 1
                if self.half_open_calls >= self.half_open_max_calls:
                    self.state = CircuitState.CLOSED
                    self.failure_count = 0
                    print(f"✅ [CircuitBreaker:{self.name}] Recovered to CLOSED")
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                print(f"🚨 [CircuitBreaker:{self.name}] Opened after {self.failure_count} failures")
            raise e

_llm_circuit = CircuitBreaker("llm")
_agent_circuit = CircuitBreaker("agent", failure_threshold=3, recovery_timeout=20)

def get_llm_circuit():
    return _llm_circuit

def get_agent_circuit():
    return _agent_circuit
