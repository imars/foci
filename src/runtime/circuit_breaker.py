# src/runtime/circuit_breaker.py
"""
CircuitBreaker — Resilience pattern for Foci agents/LLMs.

Prevents cascading failures on flaky providers (Groq, Ollama, agents).
States: CLOSED (normal), OPEN (fast-fail), HALF_OPEN (recovery test).
Configurable via model_priority.yaml.
"""
import time
from enum import Enum
from typing import Callable, Any

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, name: str = "default", failure_threshold: int = 5, recovery_timeout: int = 30):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = CircuitState.CLOSED

    def call(self, func: Callable, *args, **kwargs) -> Any:
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                print(f"🔄 [CircuitBreaker:{self.name}] Half-open — testing recovery")
            else:
                raise Exception(f"Circuit open for {self.name} — service unavailable (fast-fail)")

        try:
            result = func(*args, **kwargs)
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                print(f"✅ [CircuitBreaker:{self.name}] Recovered — closed")
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                print(f"🚨 [CircuitBreaker:{self.name}] Opened after {self.failure_count} failures")
            raise e

# Global instances for key components
_llm_circuit = CircuitBreaker("llm", failure_threshold=5, recovery_timeout=30)
_agent_circuit = CircuitBreaker("agent", failure_threshold=3, recovery_timeout=20)


def get_llm_circuit():
    return _llm_circuit

def get_agent_circuit():
    return _agent_circuit