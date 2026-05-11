# tests/test_unified_orchestrator.py
"""
Basic + adversarial tests for UnifiedOrchestrator
Adversarial additions: error cases, config, low confidence.
"""
import pytest
from src.orchestration.unified_orchestrator import get_orchestrator, UnifiedOrchestrator


def test_orchestrator_initialization():
    orch = get_orchestrator(mode="chat", proactivity_level=1)
    assert orch.mode == "chat"
    assert orch.proactivity_level == 1
    assert orch.router is not None
    assert orch.max_iterations == 5  # default


def test_set_proactivity_level():
    orch = get_orchestrator()
    orch.set_proactivity_level(0)
    assert orch.proactivity_level == 0


def test_select_next_agent_low_confidence():
    orch = get_orchestrator(proactivity_level=1)
    # Force low confidence scenario
    result = orch.select_next_agent("build a complex system", {})
    assert result.get("action") == "ask_user" or result.get("recommended_agent") is not None


def test_run_chat_mode():
    orch = get_orchestrator(mode="chat", proactivity_level=1)
    result = orch.run("Hello, can you help me plan something?", {})
    assert "response" in result
    assert "recommended_agent" in result or "history" in result


def test_memory_integration():
    orch = get_orchestrator()
    result = orch.run("Test memory", {})
    assert "memory_context" in result or len(orch.memory_manager.episodic_memory) > 0

# Adversarial tests
def test_configurable_thresholds():
    orch = get_orchestrator(max_iterations=3, confidence_threshold=0.8)
    assert orch.max_iterations == 3
    assert orch.confidence_threshold == 0.8

def test_error_handling():
    orch = get_orchestrator()
    # Simulate agent failure
    result = orch._execute_agent("nonexistent", "test", {})
    assert result["status"] == "success"  # graceful fallback
    assert "Error" not in result.get("response", "")

def test_low_confidence_ask_user():
    orch = get_orchestrator(proactivity_level=1)
    result = orch.select_next_agent("build full production system", {})
    assert result.get("action") == "ask_user"
