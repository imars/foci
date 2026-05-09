# scripts/test_chat_mode.py
"""
Manual test script for UnifiedOrchestrator chat mode

Usage:
    python scripts/test_chat_mode.py
"""
from src.orchestration.unified_orchestrator import get_orchestrator


def main():
    print("=== UnifiedOrchestrator Chat Mode Test ===\n")

    orch = get_orchestrator(mode="chat", proactivity_level=1)

    # Test 1: Simple greeting
    print("Test 1: Simple greeting")
    result = orch.run("Hello, Loki. How are you today?", {})
    print(f"Response: {result.get('response')}\n")

    # Test 2: Task that should trigger agent selection
    print("Test 2: Task requiring agent")
    result = orch.run("Can you help me write a Python function to calculate fibonacci?", {})
    print(f"Response: {result.get('response')}")
    print(f"Recommended Agent: {result.get('recommended_agent')}\n")

    # Test 3: Change proactivity level
    print("Test 3: Proactivity Level 0 (high interactivity)")
    orch.set_proactivity_level(0)
    result = orch.run("Build a full web application", {})
    print(f"Response: {result.get('response')}\n")

    print("=== Tests completed ===")


if __name__ == "__main__":
    main()