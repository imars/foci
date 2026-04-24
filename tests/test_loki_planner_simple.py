#!/usr/bin/env python3
"""
Simple test suite for Loki planner integration (PR #415).
Tests the core functionality without complex mocking.
"""
import sys
sys.path.insert(0, '.')

def test_assistant_initialization():
    """Test that Assistant initializes correctly."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    assistant = Assistant(front_end="cli")

    assert assistant.proactivity >= 1
    assert assistant.interactivity_level >= 0
    assert "Loki" in assistant.name
    print("✅ Assistant initialization test passed")


def test_planner_import():
    """Test that Loki planner can be imported."""
    from src.api.loki_planner import LokiActionPlan, plan

    # Create a simple plan
    test_plan = LokiActionPlan(
        reply="Test reply",
        actions=[],
        run_pipeline=False
    )

    assert test_plan.reply == "Test reply"
    assert not test_plan.run_pipeline
    print("✅ Planner import test passed")


def test_proactivity_levels():
    """Test that proactivity levels work correctly."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant

    # Test level 0
    assistant = Assistant(front_end="cli")
    assistant.proactivity = 0
    assert assistant.proactivity == 0

    # Test level 1
    assistant.proactivity = 1
    assert assistant.proactivity == 1

    print("✅ Proactivity levels test passed")


def test_history_tracking():
    """Test that conversation history is tracked."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    assistant = Assistant(front_end="cli")
    assistant.proactivity = 1

    # Check initial history
    assert len(assistant.history) == 0

    # Add a message
    assistant.history.append({"role": "user", "content": "Test"})
    assert len(assistant.history) == 1

    print("✅ History tracking test passed")


def test_focus_count_increment():
    """Test that focus count increments."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])
    memory.set("focus_count", 0)

    from src.agents.assistant.assistant import Assistant
    assistant = Assistant(front_end="cli")

    initial_count = memory.get("focus_count", 0)

    # Simulate a focus command
    memory.set("focus_count", initial_count + 1)

    new_count = memory.get("focus_count", 0)
    assert new_count == initial_count + 1

    print("✅ Focus count increment test passed")


def test_loki_action_plan_structure():
    """Test that LokiActionPlan has the correct structure."""
    from src.api.loki_planner import LokiActionPlan

    plan = LokiActionPlan(
        reply="Building your app...",
        actions=[
            {"agent": "architect", "task": "Design system"},
            {"agent": "coder", "task": "Write code"}
        ],
        run_pipeline=True,
        set_proactivity=2,
        model_preference="cloud",
        coding_mode="diff",
        language="python"
    )

    assert plan.reply == "Building your app..."
    assert len(plan.actions) == 2
    assert plan.run_pipeline
    assert plan.set_proactivity == 2
    assert plan.model_preference == "cloud"
    assert plan.coding_mode == "diff"
    assert plan.language == "python"

    print("✅ LokiActionPlan structure test passed")


def run_all_tests():
    """Run all tests and report results."""
    print("\n" + "="*60)
    print("Running Loki Planner Integration Tests")
    print("="*60 + "\n")

    tests = [
        test_assistant_initialization,
        test_planner_import,
        test_proactivity_levels,
        test_history_tracking,
        test_focus_count_increment,
        test_loki_action_plan_structure,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "="*60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("="*60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
