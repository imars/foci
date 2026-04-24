#!/usr/bin/env python3
"""
Integration test suite for Loki planner (PR #415).
Tests actual planner behavior with real inputs.
"""
import sys
sys.path.insert(0, '.')

def get_llm():
    """Get LLM instance for testing."""
    from src.runtime.llm_provider import get_llm
    return get_llm(remote=True)


def test_planner_with_simple_input():
    """Test planner with a simple user input."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    # Test with a simple greeting
    result = plan(
        user_prompt="Hello, how are you?",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ Simple input test passed")


def test_planner_with_build_request():
    """Test planner with a build request."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    # Test with a build request
    result = plan(
        user_prompt="Can you build me a task manager app?",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ Build request test passed")


def test_planner_with_history():
    """Test planner with conversation history."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    history = [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello! How can I help?"}
    ]

    result = plan(
        user_prompt="I need help with a project",
        conversation_history=history,
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ History test passed")


def test_planner_proactivity_levels():
    """Test planner behavior at different proactivity levels."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    # Test level 0 (should still work but be more conservative)
    result_level_0 = plan(
        user_prompt="Build me an app",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=0,
        llm=llm
    )

    # Test level 1 (gold mode)
    result_level_1 = plan(
        user_prompt="Build me an app",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result_level_0, LokiActionPlan)
    assert isinstance(result_level_1, LokiActionPlan)
    print("✅ Proactivity levels test passed")


def test_planner_action_structure():
    """Test that planner returns properly structured actions."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    result = plan(
        user_prompt="Create a website for my business",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.actions, list)
    # Actions list can be empty for simple replies
    print("✅ Action structure test passed")


def test_planner_with_technical_request():
    """Test planner with a technical request."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    result = plan(
        user_prompt="I need a Python script that processes CSV files",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ Technical request test passed")


def test_planner_with_ambiguous_request():
    """Test planner with an ambiguous request."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    result = plan(
        user_prompt="I'm not sure what I need",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ Ambiguous request test passed")


def test_planner_with_followup():
    """Test planner with a follow-up question."""
    from src.api.loki_planner import plan
    from src.api.loki_planner import LokiActionPlan

    llm = get_llm()

    history = [
        {"role": "user", "content": "Can you help me build an app?"},
        {"role": "assistant", "content": "Sure! What kind of app?"}
    ]

    result = plan(
        user_prompt="A task management app",
        conversation_history=history,
        notes=[],
        deferred=[],
        proactivity=1,
        llm=llm
    )

    assert isinstance(result, LokiActionPlan)
    assert isinstance(result.reply, str)
    assert len(result.reply) > 0
    print("✅ Follow-up test passed")


def run_all_tests():
    """Run all integration tests and report results."""
    print("\n" + "="*60)
    print("Running Loki Planner Integration Tests")
    print("="*60 + "\n")

    tests = [
        test_planner_with_simple_input,
        test_planner_with_build_request,
        test_planner_with_history,
        test_planner_proactivity_levels,
        test_planner_action_structure,
        test_planner_with_technical_request,
        test_planner_with_ambiguous_request,
        test_planner_with_followup,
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
