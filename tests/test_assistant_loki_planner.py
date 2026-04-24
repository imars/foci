#!/usr/bin/env python3
"""
Test suite for Assistant Loki planner integration (PR #415).

Tests proactivity level 1 ("gold mode") behavior:
- Intent detection via Loki planner
- Automatic pipeline execution for build requests
- Graceful fallback on planner errors
- CLI and web mode compatibility
"""
import json
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.agents.assistant.assistant import Assistant
from src.api.loki_planner import LokiActionPlan


@pytest.fixture
def mock_runtime():
    """Fixture for mock runtime."""
    with patch("src.agents.assistant.assistant.get_runtime") as mock:
        runtime = MagicMock()
        runtime.add_task.return_value = ("task_123", {"goal": "test"})
        runtime.run.return_value = {
            "success": True,
            "output_file": "/tmp/test_output.py",
            "generated_manifest": {"codename": "test_app"}
        }
        mock.return_value = runtime
        yield runtime


@pytest.fixture
def mock_llm_provider():
    """Fixture for mock LLM provider."""
    with patch("src.agents.assistant.assistant.get_hybrid_router") as mock:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "Test reply"
        mock_llm.invoke.return_value.content.strip.return_value = "Test reply"

        mock_provider = MagicMock()
        mock_provider.get_llm.return_value = mock_llm

        mock.return_value = mock_provider
        yield mock_provider


@pytest.fixture
def assistant(mock_runtime, mock_llm_provider):
    """Fixture for Assistant instance with proactivity level 1."""
    # Reset memory between tests by setting empty messages
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    assistant = Assistant(front_end="cli")
    assistant.proactivity = 1  # Set to gold mode
    return assistant


def test_assistant_initialization():
    """Test that Assistant initializes correctly with planner integration."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    assistant = Assistant(front_end="cli")
    assert assistant.proactivity >= 1
    assert assistant.interactivity_level >= 0
    assert "Loki" in assistant.name
    print("✅ Assistant initialization test passed")


def test_explicit_focus_command(assistant, mock_runtime):
    """Test that explicit !focus commands still work."""
    user_input = "!focus Build a task manager app"

    response = assistant.chat(user_input)

    # Verify pipeline was executed
    mock_runtime.add_task.assert_called_once()
    mock_runtime.run.assert_called_once()

    assert response is not None
    assert len(response) > 0
    print("✅ Explicit focus command test passed")


def test_planner_integration_on_proactivity_1(assistant, mock_llm_provider):
    """Test that Loki planner is called at proactivity level 1."""
    # Mock the plan function to return a simple action plan
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(
        reply="I'll help with that!",
        actions=[],
        run_pipeline=False
    )

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Can you help me build a website?"
        response = assistant.chat(user_input)

    # Verify planner was called
    mock_plan.assert_called_once()

    # Verify response came from planner
    assert response == "I'll help with that!"
    print("✅ Planner integration test passed")


def test_pipeline_triggered_for_build_request(assistant, mock_llm_provider, mock_runtime):
    """Test that pipeline is triggered for build requests."""
    # Mock the plan function to return a plan that runs pipeline
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(
        reply="Starting pipeline for your website...",
        actions=[{"agent": "architect", "task": "Design website"}],
        run_pipeline=True
    )

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Build me a website"
        response = assistant.chat(user_input)

    # Verify planner was called
    mock_plan.assert_called_once()

    # Verify pipeline was launched
    mock_runtime.add_task.assert_called_once()

    # Verify response came from planner
    assert "Starting pipeline" in response
    print("✅ Pipeline trigger test passed")


def test_simple_chat_no_pipeline(assistant, mock_llm_provider):
    """Test that simple chat doesn't trigger pipeline."""
    # Mock the plan function to return a simple chat response
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(
        reply="Hello! How are you today?",
        actions=[],
        run_pipeline=False
    )

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Hi Loki, how are you?"
        response = assistant.chat(user_input)

    # Verify planner was called
    mock_plan.assert_called_once()

    # Verify response came from planner
    assert response == "Hello! How are you today?"
    print("✅ Simple chat test passed")


def test_planner_error_fallback(assistant, mock_llm_provider):
    """Test that planner errors fall back to simple conversation."""
    # Mock the plan function to raise an exception
    mock_plan = MagicMock()
    mock_plan.side_effect = Exception("Planner error")

    # Mock _generate_loki_reply to return a fallback response
    mock_llm_provider.get_llm.return_value.invoke.return_value.content = "Fallback reply"

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Test input"
        response = assistant.chat(user_input)

    # Verify planner was called and failed
    mock_plan.assert_called_once()

    # Verify fallback was used
    assert response == "Fallback reply"
    print("✅ Planner error fallback test passed")


def test_proactivity_level_0_no_planner(assistant, mock_llm_provider):
    """Test that proactivity level 0 doesn't use planner."""
    assistant.proactivity = 0

    # Mock the plan function
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(reply="Should not see this")

    # Mock _generate_loki_reply
    mock_llm_provider.get_llm.return_value.invoke.return_value.content = "Simple reply"

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Test input"
        response = assistant.chat(user_input)

    # Verify planner was NOT called at level 0
    mock_plan.assert_not_called()

    # Verify simple reply was used
    assert response == "Simple reply"
    print("✅ Proactivity level 0 test passed")


def test_history_passed_to_planner(assistant, mock_llm_provider):
    """Test that conversation history is passed to planner."""
    # Add some history
    assistant.chat("First message")
    assistant.chat("Second message")

    # Mock the plan function
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(reply="Response", run_pipeline=False)

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "Third message"
        response = assistant.chat(user_input)

    # Verify planner was called with history
    mock_plan.assert_called_once()
    call_args = mock_plan.call_args

    # Check that conversation_history was passed
    assert "conversation_history" in call_args.kwargs
    history = call_args.kwargs["conversation_history"]
    assert len(history) > 0
    print("✅ History passing test passed")


def test_confirmation_keywords_trigger_pipeline(assistant, mock_llm_provider, mock_runtime):
    """Test that confirmation keywords trigger pending topics."""
    # Set a pending topic
    assistant._pending_topic = "Build a task manager"

    # Mock the plan function
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(
        reply="Starting the task manager...",
        run_pipeline=True
    )

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        user_input = "yes"
        response = assistant.chat(user_input)

    # Verify pipeline was triggered
    mock_runtime.add_task.assert_called_once()
    assert assistant._pending_topic is None  # Should be cleared
    print("✅ Confirmation keyword test passed")


def test_status_command(assistant, mock_llm_provider):
    """Test that status command works correctly."""
    mock_llm_provider.get_llm.return_value.invoke.return_value.content = "Status: OK"

    response = assistant.chat("!status")

    assert "Status:" in response
    print("✅ Status command test passed")


def test_memory_persistence(assistant):
    """Test that conversation turns are persisted to memory."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    # Mock planner to avoid pipeline execution
    mock_plan = MagicMock()
    mock_plan.return_value = LokiActionPlan(reply="Test reply", run_pipeline=False)

    with patch("src.agents.assistant.assistant.plan", mock_plan):
        assistant.chat("First message")
        assistant.chat("Second message")

    # Verify messages were stored in memory
    messages = memory.get("messages", [])
    assert len(messages) >= 2
    assert messages[-1]["role"] == "assistant"
    print("✅ Memory persistence test passed")


def run_all_tests():
    """Run all tests and report results."""
    print("\n" + "="*60)
    print("Running Loki Planner Integration Tests")
    print("="*60 + "\n")

    tests = [
        test_assistant_initialization,
        test_explicit_focus_command,
        test_planner_integration_on_proactivity_1,
        test_pipeline_triggered_for_build_request,
        test_simple_chat_no_pipeline,
        test_planner_error_fallback,
        test_proactivity_level_0_no_planner,
        test_history_passed_to_planner,
        test_confirmation_keywords_trigger_pipeline,
        test_status_command,
        test_memory_persistence,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ {test.__name__} FAILED: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("="*60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
