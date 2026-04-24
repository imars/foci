#!/usr/bin/env python3
"""
Integration tests for Assistant with async pipeline execution.
"""
import sys
import time
sys.path.insert(0, '.')

def test_assistant_async_initialization():
    """Test that Assistant initializes with async manager."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    assistant = Assistant(front_end="cli")

    assert hasattr(assistant, 'async_manager')
    assert hasattr(assistant, 'pending_tasks')
    assert assistant.async_manager is not None
    print("✅ Assistant async initialization test passed")


def test_async_status_commands():
    """Test async status commands."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    assistant = Assistant(front_end="cli")

    # Test !status command
    response = assistant.chat("!status")
    assert "No active or recent tasks" in response or "### Active/Recent Tasks:" in response

    # Test !tasks command
    response = assistant.chat("!tasks")
    assert "No active or recent tasks" in response or "### Active/Recent Tasks:" in response

    print("✅ Async status commands test passed")


def test_async_task_submission():
    """Test async task submission through chat."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    from src.agents.assistant.async_runtime import TaskStatus

    # Mock the async manager to avoid actual execution
    class MockAsyncManager:
        def __init__(self):
            self.tasks = {}

        def submit_task(self, user_input, action_plan, callback=None):
            task_id = "test-task-123"
            return task_id

        def get_task_status(self, task_id):
            if task_id == "test-task-123":
                from src.agents.assistant.async_runtime import AsyncTask
                return AsyncTask(
                    task_id=task_id,
                    user_input="Test task",
                    action_plan={},
                    status=TaskStatus.RUNNING,
                    progress=0.5
                )
            return None

        def list_tasks(self):
            return list(self.tasks.values())

        def cancel_task(self, task_id):
            return True

    assistant = Assistant(front_end="cli")
    assistant.async_manager = MockAsyncManager()

    # Mock the planner to return a plan that runs pipeline
    from src.api.loki_planner import LokiActionPlan
    from unittest.mock import patch

    mock_plan = patch("src.agents.assistant.assistant.plan")
    mock_plan.return_value = LokiActionPlan(
        reply="Launching pipeline...",
        actions=[{"agent": "architect", "task": "Design system"}],
        run_pipeline=True
    )

    with mock_plan:
        response = assistant.chat("Build me a website")

    # Should get immediate acknowledgment
    assert "Pipeline launched!" in response
    assert "Task ID:" in response
    assert "!status" in response

    print("✅ Async task submission test passed")


def test_async_task_status_checking():
    """Test checking status of async tasks."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    from src.agents.assistant.async_runtime import TaskStatus, AsyncTask

    # Create assistant with mock async manager
    class MockAsyncManager:
        def __init__(self):
            self.tasks = {
                "test-123": AsyncTask(
                    task_id="test-123",
                    user_input="Build website",
                    action_plan={},
                    status=TaskStatus.RUNNING,
                    progress=0.75,
                    created_at=time.time() - 10,
                    updated_at=time.time()
                )
            }

        def get_task_status(self, task_id):
            return self.tasks.get(task_id)

        def list_tasks(self):
            return list(self.tasks.values())

    assistant = Assistant(front_end="cli")
    assistant.async_manager = MockAsyncManager()

    # Check specific task status
    response = assistant.chat("!status test-123")
    assert "test-123" in response
    assert "RUNNING" in response
    assert "75%" in response

    print("✅ Async task status checking test passed")


def test_async_task_cancellation():
    """Test cancelling async tasks."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant

    # Create assistant with mock async manager
    class MockAsyncManager:
        def __init__(self):
            self.tasks = {}

        def cancel_task(self, task_id):
            return task_id == "test-456"

    assistant = Assistant(front_end="cli")
    assistant.async_manager = MockAsyncManager()

    # Test successful cancellation
    response = assistant.chat("!cancel test-456")
    assert "✅ Task test-456... cancelled successfully" in response

    # Test failed cancellation
    response = assistant.chat("!cancel nonexistent")
    assert "❌ Failed to cancel" in response

    print("✅ Async task cancellation test passed")


def test_async_error_handling():
    """Test error handling in async operations."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    from src.agents.assistant.async_runtime import TaskStatus, AsyncTask

    # Create assistant with mock async manager that simulates failure
    class MockAsyncManager:
        def __init__(self):
            self.tasks = {
                "failed-789": AsyncTask(
                    task_id="failed-789",
                    user_input="Build app",
                    action_plan={},
                    status=TaskStatus.FAILED,
                    error="Runtime error: Failed to execute",
                    created_at=time.time() - 5,
                    updated_at=time.time()
                )
            }

        def get_task_status(self, task_id):
            return self.tasks.get(task_id)

        def list_tasks(self):
            return list(self.tasks.values())

    assistant = Assistant(front_end="cli")
    assistant.async_manager = MockAsyncManager()

    # Check failed task status
    response = assistant.chat("!status failed-789")
    assert "FAILED" in response
    assert "Runtime error" in response

    print("✅ Async error handling test passed")


def test_async_with_planner_integration():
    """Test async functionality with Loki planner integration."""
    from src.memory.simple_memory import memory
    memory.set("messages", [])

    from src.agents.assistant.assistant import Assistant
    from src.api.loki_planner import LokiActionPlan
    from unittest.mock import patch

    # Mock async manager
    class MockAsyncManager:
        def __init__(self):
            self.tasks = {}

        def submit_task(self, user_input, action_plan, callback=None):
            task_id = "planner-test-001"
            return task_id

    assistant = Assistant(front_end="cli")
    assistant.async_manager = MockAsyncManager()
    assistant.proactivity = 1

    # Mock planner to return a plan that triggers pipeline
    mock_plan = patch("src.agents.assistant.assistant.plan")
    mock_plan.return_value = LokiActionPlan(
        reply="Starting your website build...",
        actions=[{"agent": "architect", "task": "Design website"}],
        run_pipeline=True
    )

    with mock_plan:
        response = assistant.chat("Can you build me a professional website?")

    # Should get async acknowledgment instead of blocking
    assert "Pipeline launched!" in response
    assert "Task ID:" in response
    assert "planner-test-001" in response

    print("✅ Async with planner integration test passed")


def run_all_tests():
    """Run all assistant async tests."""
    print("\n" + "="*60)
    print("Running Assistant Async Integration Tests")
    print("="*60 + "\n")

    tests = [
        test_assistant_async_initialization,
        test_async_status_commands,
        test_async_task_submission,
        test_async_task_status_checking,
        test_async_task_cancellation,
        test_async_error_handling,
        test_async_with_planner_integration,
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
