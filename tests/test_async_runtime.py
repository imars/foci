#!/usr/bin/env python3
"""
Test suite for AsyncTaskManager and async pipeline execution.
"""
import sys
import time
import threading
sys.path.insert(0, '.')

def test_async_task_manager_initialization():
    """Test that AsyncTaskManager initializes correctly."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus

    manager = AsyncTaskManager()
    manager.initialize()

    assert manager._initialized is True
    assert manager.tasks == {}
    print("✅ AsyncTaskManager initialization test passed")


def test_task_status_enum():
    """Test that TaskStatus enum has correct values."""
    from src.agents.assistant.async_runtime import TaskStatus

    assert TaskStatus.PENDING.value == "pending"
    assert TaskStatus.RUNNING.value == "running"
    assert TaskStatus.COMPLETED.value == "completed"
    assert TaskStatus.FAILED.value == "failed"
    print("✅ TaskStatus enum test passed")


def test_task_submission_and_tracking():
    """Test task submission and tracking."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus

    manager = AsyncTaskManager()
    manager.initialize()

    # Mock the runtime to avoid actual execution
    manager._runtime = None

    # Submit a task
    task_id = manager.submit_task(
        user_input="Test task",
        action_plan={"test": "plan"}
    )

    assert task_id is not None
    assert len(task_id) > 0

    # Check task is tracked
    tasks = manager.list_tasks()
    assert len(tasks) == 1
    assert tasks[0].task_id == task_id
    assert tasks[0].status == TaskStatus.FAILED  # Failed because runtime is None
    print("✅ Task submission and tracking test passed")


def test_task_status_retrieval():
    """Test retrieving task status."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus, AsyncTask

    manager = AsyncTaskManager()
    manager.initialize()

    # Add a test task directly
    test_task = AsyncTask(
        task_id="test-123",
        user_input="Test input",
        action_plan={},
        status=TaskStatus.RUNNING,
        progress=0.5
    )

    with manager.lock:
        manager.tasks["test-123"] = test_task

    # Retrieve the task
    retrieved = manager.get_task_status("test-123")
    assert retrieved is not None
    assert retrieved.task_id == "test-123"
    assert retrieved.status == TaskStatus.RUNNING
    assert retrieved.progress == 0.5
    print("✅ Task status retrieval test passed")


def test_task_cancellation():
    """Test task cancellation."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus, AsyncTask

    manager = AsyncTaskManager()
    manager.initialize()

    # Add a running task
    test_task = AsyncTask(
        task_id="cancel-test",
        user_input="Test input",
        action_plan={},
        status=TaskStatus.RUNNING
    )

    with manager.lock:
        manager.tasks["cancel-test"] = test_task

    # Cancel the task
    success = manager.cancel_task("cancel-test")
    assert success is True

    # Check task status
    cancelled_task = manager.get_task_status("cancel-test")
    assert cancelled_task.status == TaskStatus.FAILED
    assert "cancelled" in cancelled_task.error.lower()
    print("✅ Task cancellation test passed")


def test_task_cleanup():
    """Test cleanup of completed tasks."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus, AsyncTask

    manager = AsyncTaskManager()
    manager.initialize()

    # Add old completed tasks
    old_time = time.time() - 7200  # 2 hours ago
    old_task = AsyncTask(
        task_id="old-task",
        user_input="Old task",
        action_plan={},
        status=TaskStatus.COMPLETED,
        updated_at=old_time
    )

    # Add recent completed task
    recent_task = AsyncTask(
        task_id="recent-task",
        user_input="Recent task",
        action_plan={},
        status=TaskStatus.COMPLETED,
        updated_at=time.time()
    )

    with manager.lock:
        manager.tasks["old-task"] = old_task
        manager.tasks["recent-task"] = recent_task

    # Cleanup old tasks
    cleaned = manager.cleanup_completed_tasks(max_age=3600)  # 1 hour
    assert cleaned == 1  # Only old task should be cleaned
    assert "old-task" not in manager.tasks
    assert "recent-task" in manager.tasks
    print("✅ Task cleanup test passed")


def test_callback_registration():
    """Test callback registration."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus, AsyncTask

    manager = AsyncTaskManager()
    manager.initialize()

    # Add a task
    test_task = AsyncTask(
        task_id="callback-test",
        user_input="Test input",
        action_plan={},
        status=TaskStatus.RUNNING
    )

    with manager.lock:
        manager.tasks["callback-test"] = test_task

    # Register callback
    callback_called = False
    def test_callback(task):
        nonlocal callback_called
        callback_called = True

    success = manager.register_callback("callback-test", test_callback)
    assert success is True
    assert test_task.callback is not None
    print("✅ Callback registration test passed")


def test_global_instance():
    """Test global task manager instance."""
    from src.agents.assistant.async_runtime import get_async_task_manager, AsyncTaskManager

    manager1 = get_async_task_manager()
    manager2 = get_async_task_manager()

    assert manager1 is manager2
    assert isinstance(manager1, AsyncTaskManager)
    print("✅ Global instance test passed")


def test_thread_safety():
    """Test thread safety of task operations."""
    from src.agents.assistant.async_runtime import AsyncTaskManager, TaskStatus

    manager = AsyncTaskManager()
    manager.initialize()
    manager._runtime = None  # Disable actual execution

    errors = []

    def submit_tasks():
        try:
            for i in range(10):
                task_id = manager.submit_task(
                    user_input=f"Task {i}",
                    action_plan={"index": i}
                )
                time.sleep(0.01)  # Small delay
        except Exception as e:
            errors.append(e)

    # Run multiple threads
    threads = [threading.Thread(target=submit_tasks) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(errors) == 0
    tasks = manager.list_tasks()
    assert len(tasks) == 30  # 3 threads * 10 tasks each
    print("✅ Thread safety test passed")


def run_all_tests():
    """Run all async runtime tests."""
    print("\n" + "="*60)
    print("Running Async Runtime Tests")
    print("="*60 + "\n")

    tests = [
        test_async_task_manager_initialization,
        test_task_status_enum,
        test_task_submission_and_tracking,
        test_task_status_retrieval,
        test_task_cancellation,
        test_task_cleanup,
        test_callback_registration,
        test_global_instance,
        test_thread_safety,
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
