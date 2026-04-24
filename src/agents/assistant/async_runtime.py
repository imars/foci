#!/usr/bin/env python3
"""
Async Task Manager for background pipeline execution.

This module provides asynchronous task execution capabilities for the Assistant,
allowing users to continue interacting while long-running tasks execute in the background.
"""
import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional, Callable, List
import traceback
import time
import uuid
import threading


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AsyncTask:
    """Represents an asynchronous task."""
    task_id: str
    user_input: str
    action_plan: Any
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict] = None
    error: Optional[str] = None
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    callback: Optional[Callable] = None


class AsyncTaskManager:
    """Manages asynchronous task execution."""

    def __init__(self):
        self.tasks: Dict[str, AsyncTask] = {}
        self.lock = threading.RLock()
        self._runtime = None
        self._initialized = False

    def initialize(self):
        """Initialize the task manager with runtime."""
        if self._initialized:
            return

        try:
            from src.runtime.pa_runtime import PARuntime
            self._runtime = PARuntime()
            self._initialized = True
        except Exception as e:
            print(f"⚠️  [AsyncTaskManager] Failed to initialize runtime: {e}")
            self._runtime = None

    def submit_task(self, user_input: str, action_plan: Any,
                   callback: Optional[Callable] = None) -> str:
        """Submit a new async task and return task_id."""
        if not self._initialized:
            self.initialize()

        if not self._runtime:
            raise RuntimeError("Runtime not available")

        task_id = str(uuid.uuid4())

        with self.lock:
            task = AsyncTask(
                task_id=task_id,
                user_input=user_input,
                action_plan=action_plan,
                callback=callback
            )
            self.tasks[task_id] = task

        # Start async execution
        thread = threading.Thread(
            target=self._execute_task,
            args=(task_id,),
            daemon=True,
            name=f"AsyncTask-{task_id[:8]}"
        )
        thread.start()

        return task_id

    def _execute_task(self, task_id: str):
        """Execute task in background thread."""
        if not self._runtime:
            with self.lock:
                if task_id in self.tasks:
                    self.tasks[task_id].status = TaskStatus.FAILED
                    self.tasks[task_id].error = "Runtime not available"
                    self.tasks[task_id].updated_at = time.time()
            return

        try:
            with self.lock:
                if task_id not in self.tasks:
                    return
                task = self.tasks[task_id]
                task.status = TaskStatus.RUNNING
                task.updated_at = time.time()

            # Execute pipeline
            print(f"🚀 [AsyncTaskManager] Starting task {task_id[:8]}...")

            # Prepare initial state from action plan
            initial_state = {
                "messages": [{"role": "user", "content": task.user_input}],
                "task_slug": f"async-{task_id[:8]}",
                "focus_manifest": task.action_plan.get("focus_manifest", {}),
                "user_query": task.user_input,
                "proactivity": 1
            }

            # Add task to runtime
            try:
                task_id_runtime, init_state = self._runtime.add_task(
                    task.user_input,
                    initial_state=initial_state
                )
                print(f"✅ [AsyncTaskManager] Task {task_id[:8]} added to runtime")
            except Exception as e:
                error_msg = f"Failed to add task to runtime: {str(e)}"
                print(f"❌ [AsyncTaskManager] {error_msg}")
                with self.lock:
                    if task_id in self.tasks:
                        task = self.tasks[task_id]
                        task.status = TaskStatus.FAILED
                        task.error = error_msg
                        task.updated_at = time.time()
                        if task.callback:
                            task.callback(task)
                return

            # Run the task
            try:
                result = self._runtime.run(init_state, max_steps=50)

                with self.lock:
                    if task_id in self.tasks:
                        task = self.tasks[task_id]
                        task.result = result
                        task.status = TaskStatus.COMPLETED
                        task.progress = 1.0
                        task.updated_at = time.time()
                        print(f"✅ [AsyncTaskManager] Task {task_id[:8]} completed successfully")

                        if task.callback:
                            task.callback(task)
            except Exception as e:
                error_msg = f"Task execution failed: {str(e)}\n\n{traceback.format_exc()}"
                print(f"❌ [AsyncTaskManager] Task {task_id[:8]} failed: {error_msg}")
                with self.lock:
                    if task_id in self.tasks:
                        task = self.tasks[task_id]
                        task.status = TaskStatus.FAILED
                        task.error = error_msg
                        task.updated_at = time.time()
                        if task.callback:
                            task.callback(task)
        except Exception as e:
            # Catch any other exceptions in the outer try block
            error_msg = f"Unexpected error in task execution: {str(e)}\n\n{traceback.format_exc()}"
            print(f"❌ [AsyncTaskManager] Unexpected error in task {task_id[:8]}: {error_msg}")
            with self.lock:
                if task_id in self.tasks:
                    task = self.tasks[task_id]
                    task.status = TaskStatus.FAILED
                    task.error = error_msg
                    task.updated_at = time.time()
                    if task.callback:
                        task.callback(task)

    def get_task_status(self, task_id: str) -> Optional[AsyncTask]:
        """Get current status of a task."""
        with self.lock:
            return self.tasks.get(task_id)

    def list_tasks(self) -> List[AsyncTask]:
        """List all tasks."""
        with self.lock:
            return list(self.tasks.values())

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task."""
        with self.lock:
            if task_id in self.tasks:
                task = self.tasks[task_id]
                if task.status in [TaskStatus.PENDING, TaskStatus.RUNNING]:
                    task.status = TaskStatus.FAILED
                    task.error = "Task cancelled by user"
                    task.updated_at = time.time()
                    return True
        return False

    def cleanup_completed_tasks(self, max_age: int = 3600):
        """Clean up old completed tasks."""
        now = time.time()
        with self.lock:
            completed_task_ids = [
                task_id for task_id, task in self.tasks.items()
                if task.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]
                and (now - task.updated_at) > max_age
            ]

            for task_id in completed_task_ids:
                del self.tasks[task_id]

        return len(completed_task_ids)

    def register_callback(self, task_id: str, callback: Callable):
        """Register callback for task completion."""
        with self.lock:
            if task_id in self.tasks:
                self.tasks[task_id].callback = callback
                return True
        return False


# Global instance
task_manager = AsyncTaskManager()


def get_async_task_manager() -> AsyncTaskManager:
    """Get the global async task manager instance."""
    if not task_manager._initialized:
        task_manager.initialize()
    return task_manager
