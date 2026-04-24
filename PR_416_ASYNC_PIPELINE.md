# PR #416: feat(assistant): async pipeline execution for better UX

## 🎯 Objective

Enhance the Loki planner integration (PR #415) with **asynchronous pipeline execution** to improve user experience. This will allow users to continue interacting with the assistant while long-running tasks execute in the background.

## 📋 Background

PR #415 successfully implemented proactivity level 1 with automatic intent detection and pipeline triggering. However, the current implementation runs pipelines synchronously, which can block the assistant for extended periods (30-60+ seconds for complex tasks), creating a poor user experience.

## 🚀 Proposed Solution

### Async Pipeline Execution Architecture

```mermaid
graph TD
    A[User Request] --> B[Intent Detection]
    B --> C{Pipeline Needed?}
    C -->|No| D[Immediate Response]
    C -->|Yes| E[Launch Async Pipeline]
    E --> F[Immediate Acknowledgment]
    E --> G[Background Execution]
    G --> H[Status Updates]
    G --> I[Completion Notification]
```

### Key Components

1. **Async Task Queue**: Background execution of pipeline tasks
2. **Status Tracking**: Real-time progress monitoring
3. **User Notifications**: Completion alerts and results
4. **Interactive Continuation**: User can keep chatting while tasks run

## 🔧 Implementation Plan

### Phase 1: Async Infrastructure (Core)
- **File**: `src/agents/assistant/async_runtime.py` (NEW)
- **Changes**:
  - Create `AsyncTaskManager` class
  - Implement task queue with threading/asyncio
  - Add status tracking and progress monitoring
  - Build completion callback system

### Phase 2: Assistant Integration
- **File**: `src/agents/assistant/assistant.py`
- **Changes**:
  - Modify `_launch_pipeline_from_plan()` to use async execution
  - Add task status tracking to Assistant class
  - Implement user notification system
  - Add methods for status checking

### Phase 3: FastAPI Backend Integration
- **File**: `src/api/server.py` (FastAPI endpoints)
- **Changes**:
  - Add async task status endpoint (`GET /tasks/{task_id}`)
  - Add task listing endpoint (`GET /tasks`)
  - Implement SSE (Server-Sent Events) for real-time updates
  - Add task completion webhook notifications

### Phase 4: Svelte UI Integration
- **File**: `ui/src/lib/stores.js` (Svelte stores)
- **Changes**:
  - Add task status store for reactive updates
  - Implement task monitoring component
  - Add notification system for task completion
  - Create task status display in UI

### Phase 5: CLI Integration
- **File**: `src/agents/assistant/assistant.py` (CLI methods)
- **Changes**:
  - Add CLI status commands (`!status`, `!tasks`)
  - Implement non-blocking CLI interaction
  - Add task completion callbacks for CLI

## 📝 Detailed Changes

### 1. New File: `src/agents/assistant/async_runtime.py`

```python
import asyncio
import threading
import uuid
from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum

class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class AsyncTask:
    task_id: str
    user_input: str
    action_plan: Any
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict] = None
    error: Optional[str] = None
    progress: float = 0.0
    created_at: float = time.time()
    updated_at: float = time.time()

class AsyncTaskManager:
    def __init__(self):
        self.tasks: Dict[str, AsyncTask] = {}
        self.lock = threading.Lock()
        self.runtime = get_runtime(mode="pa")

    def submit_task(self, user_input: str, action_plan: Any) -> str:
        """Submit a new async task and return task_id."""
        task_id = str(uuid.uuid4())
        task = AsyncTask(
            task_id=task_id,
            user_input=user_input,
            action_plan=action_plan
        )
        
        with self.lock:
            self.tasks[task_id] = task
        
        # Start async execution
        threading.Thread(
            target=self._execute_task,
            args=(task_id,),
            daemon=True
        ).start()
        
        return task_id

    def _execute_task(self, task_id: str):
        """Execute task in background thread."""
        try:
            with self.lock:
                task = self.tasks[task_id]
                task.status = TaskStatus.RUNNING
                task.updated_at = time.time()
            
            # Execute pipeline
            task_id, init_state = self.runtime.add_task(task.user_input)
            result = self.runtime.run(init_state, max_steps=50)
            
            with self.lock:
                task.result = result
                task.status = TaskStatus.COMPLETED
                task.progress = 1.0
                task.updated_at = time.time()
                
        except Exception as e:
            with self.lock:
                task.error = str(e)
                task.status = TaskStatus.FAILED
                task.updated_at = time.time()

    def get_task_status(self, task_id: str) -> Optional[AsyncTask]:
        """Get current status of a task."""
        with self.lock:
            return self.tasks.get(task_id)

    def list_tasks(self) -> List[AsyncTask]:
        """List all tasks."""
        with self.lock:
            return list(self.tasks.values())

    def register_callback(self, task_id: str, callback: Callable):
        """Register callback for task completion."""
        # Implementation to call callback when task completes
        pass
```

### 2. Modified: `src/agents/assistant/assistant.py`

```python
# Add to __init__:
self.async_manager = AsyncTaskManager()
self.pending_tasks = {}

# Modify _launch_pipeline_from_plan:
def _launch_pipeline_from_plan(self, action_plan, user_input):
    """Launch pipeline asynchronously and return immediate response."""
    # Submit async task
    task_id = self.async_manager.submit_task(user_input, action_plan)
    
    # Store task reference
    self.pending_tasks[task_id] = {
        'user_input': user_input,
        'submitted_at': time.time()
    }
    
    # Return immediate acknowledgment
    return f"🚀 Pipeline launched! Task ID: {task_id[:8]}... " \
           f"I'll notify you when it's complete. " \
           f"You can continue chatting or check status with `!status`."

# Add new method for status checking:
def check_task_status(self, task_id: str = None) -> str:
    """Check status of async tasks."""
    if task_id:
        task = self.async_manager.get_task_status(task_id)
        if not task:
            return f"Task {task_id} not found."
        
        status_emoji = {
            TaskStatus.PENDING: "⏳",
            TaskStatus.RUNNING: "🔄",
            TaskStatus.COMPLETED: "✅",
            TaskStatus.FAILED: "❌"
        }
        
        emoji = status_emoji.get(task.status, "⚠️")
        progress = int(task.progress * 100) if task.progress else 0
        
        if task.status == TaskStatus.COMPLETED:
            filename = task.result.get('generated_manifest', {}).get('codename', 'output')
            preview = task.result.get('output_file', 'unknown')
            return f"{emoji} Task {task_id[:8]}... COMPLETED ({progress}%)\n" \
                   f"📄 Result: {filename}\n" \
                   f"👁️ Preview: {preview}"
        elif task.status == TaskStatus.FAILED:
            return f"{emoji} Task {task_id[:8]}... FAILED\n" \
                   f"💥 Error: {task.error}"
        else:
            duration = int(time.time() - task.created_at)
            return f"{emoji} Task {task_id[:8]}... {task.status.value.upper()} " \
                   f"({progress}%) - Running for {duration}s"
    else:
        # List all tasks
        tasks = self.async_manager.list_tasks()
        if not tasks:
            return "No active or recent tasks."
        
        status_lines = ["### Active/Recent Tasks:"]
        for task in sorted(tasks, key=lambda t: t.updated_at, reverse=True):
            status_emoji = {
                TaskStatus.PENDING: "⏳",
                TaskStatus.RUNNING: "🔄", 
                TaskStatus.COMPLETED: "✅",
                TaskStatus.FAILED: "❌"
            }
            emoji = status_emoji.get(task.status, "⚠️")
            status_lines.append(
                f"{emoji} {task.task_id[:8]}... {task.status.value.upper()} " \
                f"- {task.user_input[:50]}..."
            )
        return "\n".join(status_lines)
```

### 3. FastAPI Backend Integration

```python
# Add to src/api/server.py

@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Get status of a specific async task."""
    runtime = get_runtime(mode="pa")
    task = runtime.async_manager.get_task_status(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return {
        "task_id": task.task_id,
        "status": task.status.value,
        "progress": task.progress,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
        "user_input": task.user_input,
        "result": task.result,
        "error": task.error
    }

@app.get("/tasks")
async def list_tasks():
    """List all async tasks."""
    runtime = get_runtime(mode="pa")
    tasks = runtime.async_manager.list_tasks()
    
    return [{
        "task_id": task.task_id,
        "status": task.status.value,
        "progress": task.progress,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
        "user_input": task.user_input[:100] + "..." if len(task.user_input) > 100 else task.user_input
    } for task in tasks]

@app.get("/tasks/sse")
async def task_updates_sse(request: Request):
    """Server-Sent Events endpoint for real-time task updates."""
    runtime = get_runtime(mode="pa")
    
    async def event_stream():
        last_id = 0
        while True:
            # Check for new updates
            tasks = runtime.async_manager.list_tasks()
            current_id = hash(frozenset(task.task_id for task in tasks))
            
            if current_id != last_id:
                yield {
                    "data": json.dumps([{
                        "task_id": task.task_id,
                        "status": task.status.value,
                        "progress": task.progress
                    } for task in tasks])
                }
                last_id = current_id
            
            await asyncio.sleep(1)
            
            # Check if client disconnected
            if await request.is_disconnected():
                break
    
    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

### 4. Svelte UI Integration

```javascript
// ui/src/lib/stores.js
import { writable } from 'svelte/store';

// Task status store
export const tasks = writable([]);

// Initialize task monitoring
export function initTaskMonitoring() {
    // Connect to SSE endpoint
    const eventSource = new EventSource('/api/tasks/sse');
    
    eventSource.onmessage = (event) => {
        const taskData = JSON.parse(event.data);
        tasks.set(taskData);
    };
    
    eventSource.onerror = () => {
        console.error('SSE connection failed, retrying...');
        setTimeout(initTaskMonitoring, 5000);
    };
    
    // Initial load
    fetch('/api/tasks')
        .then(res => res.json())
        .then(data => tasks.set(data));
}

// Task status display component
// ui/src/components/TaskMonitor.svelte
<script>
  import { tasks } from '$lib/stores';
  import { onMount } from 'svelte';
  
  let isOpen = false;
  
  onMount(() => {
    initTaskMonitoring();
  });
</script>

<div class="fixed bottom-4 right-4 z-50">
  <button
    on:click={() => isOpen = !isOpen}
    class="bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-full shadow-lg flex items-center gap-2"
  >
    <svg class="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
      <path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path>
    </svg>
    <span>{$tasks.filter(t => t.status === 'RUNNING').length} Running</span>
  </button>
  
  {#if isOpen}
    <div class="absolute bottom-16 right-0 w-80 bg-white rounded-lg shadow-xl p-4 border">
      <h3 class="font-bold text-lg mb-2">Background Tasks</h3>
      
      {#if $tasks.length === 0}
        <p class="text-gray-500">No active tasks</p>
      {:else}
        <div class="space-y-3 max-h-60 overflow-y-auto">
          {#each $tasks as task (task.task_id)}
            <div class="border rounded-lg p-3">
              <div class="flex justify-between items-start">
                <div>
                  <p class="font-medium truncate">{task.user_input}</p>
                  <p class="text-sm text-gray-500">
                    {task.task_id.slice(0, 8)}... • {task.status}
                  </p>
                </div>
                <span class="text-xl">
                  {#if task.status === 'PENDING'}⏳
                  {:else if task.status === 'RUNNING'}🔄
                  {:else if task.status === 'COMPLETED'}✅
                  {:else}❌
                  {/if}
                </span>
              </div>
              <div class="w-full bg-gray-200 rounded-full h-2 mt-2">
                <div
                  class="bg-blue-600 h-2 rounded-full"
                  style={`width: ${task.progress * 100}%`}
                ></div>
              </div>
            </div>
          {/each}
        </div>
      {/if}
    </div>
  {/if}
</div>

<style>
  .task-monitor {
    transition: all 0.2s ease;
  }
</style>
```

## ✅ Benefits

### User Experience Improvements
1. **No More Blocking**: Users can continue chatting while tasks run
2. **Real-time Feedback**: Immediate acknowledgment of task submission
3. **Progress Visibility**: Clear status updates for running tasks
4. **Multi-tasking**: Multiple pipelines can run concurrently
5. **Better Resource Utilization**: Background execution doesn't block UI

### Technical Improvements
1. **Scalability**: Multiple concurrent tasks supported via FastAPI
2. **Resilience**: Task isolation prevents one failure from affecting others
3. **Observability**: Clear task tracking via FastAPI endpoints
4. **Real-time Updates**: SSE (Server-Sent Events) for live progress
5. **Modern UI**: Svelte-based reactive task monitoring
6. **Extensibility**: Framework for future async operations

## 📊 Metrics

- **Estimated Complexity**: Medium (3-5 days implementation)
- **Lines of Code**: ~300-400 new lines
- **Files Changed**: 2-3 files
- **Risk Level**: Low (backward compatible, feature addition)
- **User Impact**: High (significant UX improvement)

## 🔍 Testing Plan

### Unit Tests
- Test async task submission and tracking
- Test status monitoring and updates
- Test error handling and recovery
- Test callback system

### Integration Tests
- Test CLI mode with async execution
- Test web mode with async execution
- Test multiple concurrent tasks
- Test task status display updates

### Manual Testing
- Verify non-blocking behavior in both CLI and web
- Test task status checking commands
- Verify error handling works correctly
- Test completion notifications

## 🎯 Future Enhancements

1. **Task Prioritization**: Allow users to prioritize certain tasks
2. **Task Cancellation**: Ability to cancel running tasks
3. **Progress Streaming**: Real-time progress updates
4. **Task History**: Persistent task history across sessions
5. **Resource Limits**: Configurable concurrency limits

## 📝 Next Steps

1. Create PR #416 with async infrastructure
2. Implement core async task manager
3. Integrate with assistant class
4. Add UI components for status display
5. Comprehensive testing
6. User testing and feedback

---
*Proposal for PR #416 - Follow-up to PR #415* 🚀
