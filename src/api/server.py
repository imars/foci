"""Foci API server — FastAPI + SSE for pipeline streaming."""
# === stdlib 'types' un-shadowing guard (same as src/main.py) ===
import sys
import os

_script_dir = os.path.abspath(os.path.dirname(__file__))
_project_root = os.path.abspath(os.path.join(_script_dir, '..', '..'))

if 'types' in sys.modules:
    del sys.modules['types']
_orig_path = sys.path[:]
sys.path = [p for p in sys.path if p != os.path.join(_project_root, 'src')]
import types as _std_types
sys.modules['types'] = _std_types
sys.path = _orig_path
if _project_root not in sys.path or sys.path[0] != _project_root:
    sys.path = [p for p in sys.path if p != os.path.join(_project_root, 'src')]
    sys.path.insert(0, _project_root)
# === end guard ===

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.models import (
    TaskSubmission, TaskResponse, MessageBody,
    SessionCreate, SessionUpdate, SessionResponse, SessionDetail, SessionEventsBody,
)
from src.api.events import get_bus, remove_bus
from src.api.runtime_wrapper import EventEmittingRuntime

app = FastAPI(title="Foci API", version="0.1.0")

# CORS for Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:7860", "http://127.0.0.1:7860"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve paths
OUT_DIR = Path(__file__).parents[2] / "out"
UI_DIST = Path(__file__).parents[2] / "ui" / "dist"

# Runtime singleton (lazy init, eager on startup)
_runtime: EventEmittingRuntime | None = None


def get_runtime() -> EventEmittingRuntime:
    global _runtime
    if _runtime is None:
        _runtime = EventEmittingRuntime(mode="pa")
    return _runtime


@app.on_event("startup")
async def startup_init():
    """Eagerly initialize the runtime so the first request doesn't block."""
    import asyncio
    asyncio.get_running_loop().run_in_executor(None, get_runtime)


# --- API Routes ---

@app.post("/api/tasks", response_model=TaskResponse)
async def submit_task(body: TaskSubmission, background_tasks: BackgroundTasks):
    """Submit a new pipeline task. Returns task_id immediately; stream events via SSE."""
    runtime = get_runtime()
    # run_task() creates the task_id and bus synchronously, then launches
    # the pipeline in background via asyncio.create_task — so the await
    # resolves as soon as Loki's fast LLM call completes, not when the
    # pipeline finishes.
    task_id = await runtime.run_task(body.prompt, session_id=body.session_id)
    if not task_id:
        raise HTTPException(status_code=500, detail="Failed to start task")
    return TaskResponse(task_id=task_id)


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    """Cancel a running pipeline task."""
    runtime = get_runtime()
    if task_id in runtime._active_tasks or runtime._current_task_id == task_id:
        runtime.cancel(task_id)
        return {"status": "cancelled"}
    raise HTTPException(status_code=404, detail=f"No running task: {task_id}")


@app.post("/api/tasks/{task_id}/message")
async def send_message(task_id: str, body: MessageBody):
    """Send a message to Loki while a pipeline is running.
    Loki processes it immediately; pipeline checks it between nodes."""
    runtime = get_runtime()
    reply = await runtime.send_message(task_id, body.content)
    return {"reply": reply}


@app.get("/api/tasks/{task_id}/status")
async def task_status(task_id: str):
    """Check whether a task is still active (bus exists and not closed)."""
    bus = get_bus(task_id)
    if not bus:
        return {"active": False, "event_count": 0}
    return {"active": not bus.is_closed, "event_count": bus.event_count}


@app.get("/api/settings/proactivity")
async def get_proactivity():
    """Get Loki's current proactivity level."""
    runtime = get_runtime()
    return {"proactivity": runtime.proactivity}


@app.post("/api/settings/proactivity")
async def set_proactivity(body: dict):
    """Set Loki's proactivity level (0=reactive, 1=suggestive, 2=active)."""
    runtime = get_runtime()
    level = body.get("level", 1)
    runtime.proactivity = int(level)
    return {"proactivity": runtime.proactivity}


@app.get("/api/tasks/{task_id}/events")
async def stream_events(task_id: str, cursor: int = 0):
    """SSE endpoint streaming pipeline events for a task.

    Supports reconnection: pass ?cursor=N to replay from event N.
    The bus is NOT removed on SSE disconnect — the pipeline's
    _teardown_bus handles cleanup when the task truly finishes.
    """
    bus = get_bus(task_id)
    if not bus:
        raise HTTPException(status_code=404, detail=f"No active task: {task_id}")

    async def event_generator():
        idx = cursor
        async for event in bus.iterate(from_cursor=idx):
            idx += 1
            yield event.to_sse()
        # Final newline
        yield "data: {\"event_type\": \"stream_end\"}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/output/{path:path}")
async def serve_output(path: str):
    """Serve files from the out/ directory (versioned + symlinked)."""
    file_path = (OUT_DIR / path).resolve()
    # Path traversal guard
    if not file_path.is_relative_to(OUT_DIR.resolve()):
        raise HTTPException(status_code=403, detail="Access denied")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Not found: {path}")
    # Determine content type
    suffix = file_path.suffix.lower()
    media_types = {
        ".html": "text/html",
        ".htm": "text/html",
        ".js": "application/javascript",
        ".css": "text/css",
        ".json": "application/json",
        ".py": "text/plain",
        ".yaml": "text/plain",
        ".yml": "text/plain",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".svg": "image/svg+xml",
        ".pdf": "application/pdf",
        ".csv": "text/csv",
        # Code files — serve as text so browsers display them
        ".lisp": "text/plain", ".scm": "text/plain", ".clj": "text/plain",
        ".rb": "text/plain", ".rs": "text/plain", ".go": "text/plain",
        ".java": "text/plain", ".c": "text/plain", ".cpp": "text/plain",
        ".h": "text/plain", ".sh": "text/plain", ".lua": "text/plain",
        ".pl": "text/plain", ".r": "text/plain", ".swift": "text/plain",
        ".kt": "text/plain", ".ts": "text/plain", ".hs": "text/plain",
        ".ex": "text/plain", ".erl": "text/plain", ".ml": "text/plain",
        ".zig": "text/plain", ".cs": "text/plain", ".fs": "text/plain",
        ".scala": "text/plain", ".jl": "text/plain", ".dart": "text/plain",
        ".v": "text/plain", ".nim": "text/plain", ".groovy": "text/plain",
        ".ps1": "text/plain", ".asm": "text/plain",
        ".txt": "text/plain", ".md": "text/markdown",
    }
    return FileResponse(file_path, media_type=media_types.get(suffix, "application/octet-stream"))


# --- Session API endpoints ---

@app.get("/api/sessions", response_model=list[SessionResponse])
async def list_sessions():
    """List all sessions (lightweight, no events)."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    return store.list()


@app.post("/api/sessions", response_model=SessionDetail)
async def create_session(body: SessionCreate):
    """Create a new session."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    session = store.create(title=body.title)
    return session


@app.get("/api/sessions/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str):
    """Get a session with its events."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    session = store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return session


@app.patch("/api/sessions/{session_id}", response_model=SessionResponse)
async def update_session(session_id: str, body: SessionUpdate):
    """Update session title."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    session = store.update(session_id, title=body.title)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return session


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if not store.delete(session_id):
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return {"status": "deleted"}


@app.post("/api/sessions/{session_id}/events")
async def persist_session_events(session_id: str, body: SessionEventsBody):
    """Persist events for a session (frontend is source of truth)."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if not store.append_events(session_id, body.events):
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return {"status": "ok", "count": len(body.events)}


# --- Dashboard API endpoints ---

@app.get("/api/agents/status")
async def get_agents_status():
    """Return live agent status based on runtime state."""
    runtime = get_runtime()
    from src.memory.simple_memory import memory

    # Agent definitions matching the dashboard
    agent_defs = [
        {"name": "Loki", "role": "Orchestrator", "color": "#d29922"},
        {"name": "Planner", "role": "Coordinator", "color": "#58a6ff"},
        {"name": "Researcher", "role": "Deep Research", "color": "#bc8cff"},
        {"name": "Architect", "role": "Focus Design", "color": "#f78166"},
        {"name": "Coder", "role": "Code Gen", "color": "#3fb950"},
        {"name": "Tester", "role": "Validation", "color": "#f85149"},
    ]

    # If any tasks are active, the pipeline is running
    has_active_task = bool(runtime._active_tasks)

    # Task counts from history
    task_history = memory.get("task_history", [])

    agents = []
    for ad in agent_defs:
        key = ad["name"].lower()
        # Count tasks where this agent participated
        task_count = sum(1 for t in task_history if key in t.get("agents", "").lower())
        agents.append({
            "name": ad["name"],
            "role": ad["role"],
            "color": ad["color"],
            "status": "busy" if has_active_task else "idle",
            "tasks": task_count,
            "lastActive": "now" if has_active_task else "idle",
        })

    return {"agents": agents}


@app.get("/api/memory/stats")
async def get_memory_stats():
    """Return memory inspector data from SimpleMemory."""
    from src.memory.simple_memory import memory

    loki_history = memory.get("loki_history", [])
    loki_notes = memory.get("loki_notes", [])
    last_result = memory.get("loki_last_result", None)

    # Vector entry count (may fail if Ollama is offline)
    vector_entries = 0
    try:
        from src.memory.vector_memory import get_vector_memory
        vm = get_vector_memory()
        vector_entries = vm.collection.count()
    except Exception:
        pass

    return {
        "conversations": len(loki_history) // 2,  # Each turn is 2 entries (human + assistant)
        "loki_notes": len(loki_notes),
        "vector_entries": vector_entries,
        "last_result": last_result,
    }


@app.get("/api/tasks/history")
async def get_tasks_history():
    """Return task history from memory."""
    from src.memory.simple_memory import memory
    tasks = memory.get("task_history", [])
    # Return most recent first, limit to 50
    return {"tasks": list(reversed(tasks[-50:]))}


# Dashboard route — serve from ui/public or out/
DASHBOARD_PATHS = [
    Path(__file__).parents[2] / "ui" / "public" / "dashboard.html",
    Path(__file__).parents[2] / "out" / "foci-dashboard" / "foci-dashboard.html",
]


@app.get("/dashboard")
async def serve_dashboard():
    """Serve the Foci system dashboard."""
    for p in DASHBOARD_PATHS:
        if p.is_file():
            return FileResponse(p, media_type="text/html")
    raise HTTPException(status_code=404, detail="Dashboard not found — build it first")


# Serve built Svelte app in production
if UI_DIST.exists():
    app.mount("/", StaticFiles(directory=str(UI_DIST), html=True), name="ui")
