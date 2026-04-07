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
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.api.models import TaskSubmission, TaskResponse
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
    # Run the task in the background so we return the task_id immediately
    task_id_future: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    async def _run():
        task_id = await runtime.run_task(body.prompt)
        task_id_future.set_result(task_id)

    asyncio.create_task(_run())
    # Wait briefly for task_id to be assigned (add_task is fast, run is slow)
    await asyncio.sleep(0.1)

    # The task_id is available from the runtime after add_task completes
    task_id = runtime._current_task_id
    if not task_id:
        # Fallback: wait a bit longer
        await asyncio.sleep(0.5)
        task_id = runtime._current_task_id
    if not task_id:
        raise HTTPException(status_code=500, detail="Failed to start task")

    return TaskResponse(task_id=task_id)


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    """Cancel a running pipeline task."""
    runtime = get_runtime()
    if runtime._current_task_id == task_id:
        runtime.cancel()
        return {"status": "cancelled"}
    raise HTTPException(status_code=404, detail=f"No running task: {task_id}")


@app.get("/api/tasks/{task_id}/events")
async def stream_events(task_id: str):
    """SSE endpoint streaming pipeline events for a task."""
    bus = get_bus(task_id)
    if not bus:
        raise HTTPException(status_code=404, detail=f"No active task: {task_id}")

    async def event_generator():
        try:
            async for event in bus.iterate():
                yield event.to_sse()
                # Flush keepalive between slow events
            # Final newline
            yield "data: {\"event_type\": \"stream_end\"}\n\n"
        finally:
            remove_bus(task_id)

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
    }
    return FileResponse(file_path, media_type=media_types.get(suffix, "application/octet-stream"))


# Serve built Svelte app in production, or show build instructions
if UI_DIST.exists():
    app.mount("/", StaticFiles(directory=str(UI_DIST), html=True), name="ui")
else:
    @app.get("/")
    async def ui_not_built():
        return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Foci — UI Not Built</title>
  <style>
    body { font-family: -apple-system, system-ui, sans-serif; background: #0d1117; color: #e6edf3; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 48px; max-width: 520px; text-align: center; }
    h1 { font-size: 1.5rem; margin-bottom: 12px; }
    p { color: #8b949e; line-height: 1.6; margin-bottom: 20px; }
    code { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 2px 8px; font-size: 0.9rem; color: #58a6ff; }
    pre { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 16px; text-align: left; margin: 20px 0; overflow-x: auto; color: #e6edf3; font-size: 0.85rem; }
    .status { color: #d29922; font-weight: 600; }
    a { color: #58a6ff; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Loki</h1>
    <p class="status">UI not built yet</p>
    <p>The Foci API is running, but the Svelte frontend needs to be compiled first.</p>
    <pre>cd ui && npm install && npm run build</pre>
    <p>Then restart the server. Or run the Vite dev server for hot-reload:</p>
    <pre>cd ui && npm run dev</pre>
    <p style="font-size:0.85rem">Dev server runs at <a href="http://localhost:5173">localhost:5173</a> and proxies API calls here.</p>
  </div>
</body>
</html>""")
