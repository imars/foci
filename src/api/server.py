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
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.models import (
    TaskSubmission, TaskResponse, MessageBody,
    SessionCreate, SessionUpdate, SessionResponse, SessionDetail, SessionEventsBody,
    TodoCreate, TodoUpdate, TodoResponse, TodoReplaceBody,
    ChipCreate, ChipResponse,
    BrowserAction,
    ScheduleJobCreate, ScheduleJobUpdate, PromoteDeferBody, SchedulePreviewBody,
    WorkspaceCreate, WorkspaceResponse, PushBranchBody, CreatePRBody,
)
from src.api.events import get_bus, remove_bus
from src.api.runtime_wrapper import EventEmittingRuntime
from src.api.scheduler_bus import attach_scheduler_bus_loop, get_scheduler_bus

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
        # focus_017 inc.1+2: wire the interactive-permission prompt
        # provider once, as part of runtime bootstrap. Flag-off path is
        # still unchanged because enforce() short-circuits before the
        # provider is consulted when permission_matrix.enabled is false.
        try:
            _runtime.install_permission_prompt_provider()
        except Exception as exc:
            print(f"⚠️ [server] permission prompt provider install failed: {exc}")
    return _runtime


@app.on_event("startup")
async def startup_init():
    """Eagerly initialize the runtime so the first request doesn't block,
    then start the scheduler tick loop once runtime is ready."""
    import asyncio
    loop = asyncio.get_running_loop()
    # Attach the scheduler event bus to this loop so emits routed from
    # the async tick loop land in the buffer immediately.
    attach_scheduler_bus_loop(loop)
    # Runtime init is CPU/IO work — don't block the loop.
    await loop.run_in_executor(None, get_runtime)
    # Scheduler must be started from within the running loop so its
    # asyncio.create_task() call attaches to this loop.
    try:
        get_runtime().start_scheduler()
    except Exception as e:
        print(f"⚠️ [server] scheduler start failed: {e}")
    # focus_021 inc.2 — start the optional IMAP email poller. No-op
    # unless triggers.email.enabled + IMAP creds are both set.
    try:
        from src.api.triggers import start_email_poller_if_configured
        await start_email_poller_if_configured(get_runtime())
    except Exception as e:
        print(f"⚠️ [server] email trigger poller skipped: {e}")


@app.on_event("shutdown")
async def shutdown_cleanup():
    """Stop the scheduler tick loop cleanly so in-flight fires finish."""
    global _runtime
    if _runtime is not None:
        try:
            await _runtime.stop_scheduler()
        except Exception as e:
            print(f"⚠️ [server] scheduler stop failed: {e}")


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


# --- Remote/external inbound triggers (focus_021 inc.1) ---

@app.post("/api/triggers/inbound")
async def trigger_inbound(request: Request):
    """Accept an inbound trigger (webhook / email-relay / cron).

    Body must be JSON. HMAC-SHA256 signature in `X-Foci-Signature`
    (hex or `sha256=<hex>`) required when a secret is configured.
    Returns the trigger record + spawned task/session ids.
    """
    from src.api import triggers as triggers_mod
    cfg = triggers_mod._load_config()
    if not cfg.get("enabled", True):
        raise HTTPException(status_code=503, detail="Triggers disabled")

    body_bytes = await request.body()
    secret = triggers_mod._resolve_hmac_secret(cfg)
    sig = request.headers.get("X-Foci-Signature", "")
    if not triggers_mod.verify_signature(secret, body_bytes, sig):
        raise HTTPException(status_code=401,
                            detail="Invalid or missing signature")

    try:
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Body must be JSON")

    source = str(payload.get("source") or "webhook")
    prompt = triggers_mod.extract_prompt(payload)
    from_addr = str(payload.get("from") or payload.get("from_addr") or "")
    subject = str(payload.get("subject") or "")

    runtime = get_runtime()
    rec = await triggers_mod.spawn_from_trigger(
        runtime, source=source, prompt=prompt,
        from_addr=from_addr, subject=subject,
    )
    return rec.as_dict()


@app.get("/api/triggers")
async def list_triggers(limit: int = 10):
    """Return the most recent N trigger records for Dash observability."""
    from src.api.triggers import TriggerLedger
    return {"triggers": TriggerLedger.get().recent(limit=int(limit))}


# --- Heimdall channel adapters (see docs/design/heimdall.md) ---

from src.channels.telegram.webhook import build_router as _build_telegram_router
app.include_router(_build_telegram_router(get_runtime))


@app.get("/api/channels")
async def list_channels():
    """List registered channel adapters + their enabled state."""
    from src.channels.registry import get_channel_registry
    return {"channels": get_channel_registry().describe()}


# --- Slash commands (focus_014 increment 1) ---

@app.get("/api/commands")
async def list_slash_commands():
    """Return the user-invokable command manifest (name + args schema)."""
    from src.api.commands import list_commands
    return {"commands": list_commands()}


@app.post("/api/commands/{name}")
async def invoke_slash_command(name: str, body: dict | None = None):
    """Invoke a curated skill command without booting the full pipeline."""
    from src.api.commands import invoke, unknown_command_help
    try:
        result = invoke(name, body or {})
    except KeyError:
        raise HTTPException(status_code=404, detail=unknown_command_help(name))
    return result


# --- Interactive permission prompts (focus_017 inc.2) ---

@app.get("/api/tasks/{task_id}/permissions")
async def list_task_permissions(task_id: str):
    """Return the pending permission-request list for a task."""
    runtime = get_runtime()
    ctx = runtime._task_contexts.get(task_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"No active task: {task_id}")
    return {
        "permissions": [
            {
                "id": r.id, "skill": r.skill, "action": r.action,
                "proactivity": r.proactivity, "created_at": r.created_at,
                "decided": r.decision is not None,
            }
            for r in ctx.permission_queue
        ]
    }


@app.post("/api/tasks/{task_id}/permissions/{request_id}/decide")
async def decide_task_permission(task_id: str, request_id: str,
                                   body: dict | None = None):
    """Decide a pending permission request.

    body = { "decision": "allow" | "deny", "remember": bool }
    """
    runtime = get_runtime()
    ctx = runtime._task_contexts.get(task_id)
    if ctx is None:
        raise HTTPException(status_code=404,
                            detail=f"No active task: {task_id}")
    req = next((r for r in ctx.permission_queue if r.id == request_id), None)
    if req is None:
        raise HTTPException(status_code=404,
                            detail=f"No pending request: {request_id}")
    if req.decision is not None:
        raise HTTPException(status_code=409,
                            detail=f"Request already decided: {req.decision}")
    data = body or {}
    decision = str(data.get("decision", "")).strip().lower()
    if decision not in ("allow", "deny"):
        raise HTTPException(status_code=400,
                            detail="decision must be 'allow' or 'deny'")
    req.decision = decision
    req.remember = bool(data.get("remember", False))
    req.event.set()
    return {"id": req.id, "decision": decision, "remember": req.remember}


@app.post("/api/tasks/{task_id}/plan/approve")
async def approve_plan(task_id: str):
    """Ack the plan-approval gate (focus_013 inc.3).

    No-op (404) when no active task matches or the flag is off. When the
    active TaskContext has a plan waiting, sets its `plan_approved` event
    so the pipeline thread unblocks and proceeds to the coder phase.
    """
    runtime = get_runtime()
    ctx = runtime._task_contexts.get(task_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"No active task: {task_id}")
    ctx.plan_approved.set()
    return {"status": "approved", "task_id": task_id}


@app.get("/api/tasks/{task_id}/status")
async def task_status(task_id: str):
    """Check whether a task is still active (bus exists and not closed)."""
    bus = get_bus(task_id)
    if not bus:
        return {"active": False, "event_count": 0}
    return {"active": not bus.is_closed, "event_count": bus.event_count}


# focus_018 inc.1 — proactivity labels now reflect the intended design
# (chat-first baseline, not auto-pipeline). Clients can render directly
# off this block instead of hardcoding the four names.
PROACTIVITY_LABELS = {
    0: {"name": "silent",
        "tagline": "Loki replies only. No agent dispatch, no side effects."},
    1: {"name": "chat",
        "tagline": "Loki chats and dispatches agents when the request needs them."},
    2: {"name": "active",
        "tagline": "Loki runs the full pipeline proactively on build-style prompts."},
    3: {"name": "root",
        "tagline": "Autonomous observability + intervention; full tool access."},
}


@app.get("/api/settings/proactivity")
async def get_proactivity():
    """Get Loki's current proactivity level + all level labels."""
    runtime = get_runtime()
    return {"proactivity": runtime.proactivity, "labels": PROACTIVITY_LABELS}


@app.post("/api/settings/proactivity")
async def set_proactivity(body: dict):
    """Set Loki's proactivity level.

    Levels (focus_018):
      0 silent — Loki replies only; no agents dispatched
      1 chat   — chat-first with per-turn spawning (default)
      2 active — aggressive auto-pipeline on build-style prompts
      3 root   — autonomous analyst + full tool access

    Root mode (3) auto-binds the active session to the foci workspace.
    Exiting root unbinds it. Pass session_id in the body for binding.
    """
    runtime = get_runtime()
    level = int(body.get("level", 1))
    runtime.proactivity = level
    result = {"proactivity": runtime.proactivity}

    session_id = body.get("session_id")
    if session_id:
        try:
            from src.memory.session_store import get_session_store
            store = get_session_store()
            if level == 3:
                # Root mode → auto-bind foci workspace to active session
                from src.workspace.workspace_store import WorkspaceStore
                ws_store = WorkspaceStore()
                ws = ws_store.find_by_root(_project_root)
                if not ws:
                    ws = ws_store.register_local(_project_root, name="foci")
                store.update(session_id, workspace_id=ws.id)
                ws_store.touch(ws.id)
                result["workspace_id"] = ws.id
                result["workspace"] = ws.to_dict()
            elif body.get("exiting_root"):
                # Leaving root mode → unbind workspace
                store.update(session_id, unset_workspace=True)
                result["workspace_unbound"] = True
        except Exception as e:
            print(f"⚠️ [set_proactivity] workspace bind/unbind failed: {e}")

    return result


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
        ".tex": "text/x-tex",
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


# --- Project likes + preferences (design: docs/design/per_version_likes.md) ---

_re = __import__("re")
_SLUG_RE = _re.compile(r"^[a-z0-9][a-z0-9-]*$")
# Sub-project slugs follow the same alphabet as top-level slugs — the
# slug picker emits kebab-case. A path-traversal attempt like
# ``?sub_project=../other-project`` would not match and is rejected at
# the endpoint boundary. Empty / None is allowed (top-level projects).
_SUB_PROJECT_RE = _re.compile(r"^[a-z0-9][a-z0-9-]*$")
# Sweep batch ids are generated server-side as ``<axis>-<digits>`` (see
# ``src/skills/sweeps.py``). Restricting to that shape at the boundary
# blocks a client sending ``batch_id=../../etc`` into path joins.
_BATCH_ID_RE = _re.compile(r"^[a-z]+-[A-Za-z0-9]+$")


def _validate_slug(slug: str) -> str:
    if not _SLUG_RE.match(slug or ""):
        raise HTTPException(status_code=400, detail=f"Invalid slug: {slug!r}")
    return slug


def _validate_sub_project(sub_project: str | None) -> str | None:
    """Reject path-traversal attempts in the ``sub_project`` query param.

    ``None`` / empty falls through unchanged (top-level projects).
    Anything else must match the slug alphabet — the slug picker never
    emits anything else, so legitimate callers aren't affected.
    """
    if sub_project is None or sub_project == "":
        return None
    if not _SUB_PROJECT_RE.match(sub_project):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sub_project: {sub_project!r}")
    return sub_project


def _validate_batch_id(batch_id: str) -> str:
    if not _BATCH_ID_RE.match(batch_id or ""):
        raise HTTPException(status_code=400,
                            detail=f"Invalid batch_id: {batch_id!r}")
    return batch_id


def _out_root_str() -> str:
    return str(OUT_DIR)


def _extract_reason(body: dict | None) -> str | None:
    """Pull an optional free-form ``reason`` string from a JSON body.

    Used by the like/dislike endpoints to accept a long-press memo
    from the UI (design §2.5 addendum). Empty or whitespace-only
    strings normalise to None so the sidecar stays clean. Length
    capped at 500 chars — sidecar is for short annotations, not
    essays.
    """
    if not isinstance(body, dict):
        return None
    raw = body.get("reason")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text[:500]


@app.get("/api/projects/_index/likes")
async def get_likes_index():
    """Return the cross-slug likes index (design §2.8 option (a)).

    One row per slug that has ever carried a reaction. Powers the
    PA_Runtime anti-slug-spawn fallback and the eventual "history
    view" UI. Registered above ``/api/projects/{slug}/...`` so the
    ``_index`` literal wins routing — the slug regex would reject a
    leading-underscore value anyway, but route order removes the
    ambiguity explicitly.
    """
    from src.skills.likes import load_likes_index
    return load_likes_index(_out_root_str())


@app.post("/api/projects/{slug}/versions/{version}/like")
async def pin_like(slug: str, version: int, body: dict | None = None,
                   sub_project: str | None = None):
    """Pin ``v{version}`` of ``<slug>`` as the base for next iteration.

    Idempotent: re-calling with a different version moves the pin
    (most-recent-liked wins). Optional body ``{"reason": "…"}`` attaches
    a short memo (long-press affordance in the UI, or auto-filled by
    the preference classifier from the user's utterance).
    """
    from src.skills.likes import save_like
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    if version < 1:
        raise HTTPException(status_code=400, detail="version must be >= 1")
    from src.skills.slug_resolver import versioned_dir
    vdir = Path(versioned_dir(slug, sub_project, version, _out_root_str()))
    if not vdir.is_dir():
        raise HTTPException(status_code=404,
                            detail=f"Version not found: {vdir}")
    reason = _extract_reason(body)
    like = save_like(slug, version, sub_project=sub_project,
                     reason=reason, out_root=_out_root_str())
    return {"status": "pinned", "like": like.to_json()}


@app.delete("/api/projects/{slug}/versions/{version}/like")
async def unpin_like(slug: str, version: int, sub_project: str | None = None):
    """Unpin. The ``version`` path arg is informational — we always have
    a single pin per project — but we accept it so the heart UI can
    post to the same path shape it uses for pin.
    """
    from src.skills.likes import load_like, remove_like
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    current = load_like(slug, sub_project=sub_project,
                        out_root=_out_root_str())
    if current is not None and current.base_version != f"v{version}":
        raise HTTPException(
            status_code=409,
            detail=(f"Pin is on {current.base_version}, not v{version}. "
                    "Unpin idempotent; refetch /likes and retry if needed."))
    removed = remove_like(slug, sub_project=sub_project,
                          out_root=_out_root_str())
    return {"status": "unpinned" if removed else "noop"}


@app.get("/api/projects/{slug}/likes")
async def get_likes(slug: str, sub_project: str | None = None):
    """Return the current pin for ``<slug>`` or 404 when none.

    Thin convenience over ``/reactions`` for callers that only care
    about the liked base version.
    """
    from src.skills.likes import load_like
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    like = load_like(slug, sub_project=sub_project,
                     out_root=_out_root_str())
    if like is None:
        raise HTTPException(status_code=404, detail="No pin")
    return like.to_json()


@app.post("/api/projects/{slug}/versions/{version}/dislike")
async def pin_dislike(slug: str, version: int, body: dict | None = None,
                      sub_project: str | None = None):
    """Mark ``v{version}`` of ``<slug>`` as explicitly rejected.

    Dislikes contribute a ``must_avoid`` negative signal to the next
    coder fix turn and exclude the version from base resolution. Any
    number of dislikes may coexist (unlike likes which are single).
    Setting a dislike on a currently-liked version replaces the like.
    Optional body ``{"reason": "…"}`` attaches a short memo (long-press
    affordance in the UI or classifier-derived).
    """
    from src.skills.likes import save_dislike
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    if version < 1:
        raise HTTPException(status_code=400, detail="version must be >= 1")
    from src.skills.slug_resolver import versioned_dir
    vdir = Path(versioned_dir(slug, sub_project, version, _out_root_str()))
    if not vdir.is_dir():
        raise HTTPException(status_code=404,
                            detail=f"Version not found: {vdir}")
    reason = _extract_reason(body)
    reactions = save_dislike(slug, version, sub_project=sub_project,
                             reason=reason, out_root=_out_root_str())
    return {"status": "disliked", "reactions": reactions.to_json()}


@app.delete("/api/projects/{slug}/versions/{version}/reaction")
async def clear_version_reaction(slug: str, version: int,
                                 sub_project: str | None = None):
    """Clear whatever reaction is on ``v{version}`` (returns Neutral).

    Idempotent. Whether the version had a like or a dislike, this
    endpoint removes it. Prefer this over the legacy ``DELETE .../like``
    path for the three-way Neutral/Like/Dislike UI — a single DELETE
    call covers both directions.
    """
    from src.skills.likes import clear_reaction, load_reactions
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    removed = clear_reaction(slug, version, sub_project=sub_project,
                             out_root=_out_root_str())
    reactions = load_reactions(slug, sub_project=sub_project,
                               out_root=_out_root_str())
    return {
        "status": "cleared" if removed else "noop",
        "reactions": reactions.to_json(),
    }


@app.get("/api/projects/{slug}/reactions")
async def get_reactions(slug: str, sub_project: str | None = None):
    """Return all reactions for a project (liked + disliked versions).

    Always 200. ``reactions`` is a dict keyed by version string; empty
    dict when no reactions exist. This is the canonical endpoint the
    three-way UI polls; ``/likes`` is the narrow read-only view.
    """
    from src.skills.likes import load_reactions
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    reactions = load_reactions(slug, sub_project=sub_project,
                               out_root=_out_root_str())
    return reactions.to_json()


@app.get("/api/projects/{slug}/preferences")
async def get_preferences(slug: str, sub_project: str | None = None):
    """Return ``must_preserve`` + ``must_avoid`` for a project.

    Always 200 with (possibly empty) lists — preferences are a soft
    contract, not a required resource.
    """
    from src.skills.likes import load_preferences
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    prefs = load_preferences(slug, sub_project=sub_project,
                             out_root=_out_root_str())
    return prefs.to_json()


@app.post("/api/projects/{slug}/preferences")
async def post_preference(slug: str, body: dict,
                          sub_project: str | None = None):
    """Add a ``must_preserve`` or ``must_avoid`` entry.

    Body: ``{"entry": "dark theme", "kind": "preserve" | "avoid"}``.
    Contradiction handling is in the skill layer — adding "dark theme"
    as ``avoid`` when it's currently in ``must_preserve`` moves it.
    """
    from src.skills.likes import add_preference
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    entry = (body or {}).get("entry")
    kind = (body or {}).get("kind", "preserve")
    if not entry or not isinstance(entry, str):
        raise HTTPException(status_code=400, detail="entry required")
    if kind not in ("preserve", "avoid"):
        raise HTTPException(status_code=400,
                            detail="kind must be 'preserve' or 'avoid'")
    prefs = add_preference(slug, entry, kind=kind, sub_project=sub_project,
                           out_root=_out_root_str())
    return prefs.to_json()


@app.delete("/api/projects/{slug}/preferences")
async def delete_preference(slug: str, entry: str,
                            sub_project: str | None = None):
    """Remove an entry from both lists (idempotent)."""
    from src.skills.likes import remove_preference
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    if not entry:
        raise HTTPException(status_code=400, detail="entry required")
    prefs = remove_preference(slug, entry, sub_project=sub_project,
                              out_root=_out_root_str())
    return prefs.to_json()


# --- Coder-free parameter sweeps (design §2.6) ---

@app.post("/api/projects/{slug}/sweep")
async def run_sweep(slug: str, body: dict | None = None,
                    sub_project: str | None = None):
    """Render a batch of design variants for ``<slug>`` without calling
    the coder.

    Body (all optional):
      - ``axis``: ``"palette"`` (default — only axis in M1.5).
      - ``base_version``: integer version to sweep from; defaults to
        the liked version, or the highest-numbered version on disk.
      - ``count``: cap on the number of variants; default is the full
        curated palette library (~12).

    Returns a ``SweepBatch`` JSON payload. Thumbnails should be rendered
    by loading ``variant.preview_url`` in an iframe or screenshotting
    via Playwright on the client.
    """
    from src.skills.sweeps import run_palette_sweep
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    body = body or {}
    axis = (body.get("axis") or "palette").lower()
    if axis != "palette":
        raise HTTPException(status_code=400,
                            detail=f"Unsupported sweep axis: {axis!r}. "
                                   "M1.5 supports only 'palette'.")
    base_version = body.get("base_version")
    if base_version is not None:
        try:
            base_version = int(base_version)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400,
                                detail="base_version must be an integer")
    count = body.get("count")
    if count is not None:
        try:
            count = int(count)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400,
                                detail="count must be an integer")
    try:
        batch = run_palette_sweep(
            slug, sub_project=sub_project,
            base_version=base_version, count=count,
            out_root=_out_root_str(),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        # No :root vars — surface as 409 so the UI can offer a hoist.
        raise HTTPException(status_code=409, detail=str(e))
    return batch.to_json()


@app.get("/api/projects/{slug}/sweeps/{batch_id}")
async def get_sweep_batch(slug: str, batch_id: str,
                          sub_project: str | None = None):
    """Reload a previously-generated sweep batch (e.g. after a client
    refresh). Returns 404 when the batch has been removed.
    """
    from src.skills.sweeps import load_batch
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    _validate_batch_id(batch_id)
    batch = load_batch(slug, batch_id, sub_project=sub_project,
                       out_root=_out_root_str())
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch not found")
    return batch.to_json()


@app.post(
    "/api/projects/{slug}/sweeps/{batch_id}/variants/{variant_version}/promote"
)
async def promote_sweep_variant(slug: str, batch_id: str,
                                variant_version: int,
                                sub_project: str | None = None):
    """Copy a sweep variant into a new top-level version and auto-pin it.

    Returns ``{"new_version": N+1, "like": <Like JSON>}``. The next
    fix turn sees the liked version as the base.
    """
    from src.skills.sweeps import promote_variant
    _validate_slug(slug)
    sub_project = _validate_sub_project(sub_project)
    _validate_batch_id(batch_id)
    if variant_version < 1:
        raise HTTPException(status_code=400,
                            detail="variant_version must be >= 1")
    try:
        result = promote_variant(slug, batch_id, variant_version,
                                 sub_project=sub_project,
                                 out_root=_out_root_str())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return result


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
    session = store.create(
        title=body.title, workspace_id=body.workspace_id)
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
    """Update session title and/or workspace binding."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    session = store.update(
        session_id,
        title=body.title,
        workspace_id=body.workspace_id,
        unset_workspace=body.unset_workspace,
        pinned=body.pinned,
    )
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


# --- Per-session todos (focus_011 increment 2) ---
# Intra-session work unit; user-writable only in this increment. Analyst
# reads via the same GET endpoint (read-only surface).

@app.get("/api/sessions/{session_id}/todos", response_model=list[TodoResponse])
async def list_session_todos(session_id: str):
    from src.memory.session_store import get_session_store
    todos = get_session_store().list_todos(session_id)
    if todos is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return todos


@app.post("/api/sessions/{session_id}/todos", response_model=TodoResponse)
async def create_session_todo(session_id: str, body: TodoCreate):
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    todo = store.add_todo(session_id, body.text, body.status or "pending")
    if todo is None:
        raise HTTPException(status_code=400, detail="Todo text must be non-empty")
    return todo


@app.patch("/api/sessions/{session_id}/todos/{todo_id}", response_model=TodoResponse)
async def update_session_todo(session_id: str, todo_id: str, body: TodoUpdate):
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    updated = store.update_todo(session_id, todo_id, text=body.text, status=body.status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Todo not found: {todo_id}")
    return updated


@app.delete("/api/sessions/{session_id}/todos/{todo_id}")
async def delete_session_todo(session_id: str, todo_id: str):
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    if not store.delete_todo(session_id, todo_id):
        raise HTTPException(status_code=404, detail=f"Todo not found: {todo_id}")
    return {"status": "deleted"}


@app.put("/api/sessions/{session_id}/todos", response_model=list[TodoResponse])
async def replace_session_todos(session_id: str, body: TodoReplaceBody):
    """Atomic full-list replace — Claude-Code-style writer API."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    raw = [t.model_dump(exclude_none=True) for t in body.todos]
    try:
        result = store.replace_todos(session_id, raw, owner=body.owner or "")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result or []


# --- Spawn-task chips (focus_014 increment 2) ---
# Each chip is a proposed out-of-scope task. Accept spins a worktree-
# isolated session (uses the focus_012 inc.3 worktree machinery via
# WorkspaceSession). Dismiss is a first-class logged event, never a
# DOM-only discard. Main session pipeline is never blocked by chip
# activity (worktree creation is fast; any long-running work inside
# the spawned session runs separately).

def _emit_chip_signal(event_type: str, session_id: str, chip: dict,
                      extra: dict | None = None) -> None:
    try:
        from src.types.signals import AgentSignal
        from src.runtime.signal_bus import get_signal_bus
        ctx = {"session_id": session_id, "chip_id": chip.get("id"),
               "title": chip.get("title"), "status": chip.get("status")}
        if extra:
            ctx.update(extra)
        get_signal_bus().emit(AgentSignal(
            signal_type=event_type,
            severity="low",
            source_agent="chips",
            title=f"chip {chip.get('status','?')}: {chip.get('title','')[:60]}",
            description=chip.get("tldr", "")[:300],
            context=ctx,
        ))
    except Exception:
        pass


@app.get("/api/sessions/{session_id}/chips",
         response_model=list[ChipResponse])
async def list_session_chips(session_id: str):
    from src.memory.session_store import get_session_store
    chips = get_session_store().list_chips(session_id)
    if chips is None:
        raise HTTPException(status_code=404,
                            detail=f"Session not found: {session_id}")
    return chips


@app.post("/api/sessions/{session_id}/chips",
          response_model=ChipResponse)
async def create_session_chip(session_id: str, body: ChipCreate):
    from src.memory.session_store import get_session_store
    store = get_session_store()
    if store.get(session_id) is None:
        raise HTTPException(status_code=404,
                            detail=f"Session not found: {session_id}")
    chip = store.add_chip(session_id, body.title, body.tldr, body.prompt)
    if chip is None:
        raise HTTPException(status_code=400,
                            detail="title and prompt are required")
    _emit_chip_signal("chip_proposed", session_id, chip)
    return chip


@app.post("/api/sessions/{session_id}/chips/{chip_id}/dismiss",
          response_model=ChipResponse)
async def dismiss_session_chip(session_id: str, chip_id: str):
    from src.memory.session_store import get_session_store
    store = get_session_store()
    chip = store.dismiss_chip(session_id, chip_id)
    if chip is None:
        raise HTTPException(status_code=404,
                            detail=f"Chip not found: {chip_id}")
    _emit_chip_signal("chip_dismissed", session_id, chip)
    return chip


@app.post("/api/sessions/{session_id}/chips/{chip_id}/accept",
          response_model=ChipResponse)
async def accept_session_chip(session_id: str, chip_id: str):
    """Accept a chip: spin an isolated worktree under .claude/worktrees/
    and create a new session bound to that branch. Does NOT block the
    main pipeline — worktree creation is bounded, the work itself runs
    separately in the spawned session."""
    from src.memory.session_store import get_session_store
    store = get_session_store()
    chips = store.list_chips(session_id) or []
    chip = next((c for c in chips if c["id"] == chip_id), None)
    if chip is None:
        raise HTTPException(status_code=404,
                            detail=f"Chip not found: {chip_id}")
    if chip["status"] != "pending":
        raise HTTPException(status_code=409,
                            detail=f"Chip already {chip['status']}")

    # Create a worktree via the existing WorkspaceSession machinery.
    # The filesystem work (branch + worktree) happens in __enter__, so
    # we call it explicitly — we don't want __exit__ to tear the
    # worktree down when this endpoint returns.
    from pathlib import Path as _P
    from src.workspace.workspace_session import WorkspaceSession
    try:
        ws = WorkspaceSession(
            repo_root=_P(__file__).resolve().parents[2],
            task_slug=f"chip-{chip_id}",
            allowlist=[],  # scope governed by the chip prompt + human oversight
            branch_prefix="claude/chip",
            cleanup=False,
        )
        ws.__enter__()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500,
                            detail=f"worktree spawn failed: {exc}")

    # Create a fresh session bound to the new branch — the chip session.
    new_sess = store.create(
        title=f"chip: {chip['title']}",
        workspace_id=None,
    )

    updated = store.accept_chip(
        session_id, chip_id,
        branch=ws.branch_name,
        new_session_id=new_sess["id"],
        worktree_path=ws.worktree_path,
    )
    # focus_015 inc.4: stamp the spawned session with a reverse ref so
    # task_complete on that session automatically transitions this chip.
    store.set_parent_chip_ref(new_sess["id"], session_id, chip_id)
    _emit_chip_signal("chip_accepted", session_id, updated,
                      extra={"branch": str(ws.branch_name),
                             "worktree": str(ws.worktree_path),
                             "spawned_session_id": new_sess["id"]})
    return updated


# --- Workspace API ---

@app.get("/api/workspaces", response_model=list[WorkspaceResponse])
async def list_workspaces():
    """List all registered workspaces."""
    from src.workspace.workspace_store import get_workspace_store
    return get_workspace_store().list()


@app.post("/api/workspaces", response_model=WorkspaceResponse)
async def create_workspace(body: WorkspaceCreate):
    """Register a new workspace.

    kind="local" --- path must be an absolute path to an existing git work tree.
    kind="git"   --- url is cloned into the slate workspaces directory.
    """
    from src.workspace.workspace_store import get_workspace_store
    store = get_workspace_store()
    try:
        if body.kind == "local":
            if not body.path:
                raise HTTPException(
                    status_code=400,
                    detail="kind=local requires 'path'")
            ws = store.register_local(body.path, name=body.name)
        elif body.kind == "git":
            if not body.url:
                raise HTTPException(
                    status_code=400,
                    detail="kind=git requires 'url'")
            ws = store.register_git(body.url, name=body.name)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"unknown workspace kind: {body.kind!r}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ws.to_dict()


@app.get("/api/workspaces/{workspace_id}", response_model=WorkspaceResponse)
async def get_workspace(workspace_id: str):
    """Get details for one workspace."""
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    return ws.to_dict()


@app.delete("/api/workspaces/{workspace_id}")
async def delete_workspace(workspace_id: str):
    """Deregister a workspace. Files on disk are NOT removed."""
    from src.workspace.workspace_store import get_workspace_store
    if not get_workspace_store().delete(workspace_id):
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    return {"status": "deleted"}


@app.get("/api/workspaces/{workspace_id}/index-status")
async def workspace_index_status(workspace_id: str):
    """Return the vector index status for a workspace."""
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    mon = ws.monitoring or {}
    return {
        "status": mon.get("index_status", "none"),
        "indexed_files": mon.get("indexed_files", 0),
        "total_files": mon.get("total_files", 0),
        "total_chunks": mon.get("total_chunks", 0),
        "indexed_at": mon.get("indexed_at"),
    }


@app.post("/api/workspaces/{workspace_id}/reindex")
async def reindex_workspace(workspace_id: str):
    """Trigger re-ingestion of the workspace codebase."""
    from src.workspace.workspace_store import get_workspace_store
    store = get_workspace_store()
    ws = store.get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    store.ingest(workspace_id, force=True)
    return {"status": "ingestion_started"}


@app.delete("/api/workspaces/{workspace_id}/index")
async def delete_workspace_index(workspace_id: str):
    """Delete the vector index for a workspace. Tree map and key files are kept."""
    from src.workspace.workspace_store import get_workspace_store
    store = get_workspace_store()
    ws = store.get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.ingest import delete_workspace_index as _delete_idx
    _delete_idx(workspace_id)
    # Clear monitoring index fields but keep tree_map/key_files
    mon = dict(ws.monitoring) if ws.monitoring else {}
    mon.pop("index_status", None)
    mon.pop("indexed_files", None)
    mon.pop("total_chunks", None)
    mon.pop("indexed_at", None)
    mon.pop("error", None)
    store.set_monitoring(workspace_id, mon)
    return {"status": "deleted"}


@app.get("/api/workspaces/{workspace_id}/upstream")
async def get_workspace_upstream(workspace_id: str):
    """Return recent upstream commits on the workspace's default branch.

    Phase 3 monitoring endpoint. Returns the N most recent commits from
    origin/<default_branch> along with the locally-tracked last_seen SHA
    so the UI can highlight which commits are new.
    """
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import list_upstream_commits
    try:
        commits = list_upstream_commits(ws, limit=20)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {
        "workspace_id": workspace_id,
        "default_branch": ws.default_branch,
        "last_seen_sha": ws.monitoring.get("upstream_last_sha"),
        "commits": commits,
    }


@app.get("/api/workspaces/{workspace_id}/issues")
async def list_workspace_issues(workspace_id: str):
    """List open GitHub issues for the workspace via gh CLI."""
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import list_issues
    try:
        return {"issues": list_issues(ws)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/workspaces/{workspace_id}/prs")
async def list_workspace_prs(workspace_id: str):
    """List open GitHub pull requests for the workspace via gh CLI."""
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import list_prs
    try:
        return {"prs": list_prs(ws)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/workspaces/{workspace_id}/ci")
async def workspace_ci_status(workspace_id: str, branch: str):
    """GitHub Actions status for a specific branch on the workspace."""
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import ci_status_for_branch
    try:
        return {"runs": ci_status_for_branch(ws, branch)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/workspaces/{workspace_id}/push")
async def push_workspace_branch(workspace_id: str, body: PushBranchBody):
    """Push a worktree branch upstream.

    Sensitive action --- the UI must confirm with the user before calling
    this. Auth is the host user's existing git config / SSH agent; Loki
    never handles credentials.
    """
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import push_branch
    try:
        out = push_branch(ws, body.branch, remote=body.remote)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "pushed", "branch": body.branch, "output": out}


@app.post("/api/workspaces/{workspace_id}/pr")
async def create_workspace_pr(workspace_id: str, body: CreatePRBody):
    """Create a pull request on the workspace via gh CLI.

    Sensitive action --- the UI must confirm with the user before calling
    this. Returns the URL of the created PR.
    """
    from src.workspace.workspace_store import get_workspace_store
    ws = get_workspace_store().get(workspace_id)
    if not ws:
        raise HTTPException(
            status_code=404, detail=f"Workspace not found: {workspace_id}")
    from src.workspace.gh_adapter import create_pr
    try:
        url = create_pr(
            ws, body.branch, body.title, body.body, base=body.base)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "opened", "url": url}



# --- Scheduler API ---

def _job_to_dict(job) -> dict:
    return {
        "id": job.id,
        "owner": job.owner,
        "creator": job.creator,
        "name": job.name,
        "description": job.description,
        "trigger_type": job.trigger_type,
        "trigger_spec": job.trigger_spec,
        "next_run_at": job.next_run_at,
        "last_run_at": job.last_run_at,
        "run_count": job.run_count,
        "max_runs": job.max_runs,
        "enabled": bool(job.enabled),
        "action_type": job.action_type,
        "action_payload": job.action_payload,
        "generation": job.generation,
        "created_at": job.created_at,
        "metadata": job.metadata,
    }


@app.get("/api/scheduler/jobs")
async def list_scheduled_jobs(
    owner: str | None = None,
    enabled: bool | None = None,
    creator: str | None = None,
):
    """List scheduled jobs, optionally filtered."""
    runtime = get_runtime()
    jobs = runtime.scheduler.list(owner=owner, enabled=enabled, creator=creator)
    return {"jobs": [_job_to_dict(j) for j in jobs]}


@app.get("/api/scheduler/jobs/{job_id}")
async def get_scheduled_job(job_id: str):
    runtime = get_runtime()
    job = runtime.scheduler.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _job_to_dict(job)


@app.post("/api/scheduler/jobs")
async def create_scheduled_job(body: ScheduleJobCreate):
    from src.scheduler.triggers import TriggerParseError
    from src.skills.scheduler_skill import SchedulerGuardrailError
    runtime = get_runtime()
    try:
        job = runtime.scheduler.schedule(
            name=body.name,
            trigger=body.trigger,
            owner=body.owner,
            description=body.description,
            action_type=body.action_type,
            action_payload=body.action_payload,
            creator=body.creator,
            max_runs=body.max_runs,
            metadata=body.metadata,
        )
    except TriggerParseError as e:
        raise HTTPException(status_code=400, detail=f"bad trigger: {e}")
    except SchedulerGuardrailError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _job_to_dict(job)


@app.patch("/api/scheduler/jobs/{job_id}")
async def update_scheduled_job(job_id: str, body: ScheduleJobUpdate):
    from src.scheduler.triggers import TriggerParseError
    from src.skills.scheduler_skill import SchedulerGuardrailError
    runtime = get_runtime()
    if runtime.scheduler.get(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    # Handle enabled flag via pause/resume so next_run_at is recomputed.
    if body.enabled is not None:
        if body.enabled:
            runtime.scheduler.resume(job_id)
        else:
            runtime.scheduler.pause(job_id)
    try:
        job = runtime.scheduler.update(
            job_id,
            name=body.name,
            description=body.description,
            trigger=body.trigger,
            action_payload=body.action_payload,
            max_runs=body.max_runs,
            metadata=body.metadata,
        )
    except TriggerParseError as e:
        raise HTTPException(status_code=400, detail=f"bad trigger: {e}")
    except SchedulerGuardrailError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _job_to_dict(job)


@app.delete("/api/scheduler/jobs/{job_id}")
async def delete_scheduled_job(job_id: str):
    runtime = get_runtime()
    if not runtime.scheduler.cancel(job_id):
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return {"status": "deleted"}


@app.get("/api/scheduler/events")
async def stream_scheduler_events(cursor: int = 0):
    """SSE stream of global scheduler events.

    Emits schedule_created / schedule_updated / schedule_cancelled /
    schedule_fired / schedule_completed for all jobs across all
    sessions. The client filters by owner. Supports reconnection via
    ?cursor=N — the bus uses absolute cursors that survive buffer
    trimming.
    """
    bus = get_scheduler_bus()

    async def event_generator():
        idx = cursor
        async for event in bus.iterate(from_cursor=idx):
            idx += 1
            yield event.to_sse()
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


@app.post("/api/scheduler/preview")
async def preview_schedule_trigger(body: SchedulePreviewBody):
    """Parse a trigger spec without creating a job. Returns the trigger
    type, canonical form, and the next 3 fire times (unix ts), or a
    400 with the parse error.
    """
    from src.scheduler.triggers import (
        CronTrigger,
        IntervalTrigger,
        OnceTrigger,
        TriggerParseError,
        parse_trigger,
    )
    import time as _time
    now = int(_time.time())
    try:
        trig = parse_trigger(body.trigger, now_unix=now)
    except TriggerParseError as e:
        raise HTTPException(status_code=400, detail=f"bad trigger: {e}")
    # Compute next 3 fire times by repeatedly asking the trigger for
    # "next after". For one-shots the second call returns None.
    fires: list[int] = []
    cur = now
    for _ in range(3):
        nxt = trig.next_after(cur)
        if nxt is None:
            break
        fires.append(nxt)
        cur = nxt
    return {
        "trigger_type": trig.kind,
        "canonical": trig.canonical(),
        "next_fires": fires,
    }


@app.get("/api/sessions/{session_id}/deferred")
async def get_session_deferred(session_id: str):
    """Return the session's loki_deferred backlog. Each entry has
    the shape {agent, task} written by Loki's planner."""
    runtime = get_runtime()
    mem = runtime._get_memory()
    key = runtime._ctx_key("loki_deferred", session_id)
    entries = mem.get(key, []) or []
    return {"deferred": entries}


@app.post("/api/scheduler/promote-defer")
async def promote_defer_endpoint(body: PromoteDeferBody):
    """Promote a session's defer backlog entry into a scheduled job.

    Defer entries don't have a trigger; this endpoint gives one and
    moves the entry from the backlog into the scheduler.
    """
    from src.scheduler.triggers import TriggerParseError
    from src.skills.scheduler_skill import SchedulerGuardrailError
    runtime = get_runtime()
    try:
        job = runtime.promote_defer_to_schedule(
            session_id=body.session_id,
            defer_index=body.defer_index,
            trigger=body.trigger,
            name=body.name,
            action_type=body.action_type,
        )
    except IndexError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except TriggerParseError as e:
        raise HTTPException(status_code=400, detail=f"bad trigger: {e}")
    except SchedulerGuardrailError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _job_to_dict(job)


# --- Root Mode API endpoints ---

@app.get("/api/signals")
async def get_signals(since: float = 0, severity: str = None,
                      systemic_only: bool = False, limit: int = 100):
    """Query signal bus for agent signals (root mode observability)."""
    from src.runtime.signal_bus import get_signal_bus
    bus = get_signal_bus()
    return {
        "signals": bus.to_dict_list(since=since, limit=limit,
                                     severity=severity,
                                     systemic_only=systemic_only),
        "summary": bus.get_summary(),
    }


@app.get("/api/system/health")
async def get_system_health():
    """Return system metrics for root mode dashboard."""
    import shutil

    health = {"timestamp": time.time()}

    # CPU load
    try:
        load = os.getloadavg()
        cpu_count = os.cpu_count() or 1
        health["cpu"] = {
            "load_1m": round(load[0], 2),
            "load_5m": round(load[1], 2),
            "load_15m": round(load[2], 2),
            "cores": cpu_count,
            "utilization_pct": round((load[0] / cpu_count) * 100, 0),
        }
    except (OSError, AttributeError):
        health["cpu"] = None

    # Disk
    try:
        usage = shutil.disk_usage("/")
        health["disk"] = {
            "total_gb": round(usage.total / (1024**3), 1),
            "free_gb": round(usage.free / (1024**3), 1),
            "used_pct": round(((usage.total - usage.free) / usage.total) * 100, 0),
        }
    except Exception:
        health["disk"] = None

    # Memory (macOS vm_stat)
    try:
        import subprocess
        result = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            page_size = 16384
            free_pages = active_pages = inactive_pages = wired_pages = 0
            for line in result.stdout.split("\n"):
                if "page size" in line.lower():
                    try:
                        page_size = int(''.join(c for c in line if c.isdigit()))
                    except ValueError:
                        pass
                if "Pages free:" in line:
                    free_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages active:" in line:
                    active_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages inactive:" in line:
                    inactive_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages wired" in line:
                    wired_pages = int(line.split(":")[1].strip().rstrip("."))
            total_pages = free_pages + active_pages + inactive_pages + wired_pages
            if total_pages > 0:
                health["memory"] = {
                    "used_pct": round(((active_pages + wired_pages) / total_pages) * 100, 0),
                    "available_gb": round((free_pages + inactive_pages) * page_size / (1024**3), 1),
                }
            else:
                health["memory"] = None
        else:
            health["memory"] = None
    except Exception:
        health["memory"] = None

    # Spawner state
    try:
        from src.runtime.agent_spawner import get_spawner
        spawner = get_spawner()
        health["spawner"] = {
            "active": len(spawner._active) if hasattr(spawner, '_active') else 0,
            "max_in_process": getattr(spawner, 'max_in_process', 4),
            "max_subprocess": getattr(spawner, 'max_subprocess', 2),
        }
    except Exception:
        health["spawner"] = None

    # LLM provider health (Tier 3.4)
    try:
        from src.runtime.provider_health import ProviderHealthRegistry
        health["llm_providers"] = ProviderHealthRegistry.get_instance().get_status()
    except Exception:
        health["llm_providers"] = None

    # Active pipeline tasks
    runtime = get_runtime()
    health["active_tasks"] = len(runtime._active_tasks)
    health["proactivity"] = runtime.proactivity

    # Reflection count (heuristic, no LLM, fast)
    try:
        from src.reflection.engine import analyze as reflection_analyze
        reflections = reflection_analyze()
        health["reflections"] = len(reflections)
    except Exception:
        health["reflections"] = 0

    return health


@app.get("/api/system/llm-diagnostics")
async def get_llm_diagnostics():
    """Return detailed LLM provider diagnostics: round-robin state, token budgets, latency, health."""
    try:
        from src.runtime.provider_health import ProviderHealthRegistry
        return ProviderHealthRegistry.get_instance().get_diagnostics()
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/system/connection-mode")
async def set_connection_mode(body: dict):
    """Switch connection mode. Body: {"mode": "balanced|performance|endurance|grind"}"""
    mode = body.get("mode", "").strip()
    if not mode:
        from src.runtime.provider_health import ProviderHealthRegistry
        return ProviderHealthRegistry.get_instance().get_connection_mode()
    try:
        from src.runtime.provider_health import ProviderHealthRegistry
        active = ProviderHealthRegistry.get_instance().set_connection_mode(mode)
        return {"ok": True, "mode": active, **ProviderHealthRegistry.get_instance().get_connection_mode()}
    except ValueError as e:
        return {"ok": False, "error": str(e)}


@app.get("/api/system/connection-mode")
async def get_connection_mode():
    """Return current connection mode and available modes."""
    from src.runtime.provider_health import ProviderHealthRegistry, CONNECTION_MODES
    current = ProviderHealthRegistry.get_instance().get_connection_mode()
    current["available_modes"] = {k: v["description"] for k, v in CONNECTION_MODES.items()}
    return current


@app.post("/api/analyst/run")
async def run_analyst(body: dict):
    """Run the Analyst agent and return its report."""
    scope = body.get("scope", "full")
    query = body.get("query", "")

    def _run():
        from src.agents.analyst import AnalystAgent
        from src.runtime.signal_bus import get_signal_bus
        from src.runtime.llm_provider import LLMProvider
        provider = LLMProvider()
        analyst = AnalystAgent(signal_bus=get_signal_bus(), llm=provider.get_task_llm(query))
        return analyst.analyze(query=query, scope=scope)

    report = await asyncio.to_thread(_run)
    return {"report": report, "timestamp": time.time(), "scope": scope}


@app.get("/api/agents/detail")
async def get_agents_detail():
    """Per-agent detailed status with timing and signal data."""
    runtime = get_runtime()
    from src.memory.simple_memory import memory
    from src.runtime.signal_bus import get_signal_bus

    agent_names = ["loki", "planner", "researcher", "architect", "coder", "tester", "executor", "learner"]
    agent_colors = {
        "loki": "#d29922", "planner": "#58a6ff", "researcher": "#bc8cff",
        "architect": "#f78166", "coder": "#3fb950", "tester": "#f85149",
        "executor": "#f0883e", "learner": "#79c0ff",
    }
    agent_roles = {
        "loki": "Orchestrator", "planner": "Coordinator", "researcher": "Deep Research",
        "architect": "Focus Design", "coder": "Code Gen", "tester": "Validation",
        "executor": "Execution", "learner": "Knowledge Extraction",
    }

    task_history = memory.get("task_history", [])
    signal_bus = get_signal_bus()
    all_signals = signal_bus.get_signals()
    has_active = bool(runtime._active_tasks)

    agents = []
    for name in agent_names:
        # Task participation
        tasks_involved = [t for t in task_history
                          if name in t.get("agents", "").lower()]
        task_count = len(tasks_involved)
        failed_count = sum(1 for t in tasks_involved
                          if t.get("status") == "failed")

        # Timing
        durations = []
        for t in tasks_involved:
            try:
                parts = t.get("time", "").split(":")
                if len(parts) == 3:
                    durations.append(int(parts[0])*3600 + int(parts[1])*60 + int(parts[2]))
            except (ValueError, IndexError):
                pass
        avg_dur = (sum(durations) / len(durations)) if durations else 0

        # Signals from this agent
        agent_signals = [s for s in all_signals if s.source_agent == name]
        signal_count = len(agent_signals)
        critical_signals = sum(1 for s in agent_signals
                              if s.severity in ("critical", "high"))

        agents.append({
            "name": name.title(),
            "key": name,
            "role": agent_roles.get(name, "Agent"),
            "color": agent_colors.get(name, "#8b949e"),
            "status": "busy" if has_active else "idle",
            "tasks": task_count,
            "failed": failed_count,
            "avg_duration_s": round(avg_dur, 1),
            "signals": signal_count,
            "critical_signals": critical_signals,
            "lastActive": "now" if has_active else "idle",
        })

    return {"agents": agents}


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
        {"name": "Executor", "role": "Execution", "color": "#f0883e"},
        {"name": "Learner", "role": "Knowledge Extraction", "color": "#79c0ff"},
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

    # focus_019 inc.3 — surface the cumulative token counter + context
    # window so the StatusLine can render a compact budget meter.
    llm_stats = memory.get("llm_stats", {}) or {}
    model_name = llm_stats.get("model", "")
    try:
        from src.utils.llm_utils import context_window_for
        window = context_window_for(model_name)
    except Exception:
        window = 0

    return {
        "conversations": len(loki_history) // 2,  # Each turn is 2 entries (human + assistant)
        "loki_notes": len(loki_notes),
        "vector_entries": vector_entries,
        "last_result": last_result,
        "tokens": {
            "total": int(llm_stats.get("total_tokens") or 0),
            "last_prompt": int(llm_stats.get("last_prompt_tokens") or 0),
            "last_completion": int(llm_stats.get("last_completion_tokens") or 0),
            "calls": int(llm_stats.get("calls") or 0),
            "model": model_name,
            "context_window": window,
        },
    }


@app.get("/api/tasks/history")
async def get_tasks_history():
    """Return task history from memory."""
    from src.memory.simple_memory import memory
    tasks = memory.get("task_history", [])
    # Return most recent first, limit to 50
    return {"tasks": list(reversed(tasks[-50:]))}


@app.get("/api/async/tasks")
async def list_async_tasks():
    """List all async tasks."""
    from src.agents.assistant.async_runtime import get_async_task_manager
    manager = get_async_task_manager()
    tasks = manager.list_tasks()

    return {
        "tasks": [{
            "task_id": task.task_id,
            "status": task.status.value,
            "progress": task.progress,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "user_input": task.user_input[:100] + "..." if len(task.user_input) > 100 else task.user_input
        } for task in tasks]
    }


@app.get("/api/async/tasks/{task_id}")
async def get_async_task_status(task_id: str):
    """Get status of a specific async task."""
    from src.agents.assistant.async_runtime import get_async_task_manager
    manager = get_async_task_manager()

    task = manager.get_task_status(task_id)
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


@app.delete("/api/async/tasks/{task_id}")
async def cancel_async_task(task_id: str):
    """Cancel an async task."""
    from src.agents.assistant.async_runtime import get_async_task_manager
    manager = get_async_task_manager()

    success = manager.cancel_task(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or already completed")

    return {"success": True, "message": f"Task {task_id[:8]}... cancelled"}


@app.get("/api/async/tasks/sse")
async def async_tasks_sse(request: Request):
    """Server-Sent Events endpoint for real-time async task updates."""
    from src.agents.assistant.async_runtime import get_async_task_manager
    manager = get_async_task_manager()

    async def event_stream():
        last_id = 0
        while True:
            # Check for new updates
            tasks = manager.list_tasks()
            current_id = hash(frozenset(task.task_id for task in tasks))

            if current_id != last_id:
                yield {
                    "data": json.dumps([{
                        "task_id": task.task_id,
                        "status": task.status.value,
                        "progress": task.progress,
                        "updated_at": task.updated_at
                    } for task in tasks])
                }
                last_id = current_id

            await asyncio.sleep(1)

            # Check if client disconnected
            if await request.is_disconnected():
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Dashboard route — serve from ui/public or out/
# ── Browser automation (Chrome extension bridge) ────────────────────

_browser_skill = None

def _get_browser():
    global _browser_skill
    if _browser_skill is None:
        from src.skills.browser_skill import get_browser_skill
        _browser_skill = get_browser_skill()
    return _browser_skill


@app.post("/api/browser/action")
async def browser_action(body: BrowserAction):
    """Execute a browser action via the Chrome extension."""
    skill = _get_browser()
    method = getattr(skill, body.action, None)
    if method is None:
        raise HTTPException(status_code=400, detail=f"Unknown browser action: {body.action}")
    try:
        result = method(**body.params)
        return result
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/browser/status")
async def browser_status():
    """Check if the Chrome extension native host is reachable."""
    skill = _get_browser()
    try:
        result = skill.ping()
        return {"connected": result.get("ok", False)}
    except Exception as e:
        return {"connected": False, "error": str(e)}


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


# --- LaTeX compilation endpoint ---

@app.post("/api/latex/compile")
async def compile_latex(body: dict):
    """Compile LaTeX source to PDF using latex.ytotech.com API."""
    import httpx

    source = body.get("source", "")
    if not source:
        raise HTTPException(status_code=400, detail="Missing 'source' field")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://latex.ytotech.com/builds/sync",
                json={
                    "compiler": "pdflatex",
                    "resources": [{"main": True, "content": source}],
                },
            )
        if resp.status_code == 201:
            import base64
            pdf_b64 = base64.b64encode(resp.content).decode()
            return {"status": 0, "pdf_base64": pdf_b64}
        else:
            return {
                "status": 1,
                "log": resp.text[:2000],
            }
    except Exception as e:
        return {"status": -1, "log": f"Compilation service error: {e}"}


# --- Voice transcription (cascading Whisper providers) ---

# Provider cascade: try each in order until one works.
# All use OpenAI-compatible /audio/transcriptions endpoint.
_WHISPER_PROVIDERS = [
    {
        "name": "Groq",
        "env_key": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "whisper-large-v3-turbo",
    },
    {
        "name": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "base_url": None,  # default
        "model": "whisper-1",
    },
    {
        "name": "OpenRouter",
        "env_key": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/whisper-1",
    },
]


def _get_whisper_client():
    """Return (OpenAI_client, model_name, provider_name) for the first
    available Whisper provider, or raise if none are configured."""
    from openai import OpenAI

    for p in _WHISPER_PROVIDERS:
        key = os.getenv(p["env_key"], "")
        if not key:
            continue
        kwargs = {"api_key": key}
        if p["base_url"]:
            kwargs["base_url"] = p["base_url"]
        try:
            client = OpenAI(**kwargs)
            return client, p["model"], p["name"]
        except Exception as e:
            print(f"[Transcribe] {p['name']} client init failed: {e}")
            continue

    configured = [p["env_key"] for p in _WHISPER_PROVIDERS]
    raise RuntimeError(
        f"No Whisper provider configured. Set one of: {', '.join(configured)} "
        f"in your .env file. Groq is free: https://console.groq.com"
    )


@app.post("/api/transcribe")
async def transcribe_audio(request: Request):
    """Transcribe an audio blob via Whisper (Groq → OpenAI → OpenRouter).

    Accepts raw audio (webm/ogg from MediaRecorder) as the request body.
    Returns {"text": "transcribed words", "provider": "Groq"}.
    """
    import tempfile

    body = await request.body()
    if not body or len(body) < 100:
        raise HTTPException(status_code=400, detail="Empty or too-short audio body")

    content_type = request.headers.get("content-type", "audio/webm")
    ext = ".webm"
    if "ogg" in content_type:
        ext = ".ogg"
    elif "mp4" in content_type or "m4a" in content_type:
        ext = ".m4a"
    elif "wav" in content_type:
        ext = ".wav"

    try:
        client, model, provider = _get_whisper_client()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        # Pass as a tuple (filename, bytes, content_type) — the OpenAI SDK
        # rejects tempfile._TemporaryFileWrapper but accepts this form.
        file_tuple = (f"audio{ext}", body, content_type)
        transcription = client.audio.transcriptions.create(
            model=model,
            file=file_tuple,
        )
        print(f"[Transcribe] {provider}/{model}: \"{transcription.text[:80]}\"")
        return {"text": transcription.text, "provider": provider}
    except Exception as e:
        print(f"[Transcribe] {provider}/{model} failed: {e}")
        raise HTTPException(status_code=502, detail=f"{provider} transcription failed: {e}")


# Serve built Svelte app in production
if UI_DIST.exists():
    app.mount("/", StaticFiles(directory=str(UI_DIST), html=True), name="ui")
