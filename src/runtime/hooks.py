"""Pipeline hooks dispatcher (focus_013 increment 1).

Claude Code-style shell hooks for Foci's pipeline lifecycle. Config lives
under `hooks:` in config/config.yaml; each hook entry is a shell command
string that runs fire-and-forget on a dedicated thread with a bounded
timeout. Hook stdout and stderr are captured and emitted as AgentSignals
for later inspection in the Dash panel.

Supported events:
  - on_step_start     — dispatched on each agent_start event
  - on_tester_fail    — dispatched when the tester finishes with success=False
  - on_focus_complete — dispatched on task_complete (success or failure)
  - on_session_stop   — dispatched when a session is closed/cancelled

Default behaviour (no `hooks:` section in config): zero-cost no-op — the
dispatcher short-circuits before doing anything. When hooks are configured,
a hanging command is killed after HOOK_TIMEOUT_S so it cannot block the
pipeline. Hooks never mutate pipeline state; they only observe.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Bounded timeout per focus_013 inc.1 ship criterion: "a hanging hook never
# blocks the pipeline >10s". The non-negotiable is a ceiling, not a goal —
# individual hooks should finish in <1s for normal observability work.
HOOK_TIMEOUT_S = 10

_SUPPORTED_EVENTS = (
    "on_step_start",
    "on_tester_fail",
    "on_focus_complete",
    "on_session_stop",
)

# Cache the parsed hooks config so we don't re-read config.yaml per event.
_cached_config: Optional[Dict[str, List[str]]] = None
_config_lock = threading.Lock()


def _resolve_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def _load_hooks_config() -> Dict[str, List[str]]:
    """Read the `hooks:` block from config.yaml. Returns {} when absent.

    Each event maps to a list of shell-command strings. A single string
    value is promoted to a one-element list for convenience.
    """
    global _cached_config
    with _config_lock:
        if _cached_config is not None:
            return _cached_config
        path = _resolve_config_path()
        if not path.exists():
            _cached_config = {}
            return _cached_config
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except Exception:  # noqa: BLE001 — hook config load must never break boot
            _cached_config = {}
            return _cached_config
        raw = (data.get("hooks") or {})
        out: Dict[str, List[str]] = {}
        for event in _SUPPORTED_EVENTS:
            v = raw.get(event)
            if not v:
                continue
            if isinstance(v, str):
                out[event] = [v]
            elif isinstance(v, list):
                out[event] = [str(cmd) for cmd in v if isinstance(cmd, str)]
        _cached_config = out
        return out


def reset_cache_for_tests() -> None:
    """Invalidate the config cache so tests can exercise reloads."""
    global _cached_config
    with _config_lock:
        _cached_config = None


def _signal_result(event: str, cmd: str, rc: int, stdout: str, stderr: str,
                    elapsed_s: float, timed_out: bool) -> None:
    """Emit an AgentSignal so hook output surfaces in DashPanel."""
    try:
        from src.types.signals import AgentSignal
        from src.runtime.signal_bus import get_signal_bus
    except Exception:
        return
    severity = "high" if timed_out or rc != 0 else "low"
    title = f"hook {event}: {'timeout' if timed_out else f'exit {rc}'}"
    desc_parts = [f"cmd: {cmd}", f"elapsed: {elapsed_s:.2f}s"]
    if stdout.strip():
        desc_parts.append(f"stdout: {stdout.strip()[:300]}")
    if stderr.strip():
        desc_parts.append(f"stderr: {stderr.strip()[:300]}")
    try:
        sig = AgentSignal(
            signal_type="hook",
            severity=severity,
            source_agent="hooks",
            title=title,
            description="\n".join(desc_parts),
            context={"event": event, "cmd": cmd, "rc": rc,
                     "timed_out": timed_out, "elapsed_s": elapsed_s},
        )
        get_signal_bus().emit(sig)
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ [hooks] failed to emit signal: {exc}")


def _run_one(event: str, cmd: str, env: Dict[str, str]) -> None:
    """Run a single hook command, enforce timeout, capture output."""
    started = time.time()
    timed_out = False
    rc = -1
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=HOOK_TIMEOUT_S,
            env={**os.environ, **env},
        )
        rc = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    except Exception as exc:  # noqa: BLE001
        stderr = f"{type(exc).__name__}: {exc}"
    elapsed = time.time() - started
    _signal_result(event, cmd, rc, stdout, stderr, elapsed, timed_out)


def dispatch(event: str, context: Optional[Dict[str, Any]] = None,
             *, _sync: bool = False) -> List[threading.Thread]:
    """Fire any hooks registered for `event`.

    Returns the list of threads spawned (empty when no hooks are
    configured). When `_sync=True`, runs commands inline — exposed for
    unit tests only.
    """
    if event not in _SUPPORTED_EVENTS:
        return []
    cfg = _load_hooks_config()
    cmds = cfg.get(event) or []
    if not cmds:
        return []

    ctx = context or {}
    env: Dict[str, str] = {
        "FOCI_EVENT": event,
        "FOCI_TASK_ID": str(ctx.get("task_id") or ""),
        "FOCI_AGENT": str(ctx.get("agent") or ""),
        "FOCI_SESSION_ID": str(ctx.get("session_id") or ""),
    }
    if "phase" in ctx:
        env["FOCI_PHASE"] = str(ctx["phase"])
    if "success" in ctx:
        env["FOCI_SUCCESS"] = "1" if ctx["success"] else "0"

    threads: List[threading.Thread] = []
    for cmd in cmds:
        if _sync:
            _run_one(event, cmd, env)
            continue
        t = threading.Thread(
            target=_run_one, args=(event, cmd, env), daemon=True,
            name=f"hook-{event}",
        )
        t.start()
        threads.append(t)
    return threads


# Map PipelineEvent types → hook event names. Keeps the integration
# at runtime_wrapper tiny: just call `maybe_dispatch_from_event(evt)`.
_EVENT_TYPE_TO_HOOK = {
    "agent_start": "on_step_start",
    "task_complete": "on_focus_complete",
}


def maybe_dispatch_from_event(event_type: str, agent: str,
                              metadata: Dict[str, Any],
                              task_id: Optional[str] = None,
                              session_id: Optional[str] = None) -> None:
    """Translate a PipelineEvent into the corresponding hook dispatch.

    - agent_start → on_step_start (every node entry)
    - task_complete → on_focus_complete
    - agent_message with agent=tester, success=False → on_tester_fail
    Any other mapping is a no-op.
    """
    mapped = _EVENT_TYPE_TO_HOOK.get(event_type)
    ctx = {
        "agent": agent, "task_id": task_id, "session_id": session_id,
        **(metadata or {}),
    }
    if mapped:
        dispatch(mapped, ctx)
        return
    # Tester-fail: the tester_node emits agent_message with success=False.
    if (event_type == "agent_message" and agent == "tester"
            and metadata and metadata.get("success") is False):
        dispatch("on_tester_fail", ctx)
