"""Foci LocalBus — ZeroMQ pub/sub for swarm coordination
Aligned with project.txt: Local Swarm, progress emissions, mDNS-ready.
Original code preserved + singleton + port fallback to fix "Address already in use".
"""

import zmq
import threading
import json
import atexit
import os
from typing import Dict, Optional
from pathlib import Path

import yaml

# ── Load config for port (optional) ──────────────────────────────────────────
CONFIG_PATH = Path("config.yaml")
DEFAULT_PORT = 5555
if CONFIG_PATH.exists():
    try:
        with open(CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
            DEFAULT_PORT = cfg.get("local_bus", {}).get("port", 5555)
    except Exception:
        pass

class LocalBus:
    """Singleton LocalBus — only one instance ever."""
    _instance: Optional["LocalBus"] = None
    _port = DEFAULT_PORT

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.context = zmq.Context()
        self.pub = self.context.socket(zmq.PUB)
        self._bind_with_fallback()

        self.sub_thread = threading.Thread(target=self._subscribe, daemon=True)
        self.sub_thread.start()

        print(f"✅ LocalBus singleton started — publishing on tcp://*:{self._port}")

        # Cleanup on exit
        atexit.register(self._cleanup)

    def _bind_with_fallback(self):
        """Try ports until one is free (fixes Address already in use)."""
        for offset in range(20):  # try up to 20 ports
            port = self._port + offset
            try:
                self.pub.bind(f"tcp://*:{port}")
                self._port = port
                return
            except zmq.ZMQError as e:
                if "Address already in use" in str(e):
                    continue
                raise
        raise RuntimeError("Could not find a free port for LocalBus (tried 5555-5574)")

    def emit_progress(self, task_id, state, message):
        """Original method — 100% untouched."""
        payload = json.dumps({"task_id": task_id, "state": state, "message": message})
        self.pub.send_string(payload)

    def emit(self, event_type: str, payload: Dict):
        """General emit used by pa_runtime.py — unchanged API."""
        full_payload = {"event": event_type, **payload}
        self.pub.send_string(json.dumps(full_payload))

        # Optional backward compatibility with emit_progress
        if event_type == "progress":
            task_id = payload.get("focus_id", "unknown")
            state = payload.get("status", "unknown")
            message = payload.get("role", "")
            self.emit_progress(task_id, state, message)

    def _subscribe(self):
        """Original subscriber thread — untouched."""
        sub = self.context.socket(zmq.SUB)
        sub.connect(f"tcp://localhost:{self._port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        while True:
            try:
                msg = sub.recv_string()
                # Handle events (e.g., success signal → activate dependent)
                # MVP: Add sqlite insert for persistence
                print(f"[LocalBus] Received: {msg[:200]}...")
            except Exception:
                break

    def _cleanup(self):
        """Graceful shutdown — prevents port stuck on next run."""
        try:
            self.pub.close()
            self.context.term()
        except Exception:
            pass

# ── Global singleton (safe import anywhere) ─────────────────────────────────
local_bus = LocalBus()

# ── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    local_bus.emit("task_started", {"focus_id": "test-123", "query": "hello"})
    local_bus.emit("progress", {"role": "planner", "focus_id": "test-123", "status": "thinking"})
    local_bus.emit("success", {"focus_id": "test-123", "artifact": "verified"})
    print("✅ LocalBus smoke test complete")