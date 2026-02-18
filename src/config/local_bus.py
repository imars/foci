"""Foci LocalBus — ZeroMQ pub/sub for swarm coordination
Aligned with project.txt: Local Swarm, progress emissions (heartbeats, states, success signaling),
mDNS-ready, event-driven dependency activation.
Original implementation preserved + general emit() for pa_runtime.py.
"""

import zmq
import threading
import json
from typing import Dict

class LocalBus:
    def __init__(self):
        self.context = zmq.Context()
        self.pub = self.context.socket(zmq.PUB)
        self.pub.bind("tcp://*:5555")  # Pub for progress
        self.sub_thread = threading.Thread(target=self._subscribe, daemon=True)
        self.sub_thread.start()
        print("✅ LocalBus started — publishing on tcp://*:5555")

    def emit_progress(self, task_id, state, message):
        """Original emit_progress method — untouched."""
        payload = json.dumps({"task_id": task_id, "state": state, "message": message})
        self.pub.send_string(payload)

    def emit(self, event_type: str, payload: Dict):
        """General emit used by pa_runtime.py (task_started, progress, success).
        Preserves original emit_progress as alias for backward compatibility."""
        full_payload = {"event": event_type, **payload}
        self.pub.send_string(json.dumps(full_payload))

        # Optional: also call original emit_progress for existing subscribers
        if event_type == "progress":
            task_id = payload.get("focus_id", "unknown")
            state = payload.get("status", "unknown")
            message = payload.get("role", "")
            self.emit_progress(task_id, state, message)

    def _subscribe(self):
        """Original subscriber thread — untouched (MVP: ready for dependency handling)."""
        sub = self.context.socket(zmq.SUB)
        sub.connect("tcp://localhost:5555")
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        while True:
            try:
                msg = sub.recv_string()
                # Handle events (e.g., success signal → activate dependent)
                # MVP: Add sqlite insert for persistence
                print(f"[LocalBus] Received: {msg[:200]}...")
            except Exception:
                break

# ── Global singleton (used by pa_runtime.py) ───────────────────────────────
local_bus = LocalBus()

# ── Standalone smoke test ───────────────────────────────────────────────────
if __name__ == "__main__":
    local_bus.emit("task_started", {"focus_id": "test-123", "query": "hello"})
    local_bus.emit("progress", {"role": "planner", "focus_id": "test-123", "status": "thinking"})
    local_bus.emit("success", {"focus_id": "test-123", "artifact": "verified"})
    print("✅ LocalBus smoke test complete")