"""Foci SimpleMemory — Persistent JSON key-value store
Aligned with project.txt: deep long-term memory for PA + agents.
Original implementation preserved + set/get for pa_runtime compatibility.
"""

import json
import os
from pathlib import Path

class SimpleMemory:
    def __init__(self, path='data/memory.json'):
        self.path = Path(path)
        # Ensure data/ directory exists
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, 'w') as f:
                json.dump({}, f)
        print(f"✅ SimpleMemory initialized at {self.path}")

    def store(self, key, data):
        """Original store method — untouched."""
        with open(self.path, 'r+') as f:
            mem = json.load(f)
            mem[str(key)] = data
            f.seek(0)
            json.dump(mem, f, indent=2)
            f.truncate()

    def retrieve(self, key):
        """Original retrieve method — untouched."""
        try:
            with open(self.path, 'r') as f:
                mem = json.load(f)
                return mem.get(str(key))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    # ── Added for pa_runtime.py & tester_node compatibility ─────────────────
    def set(self, key, data):
        """Alias for store — used by PARuntime.add_task()"""
        self.store(key, data)

    def get(self, key, default=None):
        """Alias for retrieve with safe default — used by tester_node etc."""
        result = self.retrieve(key)
        return result if result is not None else default

# ── Standalone smoke test ───────────────────────────────────────────────────
if __name__ == "__main__":
    mem = SimpleMemory()
    mem.set("test_key", {"hello": "foci"})
    print("Retrieved:", mem.get("test_key"))
    print("get with default:", mem.get("missing", "DEFAULT"))