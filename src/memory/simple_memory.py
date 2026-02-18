"""Foci SimpleMemory — Persistent JSON key-value store (Singleton pattern)
Aligned with project.txt: deep long-term memory for PA + agents.
Original store/retrieve preserved + set/get + singleton (fixes multiple inits).
"""

import json
from pathlib import Path
from typing import Any, Optional

class SimpleMemory:
    _instance: Optional["SimpleMemory"] = None

    def __new__(cls, path: str = "data/memory.json"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, path: str = "data/memory.json"):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w") as f:
                json.dump({}, f, indent=2)
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def set(self, key: str, data: Any):
        """Alias for store — used by PARuntime."""
        with open(self.path, "r+") as f:
            mem = json.load(f)
            mem[str(key)] = data
            f.seek(0)
            json.dump(mem, f, indent=2)
            f.truncate()

    def get(self, key: str, default: Any = None) -> Any:
        """Alias for retrieve with safe default — used by tester_node etc."""
        try:
            with open(self.path, "r") as f:
                mem = json.load(f)
                return mem.get(str(key), default)
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    # Original names kept for backward compatibility
    store = set
    retrieve = get


# Global singleton (used everywhere)
memory = SimpleMemory()