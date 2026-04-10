# src/memory/simple_memory.py
"""SimpleMemory — Foci persistent memory (now with auto-prune + slate support)
ALL file I/O (mkdir, read, write, JSON, migration) goes through src.skills.file_skill.py.
Slate support: paths derived from src.config.slate at init time.
"""
import threading
from pathlib import Path
from typing import Any, Optional
from src.skills.file_skill import get_file_skill


class SimpleMemory:
    _instance: Optional["SimpleMemory"] = None

    def __new__(cls, path: str | None = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, path: str | None = None):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self._lock = threading.Lock()
        from src.config.slate import slate_data_dir
        data_dir = slate_data_dir()
        self._data_dir = str(data_dir)
        self._filename = "memory.json"
        self.path = data_dir / self._filename
        self.file_skill = get_file_skill()
        self._migrate_if_needed()

        if not self.file_skill.read_json(self._filename, self._data_dir):
            self.file_skill.write_json(self._filename, {}, self._data_dir)
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def _migrate_if_needed(self):
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if isinstance(data, list):
            print(f"🔄 [SimpleMemory] Migrating legacy list → KV structure")
            new_data = {
                "messages": data,
                "llm_stats": {"calls": 0, "model": "gpt-3.5-turbo", "total_tokens": 0}
            }
            self.file_skill.write_json(self._filename, new_data, self._data_dir)
            print(f"✅ Migration complete — {len(data)} messages moved")

    def set(self, key: str, data: Any):
        with self._lock:
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir)
                mem[str(key)] = data
                self.file_skill.write_json(self._filename, mem, self._data_dir)

                if key == "messages":
                    print(f"💾 [SimpleMemory] Saved {len(data)} messages to memory.json")
                elif key == "llm_stats":
                    print(f"💾 [SimpleMemory] Saved LLM stats: {data.get('calls', 0)} calls")
            except Exception as e:
                print(f"❌ [SimpleMemory] Save failed for {key}: {e}")
                self.file_skill.write_json(self._filename, {str(key): data}, self._data_dir)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir)
                value = mem.get(str(key), default)
                if key == "messages" and isinstance(value, list):
                    print(f"📖 [SimpleMemory] Loaded {len(value)} messages")
                elif key == "llm_stats":
                    print(f"📖 [SimpleMemory] Loaded LLM stats: {value.get('calls', 0)} calls")
                return value
            except Exception:
                return default

    def add_message(self, message: Any):
        try:
            messages = self.get("messages", [])
            if not isinstance(messages, list):
                messages = []
            if hasattr(message, "content"):
                msg_dict = {
                    "type": type(message).__name__.replace("Message", "").lower(),
                    "content": getattr(message, "content", str(message)),
                    "additional_kwargs": getattr(message, "additional_kwargs", {}),
                }
            else:
                msg_dict = message if isinstance(message, dict) else {"content": str(message), "type": "unknown"}
            messages.append(msg_dict)
            self.set("messages", messages)
            print(f"💾 [SimpleMemory] Added 1 message (total now: {len(messages)})")
        except Exception as e:
            print(f"❌ [SimpleMemory] add_message failed: {e}")

    def prune_duplicates(self):
        """Remove exact duplicate messages (keep newest copy). Called automatically after every research run."""
        try:
            messages = self.get("messages", [])
            if not messages:
                return
            original_count = len(messages)
            unique = []
            seen = set()
            for m in reversed(messages):
                key = str(m.get("content", m))[:300]  # fuzzy-safe key
                if key not in seen:
                    seen.add(key)
                    unique.append(m)
            cleaned = list(reversed(unique))
            self.set("messages", cleaned)
            new_count = len(cleaned)
            if new_count < original_count:
                print(f"🧹 [SimpleMemory] Auto-pruned {original_count - new_count} duplicates → {new_count} messages kept")
            return new_count
        except Exception as e:
            print(f"⚠️ Auto-prune failed: {e}")
            return None

    store = set
    retrieve = get


# Lazy singleton factory (matches VectorMemory/DbSkill pattern)
_memory_instance: Optional["SimpleMemory"] = None


def get_memory() -> SimpleMemory:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = SimpleMemory()
    return _memory_instance


# PEP 562 module-level __getattr__ for backward compatibility:
# `from src.memory.simple_memory import memory` resolves lazily.
def __getattr__(name):
    if name == "memory":
        return get_memory()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
