# src/memory/simple_memory.py
"""SimpleMemory — Foci persistent memory (now with auto-prune)
ALL file I/O (mkdir, read, write, JSON, migration) goes through src.skills.file_skill.py.
NEW: prune_duplicates() for automatic hygiene after research runs.
"""
from pathlib import Path
from typing import Any, Optional
from src.skills.file_skill import get_file_skill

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
        self.file_skill = get_file_skill()
        self._migrate_if_needed()
        
        if not self.file_skill.read_json("memory.json", "data"):
            self.file_skill.write_json("memory.json", {}, "data")
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def _migrate_if_needed(self):
        data = self.file_skill.read_json("memory.json", "data")
        if isinstance(data, list):
            print(f"🔄 [SimpleMemory] Migrating legacy list → KV structure")
            new_data = {
                "messages": data,
                "llm_stats": {"calls": 0, "model": "gpt-3.5-turbo", "total_tokens": 0}
            }
            self.file_skill.write_json("memory.json", new_data, "data")
            print(f"✅ Migration complete — {len(data)} messages moved")

    def set(self, key: str, data: Any):
        try:
            mem = self.file_skill.read_json("memory.json", "data")
            mem[str(key)] = data
            self.file_skill.write_json("memory.json", mem, "data")
            
            if key == "messages":
                print(f"💾 [SimpleMemory] Saved {len(data)} messages to memory.json")
            elif key == "llm_stats":
                print(f"💾 [SimpleMemory] Saved LLM stats: {data.get('calls', 0)} calls")
        except Exception as e:
            print(f"❌ [SimpleMemory] Save failed for {key}: {e}")
            self.file_skill.write_json("memory.json", {str(key): data}, "data")

    def get(self, key: str, default: Any = None) -> Any:
        try:
            mem = self.file_skill.read_json("memory.json", "data")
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

# Global singleton
memory = SimpleMemory()