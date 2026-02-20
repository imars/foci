# src/memory/simple_memory.py
"""SimpleMemory — Foci persistent memory (now 100% delegated to FileSkill)
ALL file I/O (mkdir, read, write, JSON, migration) goes through src.skills.file_skill.py.
Preserves exact original singleton, migration, set/get, print banners, and behavior.
"""
from pathlib import Path
from typing import Any, Optional
from src.skills.file_skill import get_file_skill  # ← ALL file ops delegated here (src.skills per your note)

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
        self.path = Path(path)  # still keep for legacy compatibility
        self.file_skill = get_file_skill()  # ← centralised skill
        self._migrate_if_needed()
        
        if not self.file_skill.read_json("memory.json", "data"):
            self.file_skill.write_json("memory.json", {}, "data")
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def _migrate_if_needed(self):
        data = self.file_skill.read_json("memory.json", "data")
        if isinstance(data, list):  # legacy list format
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

    store = set
    retrieve = get

# Global singleton
memory = SimpleMemory()
