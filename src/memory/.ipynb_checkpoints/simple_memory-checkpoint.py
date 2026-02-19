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
        
        self._migrate_if_needed()
        
        if not self.path.exists():
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=2, ensure_ascii=False)
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def _migrate_if_needed(self):
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                content = json.load(f)
            if isinstance(content, list):
                print(f"🔄 [SimpleMemory] Migrating legacy list → KV structure")
                new_data = {
                    "messages": content,
                    "llm_stats": {"calls": 0, "model": "gpt-3.5-turbo", "total_tokens": 0}
                }
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump(new_data, f, indent=2, ensure_ascii=False)
                print(f"✅ Migration complete — {len(content)} messages moved")
        except Exception:
            pass

    def set(self, key: str, data: Any):
        try:
            with open(self.path, "r+", encoding="utf-8") as f:
                content = f.read().strip()
                mem = json.loads(content) if content else {}
                f.seek(0)
                mem[str(key)] = data
                json.dump(mem, f, indent=2, ensure_ascii=False)
                f.truncate()
            
            if key == "messages":
                print(f"💾 [SimpleMemory] Saved {len(data)} messages to memory.json")
            elif key == "llm_stats":
                print(f"💾 [SimpleMemory] Saved LLM stats: {data.get('calls', 0)} calls")
        except Exception as e:
            print(f"❌ [SimpleMemory] Save failed for {key}: {e}")
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({str(key): data}, f, indent=2, ensure_ascii=False)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                mem = json.load(f)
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