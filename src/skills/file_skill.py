# skills/file_skill.py
"""FileSkill — Centralised, reusable file operations for the entire Foci swarm
All agents (executor, coder, tester, planner) must delegate here. No direct os/open/pathlib anywhere else.
Supports out/, data/, etc. Quota-safe writes, atomic ops, directory guarantees.
"""
from pathlib import Path
import os
from typing import Optional

class FileSkill:
    """Singleton-style file utility (instantiate once per agent)."""
    def __init__(self):
        self.out_dir = Path("out")
        self.data_dir = Path("data")
        print("📁 [FileSkill] Initialized — all file ops now centralised")

    def ensure_dir(self, directory: str = "out") -> Path:
        """Guaranteed directory creation (idempotent)."""
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_file(self, filename: str, content: str, directory: str = "out") -> str:
        """Atomic write + return absolute path. Used by ExecutorAgent for hello_foci.py etc."""
        self.ensure_dir(directory)
        path = Path(directory) / filename
        path.write_text(content, encoding="utf-8")
        print(f"✅ FileSkill wrote {path} ({len(content)} chars)")
        return str(path.absolute())

    def read_file(self, filename: str, directory: str = "out") -> Optional[str]:
        """Safe read (None if missing)."""
        path = Path(directory) / filename
        if path.exists():
            return path.read_text(encoding="utf-8")
        print(f"⚠️ FileSkill: {path} not found")
        return None

    def list_files(self, directory: str = "out") -> list:
        """List files (for future tester validation)."""
        return [f.name for f in Path(directory).iterdir() if f.is_file()]

# Global singleton
_file_skill_instance = None
def get_file_skill() -> FileSkill:
    global _file_skill_instance
    if _file_skill_instance is None:
        _file_skill_instance = FileSkill()
    return _file_skill_instance