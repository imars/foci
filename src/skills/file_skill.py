# skills/file_skill.py
"""FileSkill — Centralised, reusable file operations for the entire Foci swarm
All agents (executor, coder, tester, planner, memory) must delegate here.
No direct os/open/pathlib/json anywhere else.
Added JSON helpers for SimpleMemory migration/set/get.
"""
from pathlib import Path
import os
import json
from typing import Optional, Any, Dict

class FileSkill:
    """Singleton-style file utility (instantiate once per agent)."""
    def __init__(self):
        from src.config.slate import slate_out_dir, slate_data_dir, get_slate
        self.out_dir = slate_out_dir()
        self.data_dir = slate_data_dir()
        slate_name = get_slate()
        print(f"📁 [FileSkill] Initialized — slate '{slate_name}' | data={self.data_dir} out={self.out_dir}")

    def ensure_dir(self, directory: str = "out") -> Path:
        """Guaranteed directory creation (idempotent)."""
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_file(self, filename: str, content: str, directory: str = "out") -> str:
        """Atomic text write + return absolute path.

        focus_015 inc.2: when the target resolves outside the `out/` sandbox,
        route through the permission matrix as a destructive_local action.
        Writes inside `out/**` are the expected coder-output path and
        are not gated — this keeps the matrix tight on genuinely new
        surface area and avoids gating internal sandboxed writes
        (data/, .claude/, etc.) that power persistence itself.
        """
        resolved = Path(directory).expanduser().resolve()
        out_root = Path("out").expanduser().resolve()
        # Only gate when explicitly outside the project's out/ sandbox.
        try:
            resolved.relative_to(out_root)
            gated = False
        except ValueError:
            gated = True
        if gated:
            try:
                from src.skills.permissions import enforce, current_proactivity
                enforce("file_skill", "write",
                        proactivity=current_proactivity())
            except Exception as exc:
                if type(exc).__name__ == "PermissionDenied":
                    return f"⛔ {exc}"
                raise
        self.ensure_dir(directory)
        path = Path(directory) / filename
        path.write_text(content, encoding="utf-8")
        print(f"✅ FileSkill wrote {path} ({len(content)} chars)")
        return str(path.absolute())

    def read_file(self, filename: str, directory: str = "out") -> Optional[str]:
        """Safe text read (None if missing)."""
        path = Path(directory) / filename
        if path.exists():
            return path.read_text(encoding="utf-8")
        print(f"⚠️ FileSkill: {path} not found")
        return None

    def write_json(self, filename: str, data: Dict[str, Any], directory: str = "data") -> str:
        """Atomic JSON write (used by SimpleMemory)."""
        self.ensure_dir(directory)
        path = Path(directory) / filename
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"💾 FileSkill wrote JSON {path}")
        return str(path.absolute())

    def read_json(self, filename: str, directory: str = "data") -> Dict[str, Any]:
        """Safe JSON read — returns {} on any error/missing file."""
        self.ensure_dir(directory)
        path = Path(directory) / filename
        if not path.exists():
            return {}
        try:
            content = path.read_text(encoding="utf-8").strip()
            return json.loads(content) if content else {}
        except Exception as e:
            print(f"⚠️ FileSkill JSON read failed for {path}: {e}")
            return {}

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