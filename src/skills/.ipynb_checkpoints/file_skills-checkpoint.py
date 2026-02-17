# src/skills/file_skills.py
from pathlib import Path
from typing import Literal

def write_file(path: str, content: str, mode: Literal["w", "a"] = "w") -> str:
    """Write or append content to a file. Returns status message."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open(mode, encoding="utf-8") as f:
            f.write(content)
        return f"Success: Wrote {len(content)} characters to {path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"

def read_file(path: str) -> str:
    """Read and return the entire content of a file."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {str(e)}"