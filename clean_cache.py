#!/usr/bin/env python3
"""
Foci Project — clean_cache.py
Cleans all Python cache artifacts (__pycache__ dirs, *.pyc, *.pyo).
Safe, idempotent, verbose, and Meta-Focus friendly.
"""

import os
import sys
from pathlib import Path

def clean_python_cache(root_dir: str = ".") -> int:
    root = Path(root_dir).resolve()
    removed = 0

    print(f"🧹 Cleaning Python cache under: {root}")

    for dirpath, dirnames, filenames in os.walk(root):
        # Remove __pycache__ directories
        if "__pycache__" in dirnames:
            pycache_path = Path(dirpath) / "__pycache__"
            try:
                # shutil.rmtree is safer than rm -rf for Python
                import shutil
                shutil.rmtree(pycache_path, ignore_errors=True)
                print(f"   🗑️  Removed: {pycache_path.relative_to(root)}")
                removed += 1
            except Exception as e:
                print(f"   ⚠️  Failed to remove {pycache_path}: {e}")

        # Remove stray .pyc / .pyo files (in case any escaped __pycache__)
        for fname in filenames:
            if fname.endswith((".pyc", ".pyo")):
                file_path = Path(dirpath) / fname
                try:
                    file_path.unlink()
                    print(f"   🗑️  Removed: {file_path.relative_to(root)}")
                    removed += 1
                except Exception as e:
                    print(f"   ⚠️  Failed to remove {file_path}: {e}")

    print(f"✅ Clean complete — {removed} cache items removed.")
    return removed


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        print("Usage: python clean_cache.py [ROOT_DIR]")
        print("       (defaults to current directory)")
        sys.exit(0)

    target = sys.argv[1] if len(sys.argv) > 1 else "."
    clean_python_cache(target)