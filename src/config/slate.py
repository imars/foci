# src/config/slate.py
"""Slate — named memory profiles for Foci.
'default' maps to existing paths (data/, out/). Any other name isolates
storage under data/slates/<name>/ and out/slates/<name>/.
"""
from pathlib import Path

_active_slate: str = "default"


def set_slate(name: str) -> None:
    global _active_slate
    _active_slate = name


def get_slate() -> str:
    return _active_slate


def slate_data_dir() -> Path:
    """Return the data/ root for the active slate."""
    if _active_slate == "default":
        return Path("data")
    return Path("data/slates") / _active_slate


def slate_out_dir() -> Path:
    """Return the out/ root for the active slate."""
    if _active_slate == "default":
        return Path("out")
    return Path("out/slates") / _active_slate
