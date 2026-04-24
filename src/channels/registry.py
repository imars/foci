"""Channel registry — lazy, duck-typed loader for Heimdall adapters.

Mirrors the deferred-loader shape of `src/skills/registry.py:201-215`:
each adapter has a compact description and a zero-arg loader that
returns a fully-instantiated adapter object. Keeping registration
lazy means merely importing this module doesn't force every channel
to load its SDK or touch its config — important because an adapter
may fail to construct when its credentials aren't set, and we don't
want that to break the process at import time.

Enablement is opt-in via config: `channels.<name>.enabled: true` in
config/config.yaml. An adapter present in the registry but disabled
in config returns None from `get(name)` — the webhook route uses
this to gate itself so a disabled channel 404s rather than trying
to parse with no credentials.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ChannelEntry:
    name: str
    description: str
    loader: Callable[[], Any]
    _instance: Any = field(default=None, repr=False)


class ChannelRegistry:
    """Process-wide channel registry (singleton)."""

    _instance: Optional["ChannelRegistry"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._entries: Dict[str, ChannelEntry] = {}
        self._initialised = False

    @classmethod
    def get(cls) -> "ChannelRegistry":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._register_builtins()
            return cls._instance

    def register(self, name: str, description: str,
                 loader: Callable[[], Any]) -> None:
        """Register a channel adapter. Safe to call multiple times."""
        self._entries[name] = ChannelEntry(
            name=name, description=description, loader=loader,
        )

    def _register_builtins(self) -> None:
        if self._initialised:
            return
        self._initialised = True

        def _telegram():
            from src.channels.telegram.adapter import get_telegram_adapter
            return get_telegram_adapter()

        self.register(
            "telegram",
            "Telegram Bot API — webhook inbound, HTTPS outbound",
            _telegram,
        )

    # --- introspection ---

    def names(self) -> List[str]:
        return sorted(self._entries.keys())

    def get_adapter(self, name: str) -> Optional[Any]:
        """Return the adapter instance for `name`, or None if disabled/unknown.

        "Disabled" is config-driven: `channels.<name>.enabled` must be
        true (default false, so an operator has to opt in explicitly).
        "Unknown" is registry-driven.
        """
        entry = self._entries.get(name)
        if entry is None:
            return None
        if not _channel_enabled(name):
            return None
        if entry._instance is None:
            entry._instance = entry.loader()
        return entry._instance

    def describe(self) -> List[Dict[str, Any]]:
        """List of {name, description, enabled} for Dash / operator UIs."""
        return [
            {
                "name": e.name,
                "description": e.description,
                "enabled": _channel_enabled(e.name),
            }
            for e in sorted(self._entries.values(), key=lambda x: x.name)
        ]

    # --- test hook ---

    def _reset_for_tests(self) -> None:
        for e in self._entries.values():
            e._instance = None


def get_channel_registry() -> ChannelRegistry:
    return ChannelRegistry.get()


# --- config ---

def load_channels_config() -> Dict[str, Any]:
    """Read the top-level `channels:` block from config/config.yaml.

    Missing / malformed → empty dict (adapter simply stays disabled).
    """
    try:
        import yaml
        p = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        if not p.exists():
            return {}
        data = yaml.safe_load(p.read_text()) or {}
        section = data.get("channels") or {}
        if not isinstance(section, dict):
            return {}
        return section
    except Exception:
        return {}


def _channel_enabled(name: str) -> bool:
    cfg = load_channels_config().get(name) or {}
    return bool(cfg.get("enabled", False))


def channel_config(name: str) -> Dict[str, Any]:
    """Return the per-channel config block (may be empty)."""
    cfg = load_channels_config().get(name) or {}
    return cfg if isinstance(cfg, dict) else {}
