"""Heimdall — channel adapters.

See docs/design/heimdall.md for the protocol, milestones, and triage.
M0 ships Telegram only; other channels (WhatsApp, Discord, Signal, ...)
land as further directories under `src/channels/<name>/` implementing
the same `ChannelAdapter` protocol in `src.channels.types`.
"""
from src.channels.types import (
    Capability,
    CapabilityUnavailable,
    ChannelAdapter,
    ChannelEvent,
    SendResult,
)

__all__ = [
    "Capability",
    "CapabilityUnavailable",
    "ChannelAdapter",
    "ChannelEvent",
    "SendResult",
]
