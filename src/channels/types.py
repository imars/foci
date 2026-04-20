"""Normalized channel types — `ChannelEvent`, `SendResult`, capability matrix.

Every Heimdall adapter parses its transport-specific inbound payload
into a `ChannelEvent` and accepts outbound content via `send(target,
content, capabilities)`. Keeping the envelope single-shape means the
rest of Foci (triggers, sessions, planner) never grows a channel-
specific branch.

Scope is deliberately small for M0. Per heimdall.md §9 Q7 ("Capability
matrix scope creep"), start with `{text, reply, attachment,
markdown_level}` and grow only when a planner behaviour needs more.
"""
from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Set, runtime_checkable


class Capability(str, enum.Enum):
    """Outbound capabilities an adapter may advertise.

    Adapters advertise what they *can* do; callers request what they
    *need*. `send()` raises `CapabilityUnavailable` when the channel
    can't satisfy a requested feature — loud, not silent.
    """
    TEXT = "text"
    REPLY = "reply"          # thread / in-reply-to support
    ATTACHMENT = "attachment"
    MARKDOWN = "markdown"    # any markdown dialect; per-channel flavour elsewhere


class CapabilityUnavailable(Exception):
    """Raised by `ChannelAdapter.send` when a requested capability is unsupported."""

    def __init__(self, channel: str, capability: Capability):
        self.channel = channel
        self.capability = capability
        super().__init__(f"{channel} does not support capability {capability.value}")


@dataclass
class ChannelEvent:
    """Normalized inbound event from any channel.

    `thread_id` is the channel-native conversation id (telegram chat_id,
    email Message-ID, slack thread_ts, ...). `channel_msg_id` is the
    message's own id within the channel. `raw` is the verbatim upstream
    payload, kept for debugging and for capabilities the envelope
    doesn't surface yet.
    """
    channel: str                        # adapter name, e.g. "telegram"
    sender_id: str                      # stable per-user id within the channel
    sender_name: str                    # display name, best-effort
    text: str                           # body / prompt
    thread_id: str                      # reply-target handle
    channel_msg_id: str = ""            # upstream message id
    timestamp: float = field(default_factory=time.time)
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "sender_id": self.sender_id,
            "sender_name": self.sender_name,
            "text": self.text,
            "thread_id": self.thread_id,
            "channel_msg_id": self.channel_msg_id,
            "timestamp": self.timestamp,
            "attachments": self.attachments,
        }


@dataclass
class SendResult:
    """Return value from `ChannelAdapter.send`.

    `ok=False` carries an operator-readable `error`; the adapter decides
    whether to raise or return an error result. Planner-facing skills
    should normalize to the return-value form so a send failure doesn't
    crash the pipeline.
    """
    ok: bool
    channel: str
    message_id: str = ""
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "channel": self.channel,
            "message_id": self.message_id,
            "error": self.error,
        }


@runtime_checkable
class ChannelAdapter(Protocol):
    """Shared shape for every channel adapter.

    M0 (Telegram) uses webhook-only transport, so `start`/`stop` are
    no-ops. Daemon channels (Signal via `signal-cli`) wire them in M2
    — see heimdall.md §3. The protocol keeps the lifecycle methods
    present at every level so the registry can call them uniformly.
    """

    name: str
    capabilities: Set[Capability]

    async def start(self, bus: Any) -> None:
        """Begin any long-running ingress (daemon, poll loop). No-op for webhook-only."""
        ...

    async def stop(self) -> None:
        """Shut down the ingress cleanly."""
        ...

    async def handle_inbound(self, payload: Dict[str, Any]) -> Optional[ChannelEvent]:
        """Parse a raw platform payload into a normalized event.

        Returns None when the payload is a known non-event (Telegram
        status update, Slack event-kind we ignore, ...) OR is
        malformed — adapters should never raise here, so the webhook
        can always 200 back to the upstream and avoid retry storms.
        An adapter that wants to surface a parse failure logs it and
        returns None; callers treat None as "nothing to route".
        """
        ...

    async def send(
        self,
        target: str,
        content: str,
        capabilities: Optional[Set[Capability]] = None,
        **kwargs: Any,
    ) -> SendResult:
        """Send content to `target` (a channel-native reply target).

        `capabilities` names the features the caller needs beyond plain
        TEXT. An adapter that can't satisfy one raises
        `CapabilityUnavailable` — no silent downgrade.
        """
        ...
