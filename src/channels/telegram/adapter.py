"""Telegram ChannelAdapter — the first Heimdall channel.

Transport:
  - Inbound: webhook (FastAPI route in webhook.py) — Telegram POSTs
    the update as JSON, we parse it into a ChannelEvent.
  - Outbound: HTTPS to https://api.telegram.org/bot<TOKEN>/sendMessage.

Capabilities for M0: {TEXT, REPLY, MARKDOWN}. ATTACHMENT is not in M0
scope per heimdall.md §6 — one channel, one envelope, proven first.
Per the M0 pre-review:
  - `start`/`stop` are no-ops (webhook-only; daemon path lands in M2
    with Signal).
  - The allowlist is enforced at the webhook layer, not here — the
    adapter itself is a parser + HTTP client, not an auth boundary.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Set

from src.channels.registry import channel_config
from src.channels.types import (
    Capability,
    CapabilityUnavailable,
    ChannelEvent,
    SendResult,
)

TELEGRAM_API_BASE = "https://api.telegram.org"


class TelegramAdapter:
    """Telegram Bot API adapter.

    Config sources (first-win):
      config/config.yaml  channels.telegram.bot_token
      env TELEGRAM_BOT_TOKEN

    The webhook secret and allowlist are consumed by `webhook.py`, not
    here — the adapter is credential-agnostic beyond the bot token
    needed for outbound send().
    """

    name = "telegram"
    capabilities: Set[Capability] = {
        Capability.TEXT,
        Capability.REPLY,
        Capability.MARKDOWN,
    }

    def __init__(self, bot_token: str = "") -> None:
        self._bot_token = bot_token or _resolve_bot_token()

    # --- lifecycle (no-ops for webhook-only) -------------------------

    async def start(self, bus: Any) -> None:  # noqa: ARG002 — part of protocol
        """Webhook-only channel; nothing to start."""
        return None

    async def stop(self) -> None:
        """Webhook-only channel; nothing to stop."""
        return None

    # --- inbound ------------------------------------------------------

    async def handle_inbound(self, payload: Dict[str, Any]) -> Optional[ChannelEvent]:
        """Parse a Telegram Update object into a ChannelEvent.

        Returns None for payloads we don't route (edited_message,
        channel_post, callback_query, ...). M0 handles plain `message`
        updates with a text body; everything else is a silent skip so
        the webhook still 200s and Telegram doesn't retry.

        See https://core.telegram.org/bots/api#update — every Update
        has exactly one of a fixed set of optional fields.
        """
        if not isinstance(payload, dict):
            return None
        message = payload.get("message")
        if not isinstance(message, dict):
            return None
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            # Stickers, photos, voice notes, etc. — attachment handling
            # is out of M0 scope (heimdall.md §6, §9 Q7).
            return None
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        sender_id = str(sender.get("id") or chat.get("id") or "")
        if not sender_id:
            return None
        sender_name = (
            sender.get("username")
            or " ".join(
                part for part in (sender.get("first_name"), sender.get("last_name")) if part
            ).strip()
            or sender_id
        )
        thread_id = str(chat.get("id") or sender_id)
        return ChannelEvent(
            channel=self.name,
            sender_id=sender_id,
            sender_name=sender_name,
            text=text,
            thread_id=thread_id,
            channel_msg_id=str(message.get("message_id") or ""),
            timestamp=float(message.get("date") or 0) or _now(),
            raw=payload,
        )

    # --- outbound -----------------------------------------------------

    async def send(
        self,
        target: str,
        content: str,
        capabilities: Optional[Set[Capability]] = None,
        *,
        reply_to_message_id: Optional[str] = None,
        parse_mode: Optional[str] = None,
        client: Any = None,
    ) -> SendResult:
        """Send `content` to Telegram chat `target` (chat_id as string).

        `capabilities` validates the caller's intent against the
        adapter's declared matrix — an adapter that can't satisfy
        a requested feature raises CapabilityUnavailable rather than
        silently degrading (heimdall.md §2.2).

        `client` is an optional pre-built httpx-like async client, for
        tests and for reuse across multiple sends. When omitted the
        adapter creates a short-lived client per call.
        """
        self._require_capabilities(capabilities)
        if not self._bot_token:
            return SendResult(
                ok=False, channel=self.name,
                error="TELEGRAM_BOT_TOKEN not configured",
            )
        body: Dict[str, Any] = {
            "chat_id": target,
            "text": content,
        }
        if reply_to_message_id:
            body["reply_to_message_id"] = reply_to_message_id
        if parse_mode:
            body["parse_mode"] = parse_mode
        url = f"{TELEGRAM_API_BASE}/bot{self._bot_token}/sendMessage"

        owns_client = client is None
        if owns_client:
            import httpx
            client = httpx.AsyncClient(timeout=15.0)
        try:
            resp = await client.post(url, json=body)
            data = _safe_json(resp)
            if getattr(resp, "status_code", 0) != 200 or not data.get("ok"):
                return SendResult(
                    ok=False, channel=self.name,
                    error=str(data.get("description") or f"HTTP {getattr(resp, 'status_code', '?')}"),
                )
            result = data.get("result") or {}
            return SendResult(
                ok=True, channel=self.name,
                message_id=str(result.get("message_id") or ""),
            )
        except Exception as exc:  # noqa: BLE001 — surface to caller
            return SendResult(
                ok=False, channel=self.name, error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if owns_client:
                try:
                    await client.aclose()
                except Exception:
                    pass

    def _require_capabilities(self, requested: Optional[Set[Capability]]) -> None:
        if not requested:
            return
        missing = set(requested) - self.capabilities
        if missing:
            # Raise on the first missing capability — explicit by design.
            raise CapabilityUnavailable(self.name, next(iter(missing)))


# --- helpers ---------------------------------------------------------

def _resolve_bot_token() -> str:
    cfg = channel_config("telegram")
    token = str(cfg.get("bot_token") or "")
    if token:
        return token
    return os.environ.get("TELEGRAM_BOT_TOKEN", "") or ""


def _safe_json(resp: Any) -> Dict[str, Any]:
    try:
        data = resp.json()
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _now() -> float:
    import time
    return time.time()


# --- singleton accessor ---------------------------------------------

_instance: Optional[TelegramAdapter] = None


def get_telegram_adapter() -> TelegramAdapter:
    """Lazy singleton — matches the `get_email_skill()` pattern."""
    global _instance
    if _instance is None:
        _instance = TelegramAdapter()
    return _instance


def _reset_for_tests() -> None:
    global _instance
    _instance = None
