"""Telegram webhook route — POST /api/channels/telegram/webhook.

Inbound flow:
  1. Verify Telegram's `X-Telegram-Bot-Api-Secret-Token` header against
     the per-channel `webhook_secret` from config. Mismatch → 401. This
     is Telegram's own signature mechanism (no HMAC over body is
     available; Telegram sends the secret as a header on every POST).
     See https://core.telegram.org/bots/api#setwebhook `secret_token`.
  2. Parse the Update into a ChannelEvent via the adapter.
  3. Allowlist check: if `sender_id not in allowed_senders`, record a
     TriggerLedger entry with status=`blocked` and return 200 (we do
     not leak the bot's existence to unauthorised senders). Per the M0
     pre-review, this is hard-required before Heimdall exposes a public
     endpoint — see heimdall.md §9 Q4.
  4. Otherwise spawn_from_trigger into the runtime as `source=channel:telegram`
     so Dash observability distinguishes channel-sourced triggers.

Outbound to the sender is NOT performed here — the planner's
TelegramSkill calls adapter.send() once the pipeline produces a reply.
This keeps inbound/outbound cleanly split per heimdall.md §2.3.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from fastapi import APIRouter, HTTPException, Request

# Header name per the Telegram Bot API setWebhook docs.
SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"


def build_router(get_runtime: Callable[[], Any]) -> APIRouter:
    """Factory so server.py can inject its `get_runtime` closure.

    A factory (rather than a top-level APIRouter) avoids a circular
    import with src.api.server at module load and keeps the runtime
    dependency explicit — mirrors how the email poller is wired in.
    """
    router = APIRouter()

    @router.post("/api/channels/telegram/webhook")
    async def telegram_webhook(request: Request) -> Dict[str, Any]:
        from src.api.triggers import TriggerLedger, TriggerRecord, spawn_from_trigger
        from src.channels.registry import channel_config, get_channel_registry
        import time
        import uuid

        adapter = get_channel_registry().get_adapter("telegram")
        if adapter is None:
            # Channel disabled in config — 404 rather than 200 so an
            # operator can tell at a glance whether their setWebhook
            # landed against a running-but-disabled Foci.
            raise HTTPException(status_code=404,
                                detail="Telegram channel is disabled")

        cfg = channel_config("telegram")
        expected_secret = str(cfg.get("webhook_secret") or "")
        received_secret = request.headers.get(SECRET_HEADER, "")
        if expected_secret and received_secret != expected_secret:
            raise HTTPException(status_code=401,
                                detail="Invalid webhook secret token")

        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Body must be JSON")

        event = await adapter.handle_inbound(payload)
        if event is None:
            # Non-message updates (status updates, reactions, edits,
            # non-text messages) — ack with 200 so Telegram stops
            # retrying, but do nothing else.
            return {"status": "ignored"}

        allowed: List[str] = _normalised_allowlist(cfg.get("allowed_senders"))
        if event.sender_id not in allowed:
            # Record the block so operators can see the abuse surface
            # in Dash and tune the allowlist without grepping logs.
            # We deliberately do NOT call spawn_from_trigger for blocked
            # senders so no session / task is created.
            TriggerLedger.get().record(TriggerRecord(
                id=uuid.uuid4().hex[:8],
                source="channel:telegram",
                prompt=event.text[:200],
                received_at=time.time(),
                from_addr=f"telegram:{event.sender_id}",
                subject=event.sender_name,
                status="blocked",
                error="sender not in channels.telegram.allowed_senders",
            ))
            return {"status": "blocked"}

        runtime = get_runtime()
        rec = await spawn_from_trigger(
            runtime,
            source="channel:telegram",
            prompt=event.text,
            from_addr=f"telegram:{event.sender_id}",
            subject=event.sender_name,
        )
        # Stash the thread handle on the session so the planner's
        # TelegramSkill can find where to reply. We write through the
        # session store's generic metadata channel — no schema change.
        try:
            if rec.session_id:
                from src.memory.session_store import get_session_store
                store = get_session_store()
                _attach_channel_metadata(store, rec.session_id, {
                    "channel": "telegram",
                    "thread_id": event.thread_id,
                    "reply_to_message_id": event.channel_msg_id,
                    "sender_name": event.sender_name,
                })
        except Exception:
            # Metadata is best-effort — the trigger still spawned.
            pass
        return {
            "status": rec.status,
            "trigger_id": rec.id,
            "session_id": rec.session_id,
            "task_id": rec.task_id,
        }

    return router


def _normalised_allowlist(raw: Any) -> List[str]:
    """Config accepts ints or strings; normalise to string ids."""
    if not raw:
        return []
    if isinstance(raw, (int, str)):
        return [str(raw)]
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None]
    return []


def _attach_channel_metadata(store: Any, session_id: str,
                              meta: Dict[str, Any]) -> None:
    """Write channel metadata onto the session without requiring a
    dedicated column — uses whatever generic setter is available on
    the session store. On a store that doesn't expose one, we silently
    skip (the outbound skill falls back to the chat_id carried through
    the pipeline by the planner prompt).
    """
    for attr in ("set_metadata", "set_setting", "update_metadata"):
        fn = getattr(store, attr, None)
        if callable(fn):
            try:
                fn(session_id, "channel", meta)
                return
            except TypeError:
                try:
                    fn(f"session:{session_id}:channel", meta)
                    return
                except Exception:
                    continue
            except Exception:
                continue
