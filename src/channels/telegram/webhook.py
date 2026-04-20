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

import hmac
from typing import Any, Callable, Dict, List

from fastapi import APIRouter, HTTPException, Request

# Header name per the Telegram Bot API setWebhook docs.
SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"

# Warn once per process when the channel is enabled without a secret —
# spamming the log on every request would drown out real signal, but
# silence is worse (operator may not notice the unguarded webhook).
_warned_no_secret = False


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
        if expected_secret:
            # Constant-time compare — matches src/api/triggers.py's
            # verify_signature and avoids a timing oracle on the
            # single per-bot secret.
            if not hmac.compare_digest(received_secret, expected_secret):
                raise HTTPException(status_code=401,
                                    detail="Invalid webhook secret token")
        else:
            global _warned_no_secret
            if not _warned_no_secret:
                _warned_no_secret = True
                print("⚠️ [channels.telegram] webhook_secret is empty — "
                      "webhook is accepting ALL inbound POSTs. Set "
                      "channels.telegram.webhook_secret in config.yaml "
                      "and re-run Telegram setWebhook with the same value.")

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

        # M0 race fix: `runtime.run_task` inside `spawn_from_trigger`
        # launches the pipeline in a background asyncio task and
        # returns immediately. Reply-only tasks can complete before
        # the awaited `spawn_from_trigger` returns here, so the
        # `task_complete` → `_maybe_reply_to_channel` hook reads the
        # session store *before* we've had a chance to stash the
        # channel metadata. Create the session + stash metadata
        # BEFORE the task fires so the hook always finds it.
        from src.memory.session_store import get_session_store
        store = get_session_store()
        sess = store.create(
            title=f"channel:telegram: {event.sender_name or event.sender_id}",
        )
        session_id = sess["id"]
        _attach_channel_metadata(store, session_id, {
            "channel": "telegram",
            "thread_id": event.thread_id,
            "reply_to_message_id": event.channel_msg_id,
            "sender_name": event.sender_name,
        })

        rec = await spawn_from_trigger(
            runtime,
            source="channel:telegram",
            prompt=event.text,
            from_addr=f"telegram:{event.sender_id}",
            subject=event.sender_name,
            session_id=session_id,
        )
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
    """Persist channel metadata via the session store's generic
    settings KV — no schema change on SessionStore. The key
    `session:<sid>:channel` is namespaced so future adapters share
    the same slot without collision, and `_maybe_reply_to_channel`
    reads the same key on task_complete to close the loop.
    """
    store.set_setting(f"session:{session_id}:channel", meta)
