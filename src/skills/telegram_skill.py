"""TelegramSkill — outbound Telegram for the planner (Heimdall M0).

Per the M0 pre-review on PR #357, the outbound skill is **hand-written**
for the first channel. The "auto-generate one skill per adapter from
adapter.send()" mechanism is demoted to an M1 decision (heimdall.md §9
Q1). Hand-writing the first one avoids conflating two hard problems
at once — the protocol shape and the skill-generation shape — and
gives a concrete reference for how the auto-generation would read.

Shape matches `EmailSkill.send` deliberately: one top-level `send()`
returning a dict. The only channel-specific knob is `chat_id` (the
Telegram thread handle). Permission category is `destructive_remote`
— same as email-skill.send — so the existing permission matrix gates
it without any new category being defined.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional


class TelegramSkill:
    """Planner-facing outbound skill over the Telegram adapter.

    Usage (from inside an async agent):
        skill = get_telegram_skill()
        result = await skill.send_async(chat_id="...", text="hi")

    Usage (from sync code):
        result = skill.send(chat_id="...", text="hi")
    """

    def __init__(self) -> None:
        from src.channels.telegram.adapter import get_telegram_adapter
        self._adapter = get_telegram_adapter()

    @property
    def capabilities(self):
        return set(self._adapter.capabilities)

    # --- async entry point -------------------------------------------

    async def send_async(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_message_id: Optional[str] = None,
        parse_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a Telegram message. Returns a dict shaped like EmailSkill.send.

        Permission gate follows the existing `destructive_remote` category
        (matching email_skill.send). When the permission_matrix flag is
        off the call proceeds exactly as before; when on, proactivity
        level decides allow/ask/deny.
        """
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("telegram_skill", "send",
                    proactivity=current_proactivity(),
                    category="destructive_remote")
        except ImportError:
            pass
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {"ok": False, "error": str(exc)}
            raise

        result = await self._adapter.send(
            target=str(chat_id),
            content=text,
            reply_to_message_id=reply_to_message_id,
            parse_mode=parse_mode,
        )
        return result.to_dict()

    # --- sync wrapper for existing agent call sites ------------------

    def send(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_message_id: Optional[str] = None,
        parse_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Sync wrapper. Runs the async send on an event loop — picks
        the already-running one via run_coroutine_threadsafe when
        called from a thread that doesn't own a loop, otherwise uses
        asyncio.run. Matches the sync ergonomics of EmailSkill.send."""
        coro = self.send_async(
            chat_id=chat_id, text=text,
            reply_to_message_id=reply_to_message_id,
            parse_mode=parse_mode,
        )
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            # Called from inside an already-running loop (e.g. an async
            # FastAPI request handler invoking a sync skill). The
            # caller should prefer send_async here; we fall back to a
            # fresh loop in a worker thread to avoid nested-loop
            # complaints.
            import threading
            box: Dict[str, Any] = {}

            def _runner():
                box["result"] = asyncio.run(coro)

            t = threading.Thread(target=_runner, daemon=True)
            t.start()
            t.join()
            return box.get("result") or {"ok": False, "error": "send failed"}
        return asyncio.run(coro)


# --- singleton accessor --------------------------------------------

_instance: Optional[TelegramSkill] = None


def get_telegram_skill() -> TelegramSkill:
    global _instance
    if _instance is None:
        _instance = TelegramSkill()
    return _instance


def _reset_for_tests() -> None:
    global _instance
    _instance = None
