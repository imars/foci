"""Telegram channel adapter (Heimdall M0).

Webhook-based inbound, HTTPS Bot API outbound. See README.md for the
operator runbook (BotFather registration, env vars, setWebhook).
"""
from src.channels.telegram.adapter import (
    TelegramAdapter,
    get_telegram_adapter,
)

__all__ = ["TelegramAdapter", "get_telegram_adapter"]
