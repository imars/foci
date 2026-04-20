# Heimdall — Telegram channel (M0 operator runbook)

This is the first Heimdall channel. It proves the adapter protocol on a
cheap, webhook-based channel before the EmailSkill port in M1.

## 1. Register a bot with BotFather

1. Open Telegram, start a chat with [@BotFather](https://t.me/BotFather).
2. `/newbot`, pick a display name, pick a username ending in `bot`.
3. Copy the HTTP API token it hands you. Treat it like a password.

## 2. Put the token somewhere Foci can find it

Pick one. Config wins if both are set.

**Option A — config file (tidier for multi-channel setups):**

```yaml
# config/config.yaml
channels:
  telegram:
    enabled: true
    bot_token: "123456:AA..."
    webhook_secret: "<32+ random chars>"
    allowed_senders: ["<your_telegram_user_id>"]
```

**Option B — env vars (better for secrets managers):**

```bash
export TELEGRAM_BOT_TOKEN="123456:AA..."
# webhook_secret + allowed_senders still go in config.yaml —
# those are operator policy, not credentials.
```

Find your own Telegram user id by messaging [@userinfobot](https://t.me/userinfobot)
or by reading the `from.id` field on a test webhook POST.

## 3. Expose Foci's webhook endpoint publicly

Telegram only POSTs to HTTPS URLs. For local dev, the cheapest path is:

```bash
# One of: cloudflared, ngrok, tailscale funnel — all fine.
cloudflared tunnel --url http://localhost:7860
```

The endpoint is:

```
https://<your-public-host>/api/channels/telegram/webhook
```

## 4. Register the webhook with Telegram

```bash
TOKEN="123456:AA..."
URL="https://<your-public-host>/api/channels/telegram/webhook"
SECRET="<same webhook_secret you put in config>"

curl -X POST "https://api.telegram.org/bot${TOKEN}/setWebhook" \
  -d "url=${URL}" \
  -d "secret_token=${SECRET}"
```

Telegram will echo the secret back on every update via the
`X-Telegram-Bot-Api-Secret-Token` header. Our webhook route rejects
any request that doesn't match, so rotating the secret is as simple as
re-running `setWebhook` with a new one.

Check the current webhook state any time:

```bash
curl "https://api.telegram.org/bot${TOKEN}/getWebhookInfo"
```

## 5. Send Loki a test message

Message the bot from an allowlisted account. Expected behaviour:

- You see a `spawned` entry in `GET /api/triggers` with
  `source=channel:telegram`.
- Loki processes the prompt as usual.
- The planner's `TelegramSkill` calls `adapter.send()` back to the
  chat — your reply lands in the same Telegram thread.

Messages from a user **not** on `allowed_senders` appear in
`GET /api/triggers` with `status=blocked` and do not spawn a task.
This is deliberate: Heimdall's public-channel rate-limit / abuse
surface (§9 Q4 of the design) is unsettled; M0 ships allowlist-only so
the bot handle can leak without risk. Revisit when M1/M2 add a second
public channel.

## Troubleshooting

- **Webhook returns 401** — `webhook_secret` mismatch between
  `setWebhook` and `config.yaml`.
- **Webhook returns 404** — `channels.telegram.enabled` is false.
  Flip it to `true` and restart Foci.
- **Messages silently ignored** — check `GET /api/triggers`. If every
  entry is `blocked`, your Telegram user id isn't on `allowed_senders`.
- **Replies never arrive** — `TELEGRAM_BOT_TOKEN` missing or wrong.
  The outbound adapter returns `{"ok": false, "error": ...}` rather
  than raising, so inspect the Loki log for the error string. Note:
  the adapter resolves the token **once at startup**; rotating
  `TELEGRAM_BOT_TOKEN` in `.env` (via `/revoke` in BotFather) requires
  a Loki restart before the new value is picked up.
- **Non-text messages (photos, voice notes) do nothing** — expected
  in M0. Attachment capability lands in a later milestone (see
  heimdall.md §9 Q7, capability matrix scope creep).

## Known M0 constraints

- **Webhook-only.** No long-poll fallback; the `start`/`stop` lifecycle
  methods on the adapter are no-ops. The first daemon-style channel
  (Signal) lands in M2.
- **One adapter per process.** Running two bots from the same Foci
  instance is out of scope; the registry holds one adapter object
  per channel name.
- **Single-chat semantics.** Cross-channel thread stitching (§6 M4)
  is explicitly deferred — a Telegram chat and a subsequent email
  from the same person are two separate sessions in M0.
