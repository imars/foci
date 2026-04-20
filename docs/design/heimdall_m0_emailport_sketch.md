# Heimdall M0 — EmailSkill port sketch

**Status:** protocol-shape validation gate for M0, per heimdall.md §6 M1
ordering and the PR #357 pre-review. Written before declaring M0 done,
after building the Telegram adapter end-to-end.

**Scope.** Describe, concretely, how today's `src/skills/email_skill.py`
would slot into the Heimdall protocol proposed in `src/channels/types.py`
and implemented for the first time in `src/channels/telegram/adapter.py`.
The purpose is to catch a protocol-shape mismatch *before* M1 starts,
not to actually port EmailSkill (that's M1 work).

**Conclusion.** The protocol as built is sufficient to host EmailSkill,
with one caveat called out in §4 below (poll lifecycle for IMAP).
Nothing demands a pre-M1 revision to `ChannelAdapter`; the friction
points are implementation surface, not protocol shape.

---

## 1. Shape mapping

| EmailSkill today | Heimdall EmailAdapter (proposed) |
|---|---|
| `EmailSkill` singleton (env-configured) | `src/channels/email/adapter.py` exposing `EmailAdapter(ChannelAdapter)` + `get_email_adapter()` singleton, same shape as `TelegramAdapter`. |
| `_email_poll_once()` in `triggers.py` | `EmailAdapter.start(bus)` owns the IMAP poll loop. `triggers.py`'s `run_email_poller` is deleted once the port lands; the adapter's lifecycle replaces it. |
| `fetch_inbox`, `fetch_message`, `fetch_thread`, `search` | Stay as **adapter-private methods**, unchanged. They're transport-specific tooling, not part of the `ChannelAdapter` protocol surface. The planner never calls them directly; only the poll loop does. |
| `EmailSkill.send(to, subject, body, ...)` | `EmailAdapter.send(target=<to-address>, content=<body>, ..., subject=<kwarg>)`. The `subject` becomes an adapter-specific kwarg, same way `TelegramAdapter.send` accepts `reply_to_message_id`/`parse_mode`. |
| `EmailSkill.reply(uid, body)` | `EmailAdapter.send` with a `reply_to_msg_id=<Message-ID>` kwarg — same shape as today's `send(reply_to_msg_id=...)`, just renamed to fit the adapter convention. |
| `src/skills/email_skill.py:get_email_skill()` (planner-facing) | Stays. Renamed internally to delegate to the adapter: `EmailSkill.send` → `asyncio.run(email_adapter.send(...))`. The planner-facing skill shape does not change. |

The split is clean: **adapter owns transport + lifecycle + IMAP-specific
helpers; skill owns the planner-facing call that already exists.**

## 2. `ChannelEvent` for email

A parsed email becomes:

```python
ChannelEvent(
    channel="email",
    sender_id=parsed["from"],                 # RFC 5322 address
    sender_name=<display name or from>,        # best-effort
    text=f"Subject: {subject}\n\n{body}",      # today's triggers.py convention
    thread_id=parsed["in_reply_to"] or parsed["message_id"],
    channel_msg_id=parsed["message_id"],
    timestamp=<date header as unix ts>,
    attachments=[{filename, content_type, size}, ...],  # surfaced here
    raw=parsed,  # full parsed dict for debug
)
```

This is a direct shape-match with `TelegramAdapter.handle_inbound` —
no ChannelEvent field is stretched. The `attachments` list is the first
real use of that field (Telegram M0 ignores attachments); the shape
already supports it.

## 3. Capability matrix

```python
capabilities = {
    Capability.TEXT,
    Capability.REPLY,         # In-Reply-To header threading
    Capability.ATTACHMENT,    # MIME multipart
    Capability.MARKDOWN,      # via html=True and a markdown→HTML converter in the skill
}
```

No new capability values needed. The `MARKDOWN` capability covers "I
can render formatted text" in a provider-neutral way — the markdown
dialect difference (Telegram's MarkdownV2 vs HTML email) lives inside
each adapter's `send()`, not in the capability enum. That matches the
design's §2.2 rule ("capability matrix, not dialect matrix") and §9 Q7
("resist growth until a specific planner behavior needs more").

## 4. The one real friction point — daemon lifecycle for IMAP

`EmailAdapter` needs `start(bus)` to launch the IMAP poll loop, which
is today's `run_email_poller(runtime, interval)` in triggers.py. The
protocol defines `start(bus)` and `stop()` precisely for this, so the
*interface* fits. The friction is implementation:

1. **Who owns the loop?** Today `start_email_poller_if_configured` is
   called from `server.py:startup_init`. After the port, that call
   site becomes something like:
   ```python
   for name in get_channel_registry().names():
       adapter = get_channel_registry().get_adapter(name)
       if adapter is not None:
           await adapter.start(bus)
   ```
   Startup becomes channel-agnostic, which is the design's §2 goal.
   No new abstraction needed.

2. **What is `bus`?** The protocol's `start(bus)` passes something the
   adapter uses to inject ChannelEvents. For email the adapter calls
   `spawn_from_trigger(runtime, source="channel:email", prompt=...)`
   — the existing signature. Passing `runtime` as `bus` works; the
   name "bus" is aspirational (a real event bus would decouple adapter
   from runtime) but nothing in M1 needs that decoupling, so we defer
   the rename. **This is fine for M1; flag as §9 follow-up if/when we
   add M2's unified inbox SSE stream and a bus becomes useful.**

3. **Mark-read idempotency.** Today the poller marks a UID read to
   stop it re-firing (`triggers.py:253`). The adapter needs to keep
   doing that or the first poll-tick after a restart re-fires every
   unread message. Not a protocol concern — just a don't-forget for
   the M1 PR.

None of the above changes the protocol. The adapter absorbs all of it.

## 5. Things the Telegram-shaped protocol does **not** force email into

Worth enumerating because this was the review's worry:

- No synthetic `thread_id` required. Email's native `In-Reply-To` /
  `Message-ID` slots straight in.
- No pretending email has `chat_id`. `target` is a string — for
  Telegram it's a chat id, for email it's an address. The field name
  is deliberately generic.
- No forced webhook model. `start(bus)`/`stop()` accommodate a poll
  loop the same way they'll accommodate a `signal-cli` daemon in M2.
- No forced synchronous send. Both adapters return a `SendResult`
  dataclass; whether the underlying client is `httpx` (Telegram) or
  `smtplib` (email) is adapter-local.
- No forced parse-mode enum. `send()` accepts `**kwargs` so each
  adapter can expose its own knobs (parse_mode for Telegram, html/cc/
  bcc for email) without bloating the protocol.

## 6. Removals enabled by M1

When the email port lands:

- Delete `_email_poll_once` and `run_email_poller` from
  `src/api/triggers.py`. Keep the generic `spawn_from_trigger` and
  the HMAC-signed `/api/triggers/inbound` endpoint — those are still
  the home of *ad-hoc* webhook ingress, per heimdall.md §10.
- Delete the `email:` sub-block from the root `triggers:` config. The
  email lifecycle configuration moves under `channels.email:`
  alongside Telegram.
- The `TriggerRecord.source` enum note ("webhook | email | cron |
  manual") is already open-ended; `channel:telegram` and
  `channel:email` slot in without a schema change.

That deletion is the M1 smell-test: if the protocol is right, the
hardcoded email branch comes out cleanly. This sketch finds no reason
it wouldn't.

## 7. Verdict

**Protocol is OK to ship at M0.** The sketch reveals one minor naming
punt (`bus` parameter is under-specified but unused at M1 scope) and
one implementation reminder (mark-read idempotency survives the
port). Neither blocks M0 exit. The EmailSkill port is an M1 refactor,
not an M1 protocol redesign.

If the port actually surfaces a blocker that this sketch missed, that
finding gets appended to heimdall.md §9 per the M0 time-box rule, and
the protocol revision lands in a follow-up PR before the port merges.
