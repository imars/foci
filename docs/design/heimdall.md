# Heimdall: a unified channel surface for Loki

**Status:** design v0.1, not yet green-lit
**Author:** drafted 2026-04-20 as a sibling to [valhalla.md](valhalla.md)
**References:** [OpenClaw](https://github.com/openclaw/openclaw) as the channel-surface reference (dropped from Valhalla for being off-thesis on federation, re-picked up here on-thesis for channels). Macrohard / Claude Cowork remain irrelevant to this track.
**Related:** [valhalla.md](valhalla.md), [self_improvement_loop.md](self_improvement_loop.md), `project_email_live.md`, `project_foci_access_model.md`

## 1. Thesis

Loki today speaks through two channels: email (`loki@foqi.org`, live) and a single-origin web UI (`localhost:7860`). Everything else — webhook ingress, CLI mode, IMAP poller — routes through one hardcoded path in `src/api/triggers.py`. There is no channel abstraction, because so far there has been exactly one channel worth abstracting.

Heimdall is the upgrade that lets Loki **meet the user wherever the user already is** — Telegram, WhatsApp, Signal, Discord, Slack, iMessage — via a single normalized channel adapter protocol, without each new channel becoming a bespoke branch through triggers.py. One Loki voice, many inbound/outbound surfaces. The v0.1 scope is "many doors to one voice"; "one ongoing conversation regardless of door" (cross-channel thread stitching) is a later horizon, not the thesis.

Heimdall is **not** a federation upgrade. It is a **presence** upgrade. A single Loki with Heimdall is still a single Loki — it just has more doors. Valhalla and Heimdall are deliberately orthogonal: a Valhalla guild may or may not run Heimdall, and a solo Loki may or may not run Heimdall. The two tracks compose without either depending on the other (§7).

The name is Norse to match Valhalla's register. Heimdall is the watchman of the Bifrost, with hearing keen enough to catch grass growing. Unified perception across all surfaces is the job. Huginn & Muninn (Odin's two ravens that bring news from everywhere) was the alternative; Heimdall wins on being a single noun with a cleaner file-slug, a specific role (watch/hear) rather than a pair of agents, and less cross-semantic bleed into the "observation log" work already underway.

## 2. Core design rules

1. **Every channel is a plugin, not a branch.** A new channel lands as one directory under `src/channels/<name>/` implementing a shared protocol. No edits to `triggers.py`'s conditional tree. No new `source` enum value except through the plugin registering one.
2. **Normalized envelope, capability matrix.** Every inbound event becomes a `ChannelEvent` with shared shape (sender, text, thread, attachments, timestamp, channel-id). Every outbound action declares which capabilities it needs (reactions, typing indicators, media, threads). Channels that can't satisfy a capability fail loudly, not silently.
3. **Inbound is pluggable transport, outbound is a skill call.** Inbound (webhook, poll, long-poll, socket) is a channel-adapter concern. Outbound (send message, reply, react) is a skill concern exposed to the planner the same way EmailSkill already is. The two halves may share a module but they answer to different abstractions.
4. **No new session model.** A ChannelEvent becomes a session + task via the existing `spawn_from_trigger` path. The planner does not learn about channels; it receives a prompt and replies through the channel skill the same way it replies through EmailSkill today.
5. **Reachability is the adapter's problem.** Some channels accept webhooks (Telegram bot, Slack Events API, Discord interactions), some require a daemon (Signal via `signal-cli`), some require a relay on another machine (iMessage via BlueBubbles on a Mac). The adapter owns this complexity; the core never sees it.
6. **Authz does not change.** Root mode stays Ian-only. Per-channel outbound send requires explicit permission grants in the skill-permission layer already in place for EmailSkill (see `src/skills/permissions.py`). A misbehaving channel cannot escalate the proactivity cap.

## 3. Unit of composition: a Channel adapter

A channel adapter is a directory `src/channels/<name>/` containing:

- **`adapter.py`** — implements the `ChannelAdapter` protocol:
  - `name: str`, `capabilities: set[Capability]`
  - `async def start(bus)` / `async def stop()` — lifecycle for daemons and pollers; no-op for webhook-only channels
  - `async def handle_inbound(payload) -> ChannelEvent` — parse raw channel payload into a normalized event
  - `async def send(target, content, capabilities) -> SendResult` — outbound path, raising `CapabilityUnavailable` when the channel doesn't support a requested feature
- **`webhook.py`** *(optional)* — FastAPI route under `/api/channels/<name>/webhook` with HMAC or platform-specific signature verification.
- **`config.yaml`** — per-channel config block merged into `config/config.yaml`'s `channels:` section.
- **`README.md`** — one-page operator runbook: how to register a bot, where to get credentials, what reachability the adapter needs (open port, outbound-only, relay).

The adapter is *stateless* with respect to conversation history (that still lives in sessions + observation log). It is *stateful* only with respect to transport — auth tokens, long-poll cursors, rate-limit budgets.

A channel registry (`src/channels/registry.py`) mirrors the existing skill registry at `src/skills/registry.py:201-215` — lazy loaders, duck-typed discovery, opt-in enablement via config. A TelegramSkill-style outbound skill is *generated* for the planner from the adapter's `send()` capability, not hand-written. This keeps the skill matrix uniform without requiring a hand-authored `telegram_skill.py` per channel.

## 4. Where the abstraction sits

Foci's current layering, annotated:

```
  inbound wire → [triggers.py ingest + HMAC] → spawn_from_trigger → runtime.run_task → planner → skills → outbound wire
                                                                                               ↑
                                                                                          EmailSkill (only remote-out today)
```

Heimdall splits inbound and outbound cleanly:

```
  inbound wire → [channel adapter.handle_inbound] → ChannelEvent → spawn_from_trigger → runtime → planner → skills → [channel adapter.send] → outbound wire
                         ↑                                                                                                ↑
                    src/channels/<name>/                                                                              auto-generated outbound skill
```

Concretely:

- `src/api/triggers.py` keeps HMAC verification, rate limiting, and the TriggerLedger. Its `TriggerRecord.source` enum becomes open-ended: whatever the adapter declares.
- `spawn_from_trigger` is unchanged semantically — it still takes a prompt + session and dispatches to `runtime.run_task`. The `ChannelEvent.text` is the prompt.
- EmailSkill gets refactored *second*, not first. It is today's only production channel, and forcing it through the new protocol before the protocol is shaken down on a cheaper channel (Telegram) would gate M0 on a risky migration. Ordering: add Heimdall alongside EmailSkill → prove it with Telegram → port EmailSkill → delete the hardcoded email branch in triggers.py.

The CLI mode (`--mode cli`, `src/main.py:113-117`) is deliberately **out of scope** for Heimdall. CLI is a developer surface, not a channel a user reaches Loki through; folding it into the channel abstraction would conflate two different problems.

## 5. Channel triage

Triaged by Ian's likely usage plus wiring cost. The list is deliberately short — the point of Heimdall is the *protocol*, not a race to 20+ channels.

### 5.1 First tier (wire in M0/M1)

- **Telegram** — canonical personal-AI channel. Bot API is webhook-based, free, well-documented. OpenClaw's `extensions/telegram` is a reference shape. Expected M0 target.
- **WhatsApp (Meta Cloud API)** — UK-default messenger. Webhook-based, free tier, but the onboarding involves a Meta for Business account and phone-number verification. Non-trivial operator lift even though the wire is cheap. M1.
- **Discord** — cheap webhook/gateway, Interactions API, good for "ping me in my own server". M1 if Ian uses Discord, skip otherwise.

### 5.2 Second tier (M2)

- **Slack** — cheap Events API webhook. Useful only if Ian is in Slack communities that matter. Lower priority than the above on personal-use grounds.
- **Signal** — via `signal-cli` daemon. Requires a long-running process, no webhook. Privacy-positive, wire cost medium. Include once the daemon-style adapter pattern is settled (it isn't in M0's webhook-only shape).

### 5.3 Deferred / expensive

- **iMessage** — only via BlueBubbles (REST + webhook to a BlueBubbles Server running on a Mac). High leverage for an Apple-heavy user, but requires an always-on Mac. Defer until a macOS companion node is in scope (§8).
- **SMS via Twilio / MessageBird** — last-mile reachability, but paid-per-message plus KYC/10DLC registration overhead in some jurisdictions. Telegram already covers reachability cheaply; add SMS only when a specific use-case (e.g. 2FA receipt parsing, hard-offline fallback) justifies the ongoing cost.
- **Matrix, IRC, Nostr, Teams, Feishu, LINE, WeChat, Twitch** — out of scope for the personal-AI single-user profile. OpenClaw ships these; Foci does not need to match.

### 5.4 What not to chase

OpenClaw's README lists ~24 channels. On inspection the count is slightly inflated (WeChat/QQ/Zalo variants share directories; iMessage is counted twice — "legacy" macOS-local-DB vs BlueBubbles). The headline number is a marketing shape, not an engineering target. Heimdall's success criterion is "protocol is clean enough that the 6th channel is as cheap as the 2nd", not "we shipped 24 channels".

## 6. Milestones

**M0 — Telegram end-to-end.** Stand up `src/channels/telegram/` with webhook inbound + outbound send. Ian messages `@<bot>` on Telegram → Loki replies in the same thread. One channel, one normalized envelope, one adapter protocol, proven. EmailSkill is *unchanged* at this stage; the goal is to validate the protocol on a greenfield channel without risking the one production channel. **Smallest visible win.**

**M1 — Second channel + EmailSkill port.** Add either WhatsApp or Discord (Ian's pick) as the second channel adapter. Then port EmailSkill onto the Heimdall protocol, delete the hardcoded email branch in `triggers.py`, and verify inbound + outbound email still work end-to-end. This is the milestone that *validates* the abstraction — a protocol is only worth the abstraction tax once the second and third implementations prove it generalizes.

**M2 — Capability matrix and unified inbox UI.** Formalize the capability matrix (reactions, typing, threads, attachments, markdown dialect, message length limits) and make the Svelte frontend a unified inbox view — per-channel threads visible in one pane, with channel-of-origin badges. Planner gains awareness of per-channel capabilities so it does not emit markdown to a plain-text SMS gateway.

**M3 — Device companion apps (optional, see §8).** macOS menu bar first, as a thin wrapper around the existing web UI + a notification hook. iOS/Android behind a much higher bar — OpenClaw shipped all three but the ROI for a single-user system is questionable.

**M4 — Cross-channel thread stitching (evidence-gated).** If Ian messages Loki on Telegram, then follows up on email about the same task, the threads should stitch into one session. This is where Heimdall stops being "many doors to one voice" and starts being "one ongoing conversation regardless of door". Gated on §9 Q3 (identity mapping across channels) being resolved — stitching phone-number ≠ email-address ≠ Telegram-user-id is the hard part, not the session-merge plumbing.

## 7. Relationship to Valhalla

Heimdall and Valhalla are independent tracks. Neither blocks the other. Composition points where the two designs *could* interact:

- **Per-role inbox routing.** In a Valhalla guild, a `loki-counsel` node could own `counsel@foqi.org` (email) and/or a dedicated Telegram bot; `loki-ledger` could own `ledger@…`. Heimdall provides the channel-adapter primitive; Valhalla provides the role/node primitive. The two compose by the adapter's config declaring which node owns which channel binding.
- **Channel dispatch as a Valhalla bid input.** A node claiming a focus could consider the channel it arrived through as part of the fit score. (Counsel bids higher on focuses that arrived via `counsel@`.) This is a *nice-to-have*, not load-bearing.
- **Cross-operator channels (§5.4 of Valhalla).** Valhalla's M3 introduces per-operator keypairs for cross-operator transport (Nostr default). Heimdall does **not** intersect with this. Operator-to-operator transport is a Valhalla concern; operator-to-user transport is a Heimdall concern. If Nostr also happens to be useful as a user-facing channel, it lands as a Heimdall adapter independently from its Valhalla role.

**Deliberate non-intersections.** Heimdall does not introduce any of: a shared focus queue, a claim-based dispatcher, a Git-spine commit protocol, per-operator keypairs, or Lightning Network pricing. Those are all Valhalla's. Valhalla does not introduce any of: a channel adapter protocol, a normalized ChannelEvent envelope, a capability matrix, or device companion apps. Those are all Heimdall's. Keep the docs separate, keep the milestones separate, and allow either track to be paused without blocking the other.

## 8. Device companion apps — the expensive horizon

OpenClaw ships a real macOS menu-bar app, a real iOS app, and a real Android app (`apps/macos/`, `apps/ios/`, `apps/android/` in their repo — all are full Xcode/Gradle/Swift Package trees, not stubs). Device-spanning presence is a real differentiator for personal AI, and the Heimdall doc must acknowledge it honestly rather than quietly dropping it.

Honest assessment for Foci:

- **macOS menu bar** is plausibly cheap — it is a SwiftUI or Tauri wrapper around the existing localhost:7860 surface plus a native notification hook. If Ian is Mac-primary, this is a weekend project with real UX value.
- **iOS and Android** are expensive. Native mobile development is not Foci's existing competency, the App Store/Play Store review surface adds governance cost, push-notification infrastructure is its own subproject, and the user-value story (over and above "Telegram works on your phone") is weak unless there's a specific thing a native app does that a messaging channel cannot — continuous voice wake-word being the canonical example.
- **Continuous voice / wake-word** is interesting but OpenClaw's own docs admit Android currently uses "a manual mic flow" rather than always-on audio. This is not yet a solved problem even in the reference project, and going after it pre-M2 would be a huge scope-creep for a system that does not yet have a settled channel protocol.

Recommended position: **M3 macOS menu bar only, iOS/Android deferred pending specific user-value justification.** Device companion apps are listed as a Heimdall concern so they have a home in the design register, not so they ship soon.

## 9. Open questions

1. **Outbound skill shape.** Is every channel's `send()` exposed as a separate skill in the planner's skill matrix (`TelegramSkill`, `WhatsAppSkill`, …), or as a single `ChannelSkill` that takes a channel-id argument? Leaning toward single `ChannelSkill` for planner-context economy, but the separate-skill shape matches the existing EmailSkill precedent. Decide before M1's email port.
2. **Per-channel proactivity.** Should the proactivity cap be per-channel? "Telegram can be proactivity-3 but outbound email stays proactivity-2." Today proactivity is global. Matters more once channel count > 1.
3. **Identity mapping.** A message from Ian via Telegram is Ian; a message via a public Discord server is a known user in a known community. How does Heimdall express sender-identity and sender-trust to the planner? The current system treats the HMAC-signed `/api/triggers/inbound` source as implicitly trusted; that does not generalize once any adapter accepts unauthenticated public-channel traffic.
4. **Rate-limit and abuse surface.** A public Telegram or Discord bot is a public endpoint; public endpoints get spam. The TriggerLedger's existing rate-limit (60/min/IP per triggers config) is not expressive enough for per-user or per-channel shaping. Needs design before any public-channel adapter is exposed.
5. **Unified inbox vs per-channel view.** M2 assumes Ian wants one unified inbox view in the Svelte UI. Valid assumption or wrong default? If Ian actually prefers per-channel tabs, M2's UI work is different.
6. **Relationship to the observation log.** Every ChannelEvent should land in the observation log (`self_improvement_loop.md`'s substrate) with `channel=<name>` tagged. Is channel-of-origin a useful dimension for the miner to learn over? Cheap to capture; active mining deferred until the log has depth on at least two channels.
7. **Capability matrix scope creep.** OpenClaw's capability matrix is large (reactions, typing, edits, threads, polls, voice-notes, location, files, …). Foci only needs a subset on day one. Start with `{text, reply, attachment, markdown_level}` and resist growth until a specific planner behavior needs more.
8. **What happens when a channel dies.** A Telegram bot can be revoked, a WhatsApp number can be banned, a Signal daemon can desync. What's the degradation story — silent failure, PushNotification to Ian, something else? Analogue of Valhalla's "degrades transparently to single-node" design rule, but for channels.

## 10. Non-goals

- **Not a federation.** Heimdall scales *user surfaces*, not *Loki capacity*. If Ian needs more Loki attention, that's Valhalla. If Ian needs to be reachable on Telegram, that's Heimdall.
- **Not a new LLM routing layer.** Channel arrival does not influence provider choice. The existing provider fan-out + health registry + circuit breaker are unchanged.
- **Not a conversational-state redesign.** Sessions and the observation log stay exactly as they are. Heimdall adds a `channel` tag to incoming events and otherwise hands off to existing infrastructure.
- **Not a voice/wake-word project.** Even though device companion apps in M3 *could* host voice, Heimdall's v0.1 scope is text/messaging channels only. §8 mentions voice as the canonical native-app-over-messenger justification because acknowledging it is honest; shipping it is not. If M3's macOS menu bar lands cleanly, a voice follow-up doc becomes possible — not promised, and explicitly out of this design's scope.
- **Not a replacement for the trigger ingress.** `/api/triggers/inbound` stays as the generic HMAC-signed webhook entry point for *unnamed* inbound events (cron, manual pokes, ad-hoc scripts). Heimdall adapters live *alongside* it, not instead of it.
- **Not an attempt to match OpenClaw's 24-channel count.** The abstraction is the deliverable; 20+ channels is not a goal.
