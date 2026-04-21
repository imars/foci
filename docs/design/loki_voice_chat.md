# Loki voice-chat v0.1

**Status:** design v0.1, not yet green-lit
**Author:** drafted 2026-04-20
**Depends on:** [Heimdall M0](heimdall.md) ([PR #359](https://github.com/imars/foci/pull/359), unmerged) and the planner voice-injection fix ([PR #364](https://github.com/imars/foci/pull/364), unmerged). Neither has landed; this design assumes both ship first.
**Related:** [heimdall.md](heimdall.md), `voices/loki/voice.yaml`, `loki-site/VOICE.md`, `project_email_live.md`

## 1. Thesis

Loki today speaks only in text. The Heimdall M0 Telegram adapter ([PR #359](https://github.com/imars/foci/pull/359)) accepts text messages; the voice-injection fix ([PR #364](https://github.com/imars/foci/pull/364)) finally teaches the planner to reply in-register. The next obvious door, on the channel Heimdall already owns, is **voice notes** — Telegram's native audio-message format, already end-to-end encrypted in transit, already how Ian actually talks to his phone when typing is awkward.

Voice-chat v0.1's thesis is **inbound-first, text-out-by-default, spoken-Loki-as-a-follow-on.** The cheap, useful, boring first win is: Ian taps the mic on Telegram, speaks, Loki transcribes and replies in text. Speech synthesis is a second milestone, not a first — because the UX argument for replying in audio is weaker than the UX argument for accepting audio, and because TTS latency + cost + voice-quality all regress the round-trip in ways the planner-text path does not.

The name is "voice-chat" rather than "voice-mode" because Heimdall's frame is the right frame: it's a channel feature, not a new Loki. One voice (`voices/loki/voice.yaml`), many doors, now including one that listens.

## 2. Core design rules

1. **Audio is a capability, not a channel.** STT and TTS belong to a shared `src/audio/` module that Heimdall adapters call into. Telegram voice notes, WhatsApp audio, Signal voice messages, email-with-audio-attachment — all reuse the same STT/TTS path. No per-channel speech stacks.
2. **Reuse what's already wired; keep a local tier for resilience.** STT rides the existing `/api/transcribe` cascade (Groq → OpenAI → OpenRouter, `src/api/server.py:1559`); a `faster-whisper` local tier lands as the last fallback for offline/privacy. TTS is greenfield — ElevenLabs primary for the trickster voice, `piper` as local fallback. The local path must always work, even if it's rougher; cloud-first is a latency/quality choice on the default path, not an always-cloud policy.
3. **Inbound voice → text reply is the default.** Users send voice because *typing* is hard, not because *reading* is hard. Replies stay text by default. Audio-out is opt-in per sender (`channels.telegram.audio_reply: true`) and rate-shaped separately.
4. **Spoken voice is a separate voice profile, not a flag.** `voices/loki/voice_spoken.yaml` — different identity files, different never-list, different sentence-length calibration — lives next to `voice.yaml` and is selected by the adapter when the reply medium is audio. One source of truth for written Loki, one source for spoken Loki, no overlays fighting each other at prompt-assembly time.
5. **Markdown is not audio.** The planner sometimes emits code blocks, bullet lists, em-dashes, and compressed clauses that read gorgeously on screen and sound terrible when spoken. A **speech-normalization** step between planner output and TTS strips code fences, expands lists, swaps em-dashes for commas or pauses, and refuses to read URLs aloud beyond their domain.
6. **Mishearings are adversarial inputs.** "Build the server" and "kill the server" are one phoneme apart. When the planner's action plan for a `source=voice` message touches destructive capabilities, the planner must ask for confirmation in text before executing, regardless of proactivity level. Voice lowers transcription confidence; destructive actions raise the confirmation bar.

## 3. Provider picks

### 3.1 STT — reuse the existing cascade (Groq → OpenAI → OpenRouter), faster-whisper as an added local tier

Foci already has Whisper wired up. `src/api/server.py:1559-1650` implements `/api/transcribe` with a provider cascade — Groq's `whisper-large-v3-turbo` first, OpenAI's `whisper-1` second, OpenRouter's `openai/whisper-1` third — driven by whichever `*_API_KEY` is present. The web UI's MediaRecorder path (`ui/src/components/InputBar.svelte` → `transcribeAudio` in `ui/src/lib/api.js`) posts audio blobs to this endpoint. It works today, it is live, and any new voice surface should ride it rather than stand up a parallel STT stack.

**Primary: the existing cascade.** The Telegram adapter's voice-note handler downloads the OGG/OPUS blob from Telegram's CDN, then calls the same code path `/api/transcribe` exposes. Factor the inside of `transcribe_audio` into a reusable `src/audio/stt.py` helper so the HTTP endpoint and the adapter share one implementation; the endpoint becomes a thin wrapper. Cascade ordering is unchanged — Groq's `whisper-large-v3-turbo` is ~300ms for ≤10s clips and is the *already-winning* pick for exactly the reason the heimdall-style latency budget requires.

**Added tier: `faster-whisper` local, opt-in.** Kept on the table for two reasons the existing cascade cannot satisfy: (a) **offline / network-down resilience** — if every cloud key fails, local Whisper keeps voice-chat working at degraded latency; (b) **privacy-sensitive clips** — a future per-sender config flag ("this sender's audio never leaves the host") needs a local-only path. Ship it as the cascade's *last* fallback, after OpenRouter, behind `channels.telegram.stt.local_fallback: true`. Model weights cached to `~/.cache/foci/whisper/`; `small.en` default. This is explicitly a resilience/privacy tier, not the default — the cloud cascade is faster on commodity hardware and already works.

**Not picked:** Deepgram/AssemblyAI — optimized for streaming call-center use, wrong shape for short voice notes, no value-add over Groq for this profile. Apple SFSpeechRecognizer — macOS-only, locks us to the Mac node.

### 3.2 TTS — ElevenLabs (primary), Piper (local fallback)

**Primary: ElevenLabs Turbo v2.5, one cloned voice seed.** The trickster register *depends on inflection* — dry, wry, the pause before the punchline. Cheap TTS (OpenAI `tts-1`, macOS `say`, Azure Neural) can produce intelligible speech but cannot produce *Loki*. Cartesia Sonic is in the same class as ElevenLabs on quality and ~2× faster; it is the near-miss alternative and may replace ElevenLabs once a voice clone exists there worth using. ElevenLabs wins for v0.1 on the existing clone-voice tooling maturity and a deeper speaker library to audition.

**Local fallback: `piper` with a mid-tier English voice (`en_GB-alba-medium` or similar).** Piper runs on CPU, produces passable-to-flat speech, costs nothing, and is the right behaviour when the ElevenLabs quota trips or the network drops. The user experience is "your Loki sounds tired today" — not "Loki is silent".

**Not picked:** macOS `say` — robotic; reads punctuation; breaks the register on every sentence. OpenAI `tts-1` / `tts-1-hd` — fine voices, no trickster voice worth cloning onto, no customization story. Coqui XTTS — local clone-capable and tempting, but ships without the voice-seed discipline Foci already applies via ElevenLabs and pushes the "clone-Loki" problem into our build chain instead of a vendor's.

## 4. Spoken-Loki: a separate voice profile

Argument for a separate `voices/loki/voice_spoken.yaml` rather than an overlay:

1. **Different medium, different rules.** Voice.yaml's `identity_files` and `burned_phrases` were tuned for short prose. Spoken Loki has constraints the written voice does not: no code blocks ever (they can't be spoken); no em-dashes (TTS reads them as words or as awkward pauses); no one-sharp-image metaphors that require the reader to pause and visualise (audio doesn't pause, the listener keeps going); no compressed clauses that work on the page because the eye can re-read them. Trying to express all of this as an overlay means the overlay is bigger than the base, at which point it is a separate voice pretending otherwise.
2. **Separate `never` list.** Written Loki bans "I'd be happy to help"; spoken Loki additionally bans markdown artefacts ("star star important star star"), bulleted enumerations ("one. two. three."), and ALL-CAPS emphasis (TTS spells them). Keeping the two lists physically separate lets the planner be voice-aware without a forest of `if medium == "audio":` checks.
3. **Different humor calibration.** The written voice relies on *surprise via compression* — a clause that lands because it's tight on the page. Audio humor lands on *timing* — a beat before the punchline, an "…" that a TTS system actually honours. The `voice_spoken.yaml` identity file can lean into asides, rhetorical pauses, and sentence-final tags; `voice.yaml` deliberately avoids all three.
4. **Different mythic-phrasing gate.** "The fire that keeps the gods honest" reads well; spoken aloud it sounds theatrical. Spoken Loki keeps the mythic register *lighter* — one image per several turns, not one per piece.

Concrete sketch of what `voice_spoken.yaml` differs on (full content is for the M2 PR, not this doc):

- `identity_files`: adds `voices/loki/spoken_register.md` — a short style note with the rules above
- `burned_phrases`: inherits from written + adds spoken-specific echoes ("tired today", "before I begin")
- `never`: adds markdown-artefact patterns and TTS-breaking glyphs
- `target_sentence_length`: "6–14 words" vs written's "varied; some long"
- `model_hint`: may force a different LLM if the spoken register needs a chattier base

The planner picks the voice profile from the outbound adapter's medium, not from a runtime flag. `adapter.send(content, medium="audio")` → planner called with `voice="loki_spoken"`; `medium="text"` → `voice="loki"`. One switch point.

## 5. Round-trip shape

**Default: inbound audio → planner → outbound text.** The adapter receives a Telegram voice note, runs STT, spawns the task with the transcript as the prompt (and `source=voice` on the ChannelEvent), the planner produces a text reply, the adapter sends text back. This is the cheapest path that delivers most of the value — users who voice-messaged because typing was awkward get a useful reply they can also read later, scroll back to, and search.

**Opt-in: inbound audio → planner → outbound audio.** Per-sender flag (`channels.telegram.senders.<id>.audio_reply: true`). When enabled, the planner uses the spoken-voice profile, the reply passes through the speech-normalization step (§6), and the adapter sends a Telegram voice note instead of a text message. Audio-out is *always* also logged as text in the session transcript — the observation log never loses grep-ability.

**Why not "inbound audio → outbound audio" by default:** because reading audio back is expensive (TTS cost), slow (1–3s added latency), and worse UX for the common case (user is typing-constrained, not reading-constrained). The opt-in exists for specific scenarios — driving, cooking, accessibility — where the audio-out tradeoff actually flips positive for that user.

## 6. Where the code lives

```
src/audio/
  __init__.py
  stt.py              # Protocol + faster-whisper impl + Groq fallback
  tts.py              # Protocol + ElevenLabs impl + Piper fallback
  normalize.py        # markdown → speakable text; the strip/rewrite step
  quota.py            # per-day cost ledger; trip to local fallback on breach
src/channels/telegram/
  adapter.py          # extended: handle_inbound branches on voice vs text
                      # send() gains `medium="text"|"audio"` parameter
  audio.py            # thin glue: OGG/OPUS decode, pass to src/audio/stt
voices/loki/
  voice.yaml          # unchanged
  voice_spoken.yaml   # new — §4
  spoken_register.md  # new — identity file for voice_spoken
```

Rationale for the seam:

- **`src/audio/` is orthogonal to Heimdall.** STT and TTS are not channel adapters; they are capabilities adapters *call*. Putting them under `src/channels/` would falsely imply a new channel is needed to get voice, and would force WhatsApp's and Signal's eventual audio handling to duplicate the stack.
- **Not `src/skills/stt_skill.py`.** The planner does not decide to transcribe — the adapter does, before the planner ever sees the event. Skills are things the planner *chooses*; STT is something that happens *before* the planner runs. Skill-shape would be a category error.
- **The Telegram adapter grows, it does not fork.** `handle_inbound` already branches on message type for text; voice adds a branch that calls into `src/audio/stt` and then produces a `ChannelEvent` with `text=<transcript>` and `raw.voice_ref=<file_id>`. Downstream (spawn → planner → outbound) is unchanged for the default text-out case.

## 7. Latency budget

Target P50 for voice-note → text reply: **3.5s**, measured from Telegram's webhook ingress to the outbound `sendMessage` call.

- Telegram webhook → adapter handler: ~100ms
- OGG/OPUS download from Telegram's CDN: ~150ms (typical 5–15s voice note, ~50KB)
- STT (Groq `whisper-large-v3-turbo` cascade primary): ~300ms for a 10s clip
- `spawn_from_trigger` + session setup: ~150ms
- Planner LLM call (Sonnet default): ~1500ms
- Telegram `sendMessage`: ~200ms
- **Budget headroom: ~1100ms** for log writes, capability checks, normalization, and slack against the `whisper-large-v3-turbo` tail latency. Local-fallback path (faster-whisper on host) is ~800ms and still fits the P50; the headroom shrinks to ~600ms but the budget holds.

Target P50 for voice-note → voice reply (opt-in M1): **6s.** TTS adds ~1.5s (ElevenLabs Turbo v2.5 for a ~15–25-word reply) plus ~600ms to upload the OGG back to Telegram. P95 on the audio path is allowed to drift past 10s before it's a bug; P50 past 7s is.

Regressions past budget trip the Groq STT fallback (if STT was the culprit) and the Piper TTS fallback (if TTS was). The quota module (§8) owns the trip logic.

## 8. Cost guardrails

**Daily caps, enforced in `src/audio/quota.py`:**

- STT: **30 minutes of cloud-transcribed audio / day** across the whole cascade. At Groq's ~$0.04/hr that's ~$0.60 worst case — a trivial number, but the cap exists to cage a misconfigured loop, not for billing control. On breach, the cascade rolls forward to the local `faster-whisper` tier for the rest of the day (degrades from ~300ms to ~800ms per clip).
- TTS: **5 minutes of synthesized audio / day** via ElevenLabs. Typical reply is 5–10s of audio; 5 minutes is 30–60 replies. Beyond that, fallback to Piper without notifying the sender (quieter degradation than a failure message).

Cost is read, not estimated — both providers return character/audio counts on the response; the quota ledger reads the real number. Breach behaviour is *silent fallback*, not *error-out* — the voice path should never fail closed just because it got expensive. An operator notification via PushNotification fires on the first fallback of the day; subsequent fallbacks that day are silent until the next UTC reset.

## 9. Security and authorization

**Mishearings are the threat.** STT can return "`kill` the server" when the user said "`build` the server", "`delete` the old one" when the user said "`check` the old one". Single phoneme swaps. Some of them matter.

**Rule: when `source=voice` and the planner's action plan calls any destructive skill (`git push`, `rm`, process-kill, email-send, scheduled-task-create), the planner replies in text with the proposed action and asks for confirmation.** This does not depend on proactivity level. Proactivity-3 still confirms when the trigger is voice. The confirmation step lands the transcript in writing, so "did I really ask that?" is answerable by scrolling up.

**Further:**

- The transcript text lands in the session transcript *and* in the observation log with `source=voice` tagged — the written record is unambiguous even if the audio file is ephemeral.
- Audio files are **not retained by default.** STT runs on the downloaded blob, the transcript is saved, the blob is deleted. The Telegram `file_id` is retained (it's just a pointer; Telegram retains the file, not Foci), so re-transcription on demand is possible during a 24-hour window. Retention beyond that is an operator opt-in, not a default.
- HMAC and allowlist checks from Heimdall M0 are unchanged. A voice note from a non-allowlisted sender is `blocked` at the adapter layer and never reaches STT — no "oh but it might be Ian" transcription-on-unknown-sender leak.
- Per-sender `audio_reply: true` is Ian-only at M0/M1. Granting audio-out to a non-Ian sender is a §10 future concern.

## 10. Milestones

**M0 — inbound voice → text reply.** Factor the existing `/api/transcribe` cascade (Groq → OpenAI → OpenRouter) into `src/audio/stt.py`; the HTTP endpoint becomes a wrapper. Telegram adapter's `handle_inbound` parses voice-note payloads, downloads the OGG from Telegram's CDN, calls the shared helper, and builds a `ChannelEvent` with the transcript and `source=voice`. Planner replies in text using the *existing* `voices/loki/voice.yaml` persona from [PR #364](https://github.com/imars/foci/pull/364). Destructive-action confirmation gate (§9) lands here. No TTS. No spoken-voice profile. No `faster-whisper` local tier yet (the cascade covers it). **Smallest visible win** — the STT half shipped end-to-end on infrastructure that's already running, the expensive half deferred.

**M0.5 — `faster-whisper` local tier (small, optional).** Add the local fallback behind `channels.telegram.stt.local_fallback: true`. One-time weight download, cached to `~/.cache/foci/whisper/`. Trips when every cloud key is missing or the daily cap is breached. Explicitly a resilience milestone, not a feature milestone — it earns its place only if the cloud cascade falls over in practice.

**M1 — outbound TTS, opt-in per sender.** `src/audio/tts.py` with ElevenLabs primary + Piper fallback. `src/audio/normalize.py` — the markdown → speakable text step. Telegram adapter's `send()` gains `medium="audio"` and produces a voice-note. `channels.telegram.senders.<id>.audio_reply` wiring. Still using the written-voice profile — the mismatch between written-voice prompts and spoken-voice output is observable here, which is the motivation for M2.

**M2 — spoken-Loki voice profile.** `voices/loki/voice_spoken.yaml` + `voices/loki/spoken_register.md`. The planner selects the voice based on outbound medium, as in §4. Tuning-fork calibration for spoken audio — a small corpus of "this sounds right read aloud" snippets the post-draft voice-resonance check compares against, parallel to `VOICE_TUNING_FORKS.md`'s role for written Loki.

**M3 — cost & latency hardening (evidence-gated).** Real data from M1+M2 reveals where the actual P50 sits. Likely work: Cartesia bake-off vs ElevenLabs (cheaper + faster if quality holds); whether the Groq-first cascade order still wins (OpenAI may have closed the gap); whether `base.en` or `small.en` is the right default on the `faster-whisper` local tier for the real distribution of clip lengths. Gated on having ≥1000 real voice-chat turns to measure over.

**Deferred, explicitly:** streaming STT (transcribe while the user is still speaking); wake-word / always-on listening (a native-app concern, Heimdall §8's M3 territory); multi-speaker diarization (group chats); non-English STT (`.en` model is fine for v0.1).

## 11. Relationship to Heimdall

Voice-chat is **a Heimdall adapter extension plus a shared capability module.** It does not introduce:

- A new channel adapter protocol — the existing `ChannelAdapter` protocol in `src/channels/types.py` is sufficient.
- A new session model — `ChannelEvent.text = <transcript>` means sessions stay transcript-indexed, which is the correct grain.
- A new skill surface to the planner — STT runs before the planner, TTS runs after; the planner sees text both ways.
- A new identity/trust model — the existing allowlist and HMAC verification are unchanged.

Concrete Heimdall coupling: this design adds one optional capability flag (`Capability.AUDIO`) to `src/channels/types.py` and grows `send()`'s signature by one keyword argument (`medium: Literal["text", "audio"] = "text"`). Both are additive and do not break existing adapters — an adapter that doesn't advertise `AUDIO` simply raises `CapabilityUnavailable` when `medium="audio"` is requested, which is the same behaviour the capability matrix already specifies.

## 12. Open questions

1. **Voice-seed licensing.** The trickster ElevenLabs clone needs either a consented voice donor or a synthetic-seed-assembled voice. The latter is lower-risk; the former sounds better. Pick before M1.
2. **Speech-normalization as a planner concern vs a post-planner concern.** §2 rule 5 puts it post-planner (adapter strips markdown before TTS). Alternative: teach the planner's `voice_spoken` profile to not emit markdown in the first place, and the normalizer becomes a safety net, not a primary transform. The post-planner path is simpler and lands first; the spoken-voice-profile path, once M2 ships, should reduce the normalizer's load to near-zero. Revisit the seam after M2.
3. **Confirmation-gate ergonomics.** Destructive action + voice source = text confirmation (§9). But what counts as destructive is a matter of taste — does "reply to this email" count? Does "send a calendar invite"? Needs an allow/deny list before M0 ships, not after.
4. **Group-chat voice notes.** Telegram bots can be added to groups. A voice note in a group with multiple speakers will transcribe as one speaker's stream-of-consciousness. Out of scope for v0.1; flagged here because M2 is the moment someone will ask "why doesn't this work in the family group chat".
5. **Observation log size.** Voice-chat turns carry a transcript *and* a reference to the audio. How much of the audio metadata (duration, language-detect confidence, STT latency) lands in the log, and is it useful for the miner? Cheap to capture; active mining deferred until a corpus exists.
6. **What if the user prefers Cartesia's Sonic voice today?** ElevenLabs is picked for maturity, not for being permanently better. The `tts.py` protocol should accept a provider swap without every caller needing to know. Straightforward if done on day one; a minor pain to retrofit. Ensure the M1 implementation honours this.

## 13. Non-goals

- **Not a real-time voice call.** Voice-chat is asynchronous voice *notes*, not a two-way call. Real-time interactive voice (barge-in, turn-taking, VAD) is its own order of magnitude of complexity and has no v0.1 story.
- **Not a wake-word / always-on listener.** That is a native-app concern and belongs to Heimdall's deferred M3 (`heimdall.md` §8). Voice-chat v0.1 is strictly user-initiated per message.
- **Not a voice-cloning research project.** A single trickster voice seed, picked once, used everywhere. Multi-voice experiments belong to the writer-pipeline track ([#285](https://github.com/imars/foci/pull/285)), not this one.
- **Not a new channel.** Voice-chat rides inside existing Heimdall adapters. Telegram gains audio. WhatsApp will gain audio when it lands. There is no `src/channels/voice/` directory and there will not be one.
- **Not a way to bypass the proactivity cap.** Voice notes do not raise trust or lower confirmation thresholds; they *lower* them (§9). "Spoken word is more authoritative" is the opposite of the correct policy for a channel where STT can mis-hear one phoneme and mean something different.
- **Not an upgrade to the text-voice calibration.** Written-Loki stays written-Loki. Spoken-Loki is a separate profile. If M2's spoken-voice work surfaces improvements that also apply to writing, they merge back via a separate PR with the written-voice owners reviewing — the two tracks must not cross-contaminate.
