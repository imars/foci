# Voices (focus_026)

Foci's [Writer agent](../config/agents/writer.md) (focus_025) is
voice-agnostic by design — it produces prose in whichever **voice**
the caller passes in. A voice is a directory under [voices/](../voices/)
that bundles four things:

| Component | Form | Used as |
|-----------|------|---------|
| **Identity** | One or more files (YAML, markdown, plain) | Self-description injected as the voice's "who I am" |
| **Style guide** | `STYLE.md` | Operational rules + register table + never-list, injected on every draft |
| **Tuning forks** | `TUNING_FORKS.md` | 2–5 exemplar passages — **never injected**, embedded post-draft for similarity checks |
| **Config** | `voice.yaml` | Pointer to the above + byline template + burned phrases/topics + model hint |

The split exists for one reason: **injecting tuning forks causes the
model to reproduce them verbatim.** Identity + style are safe to
inject; forks must stay out of the prompt and only show up after
the draft, as a similarity check that flags either plagiarism (too
close to a fork) or off-voice drift (too far from any fork of the
same content type).

## Layout

```
voices/
├── README.md             ← contributor-facing setup notes
├── TEMPLATE/             ← cp -r to bootstrap a new voice
│   ├── identity.md
│   ├── STYLE.md
│   ├── TUNING_FORKS.md
│   └── voice.yaml
├── loki/                 ← the in-house Norse trickster voice
│   └── voice.yaml        ← points at src/agents/assistant/{Loki,önd}.yaml
│                            and loki-site/{VOICE.md,VOICE_TUNING_FORKS.md}
└── naturalist/           ← second shipped voice — proves the abstraction
    ├── identity.md
    ├── STYLE.md
    ├── TUNING_FORKS.md
    └── voice.yaml
```

## How injection works at runtime

[WriterService.draft(WriterRequest)](../src/agents/writer_pipeline.py)
runs in three modes:

1. **Single-candidate** — one draft. Identity + style are concatenated
   into the writer's user prompt; tuning forks are NOT in the prompt.
2. **Ensemble (`n_candidates>1`)** — generate N drafts in parallel,
   embed each, rerank by composite score (style adherence + on-voice
   distance to nearest same-content-type fork + non-plagiarism
   distance). Embedding cache keeps reranking under 200ms for N≤5.
3. **Multi-voice (`voices: [a, b, c]`)** — round-robin sections to
   different voices for a multi-author piece. Per-voice byline
   survives into the rendered output.

## The two zero-cost guards

Before the embedding rerank runs, two cheaper checks have already
fired:

- **`burned_phrases`** in [voice.yaml](../voices/loki/voice.yaml) —
  phrases the writer has historically reproduced verbatim. First-line
  string match rejects exact echoes without an embedding call.
- **`burned_topics`** — thematic patterns the writer slips into when
  it can't find a fork phrase but still wants to write "the sort of
  thing this voice writes". Named in the draft prompt as DO-NOT
  topics.

These are voice-authored. The pipeline trusts them and rejects
matches without LLM intervention.

## Authoring a new voice

```bash
cp -r voices/TEMPLATE voices/anne
# then edit:
#   voices/anne/voice.yaml       — metadata + byline + burned lists
#   voices/anne/identity.md      — who this voice is
#   voices/anne/STYLE.md         — principles, registers, never-list
#   voices/anne/TUNING_FORKS.md  — 2–5 exemplar passages
```

[VoiceRegistry](../src/voices/voice.py) discovers the new directory
on next boot. From the API:

```
Writer parameters:
voice = anne
content_type = op-ed
target_file = /tmp/draft.md
```

From Python:

```python
from src.agents.writer_pipeline import WriterService, WriterRequest

result = WriterService.instance().draft(WriterRequest(
    task="...", voice="anne", content_type="op-ed",
    n_candidates=3,
))
```

From the CLI:

```bash
python -m src.agents.writer_pipeline \
  --voice anne --content-type op-ed --task "draft ..." \
  --target-file out/draft.md
```

## Authoring notes

- **Start with the tuning forks.** Write 2–3 short passages that sound
  exactly like the voice at its best. Everything else flows from these.
- **Keep the style guide terse.** Long guides dilute; short ones
  sharpen. The pipeline injects the whole guide every draft, so every
  line has to earn its place.
- **Do NOT put concrete phrases you don't want reused into the style
  guide.** Concrete examples in STYLE.md will be lifted verbatim.
  Put them in TUNING_FORKS.md (which is never injected) or rephrase
  as abstractions in STYLE.md.
- **Expect to iterate.** First-draft voices produce first-draft
  prose. Read the output, note drift patterns, add them to
  `burned_phrases` or the style guide's never-list, fire again.

## See also

- [voices/README.md](../voices/README.md) — contributor-facing setup
- [docs/AGENTS_AS_MARKDOWN.md](AGENTS_AS_MARKDOWN.md) — how Writer is
  loaded as a markdown agent
- [config/meta/focus_026.yaml](../config/meta/focus_026.yaml) —
  ship-criteria + invariants for the voice pipeline
- [config/meta/focus_025.yaml](../config/meta/focus_025.yaml) —
  Writer agent itself
