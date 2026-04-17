# Voices

Each subdirectory here is a **voice** the writer pipeline can embody.
The default voice, `loki`, ships with the repo; create a new directory
to add your own.

## What a voice is

A voice is four things:

1. **An identity** — who this person/persona is. Free-form files (YAML,
   markdown, plain text) describing the voice's self-concept, values,
   quirks, humor. These are injected into the writer's draft prompt as
   the voice's self-description.
2. **A style guide** — the operational rules for that voice's writing.
   Principles, a register table (how the voice sounds in each content
   type), a "never" list. Short enough to inject every draft.
3. **Tuning forks** — 2–5 example passages that demonstrate the voice
   at pitch. These are **never injected into prompts** (injecting them
   causes the model to reproduce them). Instead they're embedded and
   used post-draft: a draft whose cosine similarity to a fork is too
   high is flagged as plagiarism; one too far from any same-content-type
   fork is flagged as off-voice.
4. **A config** (`voice.yaml`) — thin pointer file that tells the
   pipeline where the three above live, plus byline, burned phrases,
   and a couple of optional preferences.

## Creating a new voice

Copy the template:

```bash
cp -r voices/TEMPLATE voices/anne
# then edit:
#   voices/anne/voice.yaml       — metadata + byline + burned lists
#   voices/anne/identity.md      — who the voice is
#   voices/anne/STYLE.md         — principles, registers, never-list
#   voices/anne/TUNING_FORKS.md  — 2–5 exemplar passages
```

The writer pipeline will pick it up automatically. Invoke via:

```bash
python -m src.agents.writer_pipeline \
  --voice anne --content-type op-ed --task "draft ..." \
  --target-file out/draft.md
```

Or from the API:

```
Writer parameters:
voice = anne
content_type = op-ed
target_file = /tmp/draft.md
...
```

Or from Python:

```python
from src.agents.writer_pipeline import WriterService, WriterRequest
result = WriterService.instance().draft(WriterRequest(
    task="...", voice="anne", content_type="op-ed",
    n_candidates=3,
))
```

## Available voices

Run `python -c "from src.voices import VoiceRegistry; print(VoiceRegistry.list_available())"`
or check the directory listing here.

## Authoring notes

- **Start with the tuning forks.** Write 2–3 short passages that sound
  exactly like the voice at its best. Everything else flows from these.
- **Keep the style guide terse.** Long guides dilute; short ones
  sharpen. The pipeline injects the whole guide every draft, so every
  line has to earn its place.
- **Do not put concrete phrases you don't want reused into the style
  guide.** "A graduate student in Utrecht" is a great example in a
  *human* style guide — but the model will lift it verbatim. Put
  concrete examples in the tuning forks instead (which aren't
  injected) or rephrase as abstractions in the style guide.
- **Expect to iterate.** A first-draft voice will produce first-draft
  prose. Read the output, note the drift patterns, add them to
  `burned_phrases` or the style guide's "never" list, fire again.
