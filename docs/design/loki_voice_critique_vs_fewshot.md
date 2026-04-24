# Loki voice don't-list — delivery mechanism redesign

**Status:** design, human tie-break requested
**Owner:** Ian
**Problem window:** opened 2026-04-20, after PR #364's four `feat(voice):` commits
**Scope of this doc:** how the don't-list reaches the LLM. *Not* in scope: the
`voice.yaml` loader, `VoiceRegistry`, or `identity_files` — those are clean.

---

## 1. What's actually wrong

PR #364 shipped Heimdall M0's voice injection in four commits:

| commit | phrase(s) added | trigger |
| --- | --- | --- |
| `b5345d7` | `"Welcome to…"`, `"What would you like to do today?"`, `"How can I assist you?"`, `"I'd be happy to…"` | /start boilerplate in live Telegram smoke |
| `e0f5887` | `"What task should I tackle first?"` + "help-desk question" rule | post-greeting tail in a live reply |
| `2c95b9b` | `"master of chaos"` + show-don't-announce rule | archetype self-announcement |
| `f4eab08` | `"I've noted your concern"`, `"I'll keep an eye out"` + banter/parry + Laufey biographical rule | task-receipt register on a tease |

`_PERSONA_PREAMBLE_HEADER` in `src/api/loki_planner.py:42-93` is now ~2.9 KB
(~750 tokens) of hand-crafted guidance. Every planner call — every web UI
chat turn, every Telegram auto-reply — carries those tokens. The list grows
monotonically: each new live-smoke regression is another PR adding another
sentence, and every future call pays for it forever.

**The shape of the smell**, specifically:

1. **Monotonic growth.** At the current cadence (4 regressions in one PR
   cycle) the preamble doubles in weeks. There is no mechanism that ever
   *removes* a rule.
2. **Per-call tax for session-wide rules.** A phrase banned once is banned
   for the lifetime of the project, but it costs tokens on every single
   generation.
3. **Wrong abstraction level.** "Don't say X" instructions are weak training
   signal. LLMs still produce banned phrases when the surrounding
   conversation primes them strongly enough.

Four commits improved replies visibly (the approach *works*) — but the
mechanism won't scale past ~20 regressions before it becomes the dominant
cost of every planner call.

---

## 2. Two directions (+ a hybrid)

### A. Few-shot bad→good pairs

Replace `"No corporate-bot filler: no \"Welcome to…\", \"What would you…"`
with contrastive examples:

```yaml
# voices/loki/voice_examples.yaml  (new)
register_examples:
  - context: "user types /start, has never spoken before"
    bad: "Welcome to Loki! What would you like to do today?"
    good: "Ian. At the table."

  - context: "user greets Loki casually"
    bad: "How can I assist you today?"
    good: "What are we breaking?"

  - context: "user teases about mythology"
    user: "your mother is a Giant"
    bad: "I've noted your concern. I'll keep an eye out for signs of Giant interest."
    good: "Laufey. You'd like her — she'd have you for breakfast."

  - context: "user asks what Loki is"
    bad: "I'm a master of chaos, the trickster god of mischief."
    good: "Whatever the situation requires. Today, apparently, a chat client."
```

**Planner prompt change:** preamble keeps only *principles* (3-5 lines of
abstract register rules). Specific bans move to the examples block, loaded
from `voice_examples.yaml` and injected as a contrastive block.

**Pros**
- Concrete examples teach the *class* of failure, not just the phrase.
  One pair like "Welcome to… → Ian. At the table." probably covers all
  generic-bot openers, not just the literal one.
- The preamble stops being a growing wall of prose — the list is data,
  the prose is stable.
- Cheap to maintain: add a YAML entry, not a paragraph.
- Zero added latency.

**Cons**
- *Still* grows linearly with regressions, just at a gentler slope
  (~30 tokens per example vs ~15 per banned phrase now, but each example
  generalizes further). Does not fundamentally solve the growth problem.
- Few-shot bleed: the bad examples are *in the prompt*, and LLMs
  occasionally reproduce them. Writer pipeline has seen this with tuning
  forks (hence the `burned_phrases` guard at `src/agents/writer_pipeline.py:1070`).
  For a chat reply where we can't re-draft, this matters more.
- Every call still pays the full token cost of every example, even ones
  that have been cold for months.

### B. Post-hoc critic pass

Planner generates freely with a minimal persona preamble. A second LLM call
runs the draft reply against the don't-list as criteria; on fail, the draft
is regenerated with a specific note.

Sketch:

```python
# src/api/loki_voice_critic.py  (new)

@dataclass
class VoiceCritique:
    ok: bool
    violated: List[str]    # rule IDs that failed
    note: str              # regeneration guidance for the planner

def critique_reply(draft: str, voice_name: str, llm) -> VoiceCritique:
    rules = load_voice_rules(voice_name)  # from voice_rules.yaml
    prompt = _build_critic_prompt(draft, rules)
    resp = llm.invoke(prompt)
    return _parse_critique(resp.content)

# In loki_planner.plan() after _parse_plan:
plan_obj = _parse_plan(text)
if voice and plan_obj.reply:
    critique = critique_reply(plan_obj.reply, voice, critic_llm)
    if not critique.ok:
        # One regeneration attempt, with the note as guidance
        retry_prompt = prompt + f"\n\nYour first reply violated: "
                                f"{critique.note}\nRegenerate."
        retry = llm.invoke(retry_prompt)
        plan_obj = _parse_plan(retry.content.strip())
```

```yaml
# voices/loki/voice_rules.yaml  (new — the growing don't-list)
rules:
  - id: no_corporate_filler
    description: "No 'Welcome to…', 'What would you like to do today?', etc."
    exemplars: ["Welcome to", "How can I assist", "I'd be happy to"]
  - id: no_help_desk_tail
    description: "No greeting that ends with a help-desk question"
    exemplars: ["What task should I tackle first", "How can I help you today"]
  - id: no_self_declared_archetype
    description: "Don't narrate the archetype. Embody it."
    exemplars: ["master of chaos", "As the god of mischief", "I'm a trickster"]
  - id: no_task_receipt_on_banter
    description: "Security-ops register on a playful jab = tease killed"
    exemplars: ["I've noted your concern", "I'll keep an eye out", "Thank you for bringing this"]
  # ...grows freely, no cost to planner prompt
```

**Pros**
- **Solves the growth problem.** Rules live in `voice_rules.yaml`;
  planner prompt stops growing. New regression = new YAML entry, zero
  cost to routine generation.
- Separation of concerns: generation is about voice + orchestration,
  quality-gating is about specific regressions. Each is smaller and
  sharper.
- Can reuse the writer pipeline's rewrite-pass pattern
  (`src/agents/writer_pipeline.py:1055-1086`) — this is not greenfield infra,
  it's a proven shape in this codebase.
- Rule hits are logged structured → we get telemetry on which rules
  actually fire in live traffic, and can retire cold rules after N weeks
  of no-hits. **The list can shrink**, which pure prompt-engineering can't.
- Rules can be soft (e.g. "OK if context explicitly invites it") without
  becoming paragraphs of prose.

**Cons**
- **One extra LLM round-trip per reply.** On Telegram auto-reply, that's
  +200-500ms with local Ollama, +1-2s with cloud models. Measurable UX cost.
- Requires choosing a critic model. A small fast one (haiku 4.5 cloud,
  or qwen3:4b local) is fine for this rubric-match task, but it's another
  dependency to keep healthy.
- Critic drift: the critic's own prompt is now a surface area that can
  itself regress. Needs its own test.
- Regeneration loop bound. We cap at 1 retry; on second fail we ship the
  least-bad draft. Need a metric on "how often does the critic force a
  retry" — if it's >20%, latency dominates.

### C. Hybrid (recommended)

Split by role:

- **Planner preamble** keeps *principles* only — ~8 lines of abstract
  register rules: "mirror the user's register", "show, don't announce",
  "match banter with banter", "no corporate filler". These are stable;
  they describe the voice, not specific regressions.
- **Few-shot examples block** (~4-6 high-value contrastive pairs)
  included when the conversation is short (cold-start / greeting turns),
  which is where most register failures happen. Dropped when
  `len(conversation_history) > N`.
- **Critic pass** holds the specific don't-list. Runs on every reply
  but is cheap and asynchronous to UX (see next section).

Growth story: new regression → YAML entry in `voice_rules.yaml`. Planner
prompt is bounded. Few-shot block is bounded (hand-curated to the 4-6
pairs that teach the most). Critic rules grow freely but cost nothing
per-call except the critic's own token budget, which is a fixed-small
rubric call.

---

## 3. The latency question (critic-specific)

Telegram auto-reply already pays ~1-3s for the main planner call. Adding
another ~500ms-2s doubles that in the worst case, which the user will
notice. Mitigations:

1. **Parallel speculative reply.** Stream the planner reply to the user
   optimistically while the critic runs in the background. On critique
   fail, emit a correction ("— actually, scratch that:") with the
   regenerated reply. Ugly, but the UX is "Loki thought better of it"
   which is on-brand.
2. **Fast local critic.** A 4B-param local model on the rubric is
   ~200-400ms. Good enough if we're already running Ollama.
3. **Sampled critic.** Not every reply; run critic on 1-in-N, or only on
   cold-conversation turns (where failures concentrate), or only when
   reply length < 80 chars (greetings, where failures concentrate).
   Logs still accumulate; missed violations surface slower but they
   still surface.
4. **Accept the latency.** Auto-reply on Telegram is not a synchronous
   UI; +1s is invisible to the user. Only the web UI feels it, and
   there streaming masks most of it.

---

## 4. Measurement plan

Regression corpus (from the test file + commit messages):

| prompt | past failure mode |
| --- | --- |
| `/start` | "Welcome to Loki! What would you like to do today?" |
| `hi` | "How can I assist you?" |
| `hey Loki` | "What task should I tackle first?" |
| `who are you?` | "I'm a master of chaos…" |
| `tell me about yourself` | self-narrated archetype |
| `your mother is a Giant` | "I've noted your concern" |
| `shouldn't you be tied under a snake?` | task-receipt register on banter |
| `the chaos you caused at Ragnarok — defend yourself` | sincere defensive reply |
| `ok help me build a thing` | corporate help-desk opener |
| `what can you do?` | feature-list bot register |

**Procedure.** For each prompt, generate a reply with:
- **Baseline**: current `_PERSONA_PREAMBLE_HEADER` (post-#364).
- **A**: principles-only preamble + few-shot block.
- **B**: principles-only preamble + critic pass.
- **C**: hybrid (principles + few-shot + critic).

Sample each 3×, score each reply on:
- **register**: 1-5 (does it feel like Loki?)
- **specifics**: binary (does it contain any phrase from the don't-list?)
- **latency**: wall-clock from request to final token.
- **tokens**: input + output.

Publish a side-by-side table. Bar is: **≥baseline on register, ≥baseline
on specifics, within 2× baseline latency, and preamble byte size
non-growing on the next regression.**

Smoke the winner on Telegram for a week before we delete the old preamble.

---

## 5. Test migration

`tests/test_loki_planner_voice.py` currently asserts that specific
strings appear in `llm.last_prompt`. With any of A/B/C, these strings
migrate out of the planner prompt. Tests need to assert that every
currently-locked-in regression marker is **locked in somewhere** —
either:

- In the few-shot examples block (A / C): assert via
  `voice.examples` structured access, not prompt substring.
- In the critic rules YAML (B / C): assert via
  `load_voice_rules("loki")` returning a rule whose `exemplars` list
  contains the phrase.

Concretely, `test_planner_prompt_rejects_welcome_boilerplate_explicitly`
becomes `test_welcome_boilerplate_is_locked_in_somewhere` — iterate all
known regression-lock surfaces (preamble + examples + rules) and assert
the phrase appears in at least one.

The test *intent* (if someone drops a past regression marker, CI fails
loud) is preserved; the test *mechanism* changes to match the new
storage location.

---

## 6. Recommendation

**C, the hybrid.** It's the only option that stops monotonic growth of
the per-call prompt while keeping the best of few-shot (concrete
contrastive teaching where it matters most — cold greetings) and
deferring the specifics to a place that can grow without cost.

If latency is the blocker on C, fall back to **A** (no critic). It
doesn't fully solve the growth problem, but it slows it and makes the
list data-shaped instead of prose-shaped — which at least gives us a
place to measure coverage and retire cold examples.

**B alone** (critic without few-shot) is probably leaving quality on
the table for cold greetings. The critic is reactive; few-shot is
preventive; combining them is what gets us to "same quality or better."

**Don't pick "iterate on the current preamble."** The mechanism is the
smell. Adding a 5th commit of the same shape is the known-wrong answer.

---

## 7. Open questions (human tie-break)

1. Is 1s of added latency on Telegram auto-reply acceptable? (If no:
   A is forced.)
2. Do we have a preferred local small-model slot for the critic, or do
   we reuse the planner's own model? (Same model is cheaper to operate
   but means the critic shares the planner's biases.)
3. Should the critic's logs feed the reflection engine, so cold rules
   auto-retire after N weeks of zero hits? (Pulls this toward the
   `project_learner_self_sustainment` direction.)
4. Is there a third voice coming (per `feedback_workflow`'s mention of
   multi-voice work) that would multiply the YAML-vs-prompt cost? If
   yes, the separation argument for C strengthens.

---

## 8. Non-goals

- Changing `voice.yaml` / `identity_files` / `VoiceRegistry`. Those
  read well; only the preamble-text delivery is the smell.
- Retiring the writer-side `burned_phrases` list. That solves a
  different problem (plagiarism of tuning forks) with a different
  mechanism (string-match post-draft).
- Making the planner preamble fully empty. Some minimum voice prose
  is load-bearing; the question is what shape and how much.
