# Per-version "likes": pinning user-validated design across iterations

**Status:** design discussion, not yet green-lit
**Author:** drafted 2026-04-20 from conv6 equation-editor findings
**Related:** [per_concept_sub_projects.md](per_concept_sub_projects.md), [coder_model_selection.md](coder_model_selection.md); #304/#335 (surgical edit), #327/#330 (slug pinning), #337 (edit-only coder), #340 (todos)

## 1. Problem statement

A conversational Loki session produces a version tree: `out/<slug>/v1/`, `v2/`, `v3/`, … — one directory per coder run. Today the pipeline's only memory of "what is the base for the next fix turn" is **the most recent version on disk**. That's fine when each turn strictly improves on the last. It breaks the moment an earlier version is structurally better than a later one.

Conv6 (equation-editor, session `conv6-eqn-1776702398`, worktree `unruffled-franklin-e0284b`, 2026-04-20) is the canonical case. T1 produced `out/equation-solver/v1/equation-solver.html` (6036 chars): clean dark theme, labelled textarea, "Live Preview" section, MathJax CDN — the *design* was what the user wanted. One bug: `MathJax.typesetPromise` called before MathJax loaded. T2 produced v2 (6072 chars, surgical edit) with an async fix that introduced a new bug (`MathJax.startup` undefined). T3 iterated v3→v4→v5 (all rejected by the tester) and finally landed v6 with the defensive guard. Across v1→v6 the UI structure held (surgical mode earning its keep), but the user repeatedly mentioned that v1's overall design felt right. **There was no API for the user to say "this version's structure is the keeper."**

For complex apps the regression risk is higher: each fix turn can drop a styling choice, an unrelated feature, or a layout decision the user had explicitly validated earlier. The user has to keep re-stating preferences from scratch, and the coder has no reliable signal about which prior decisions to preserve. A "likes" mechanism lets the user pin a version (or later: a file, or a feature) as preferred, and the next fix turn uses it as the base instead of silently defaulting to `v_latest`.

### 1.1 Second grounded case — the Rubik's simulator

The `dreamy-aryabhata` worktree's `out/` tree contains **six different slugs** for conceptually the same project — `rubiks-simulator`, `rubiks-cube`, `rubiks-cube-demo`, `rubiks-cube-app`, `rubiks-cube-sim`, `rubiks-cube-simulator` — with 4–7 versions per slug, totalling ~36 variants of "a Rubik's cube simulator in Three.js." This is conv6's pathology at a higher level: not just adjacent code dropped within a slug, but **the coder treating the next iteration as a remodel severe enough to spawn a new slug entirely**, stranding every earlier preference.

Concretely: a design the user liked in `rubiks-cube-demo/v3/` is structurally unreachable from `rubiks-cube-sim/v5/` — the pipeline's slug resolution follows the most recent artifact, which sits in a different directory tree with no link back to the preferred design. The user can see "the one with the nice rotation handling and the clean colour picker" in their memory, but there's no system-level noun that points at it. Saying "go back to that one" fails because *that one* isn't reachable from the active slug.

This generalises two extensions to the §1 problem statement:

1. **Likes must resolve across slugs when the user refers to an older preference.** The classifier in §2.7 needs access to the full project tree across slug history, not just the currently-active slug. "The blue one from earlier" may cross a slug boundary.
2. **An active like should suppress slug-spawning.** If `rubiks-cube-demo/v3/` is pinned, the next fix turn should build `rubiks-cube-demo/v4/`, not invent `rubiks-cube-sim`. The pin becomes an anti-remodel signal to the coder *and* to the L1 slug-resolution layer. This is complementary to the slug-pinning work in #327/#330 — where #327/#330 disambiguates which slug a reference belongs to, likes answer *"is this reference strong enough that I should refuse to spawn a new slug?"*

The Rubik's tree is also the sharpest real-world case for the zero-friction principle (§2.0): six slugs × five versions averaged = thirty-odd click surfaces. If expressing a like requires finding and clicking a heart on the right `task_complete` message buried in scrollback across multiple abandoned projects, the user will never do it. Recognition from chat is the only path that scales.

## 2. Proposed approach

### 2.0 Design principle — zero friction

Likes exist to preserve user judgment. If expressing a like *costs* something — a click, a dialog, a confirmation — the user pays that cost on every turn and eventually stops paying. The principle: **recognizing a preference is the system's job, not the user's.** The user already expressed the preference the moment they said "v1 was better." Making them also click a button to confirm what they already said is redundant.

Concretely, this rules out:

- Confirm dialogs. No "Pin v1 as the base?" prompts.
- Accept/reject chips on recognized preferences. Auto-apply immediately.
- Mandatory UI interaction as the primary path. The heart is a *state indicator*, not the primary control.
- Any dialog that blocks the conversation flow.

What replaces them: **visible state + one-click undo.** The system acts, shows what it did, and makes reversing it trivial. A misfire costs the user one click to undo; success costs zero. The status quo (no likes at all) costs the user a full re-statement of the preference on every turn. Auto-apply-with-undo is the dominant strategy against both.

Corollary: if the classifier's confidence is low, the system still acts — it picks the most plausible target, surfaces it prominently, and trusts the user to undo if wrong. Prompting the user to disambiguate is itself friction. The only exception is true referential ambiguity where no plausible default exists (e.g. "go back to how it was" with five candidate versions and no recency signal); in that case the system picks the most-recently-mentioned or most-recently-succeeded version silently and shows a one-click "actually, I meant v3" affordance in the status line.

### 2.0a Likes AND dislikes — three-way reaction per version (2026-04-20 amendment)

The design originally specified a single "like" pin per project. Real use showed the missing half: users also want to say *"never go back to that version"* — not a preference, a veto. Without a dislike mechanism, a rejected design keeps resurfacing as `v_latest` walks the version tree, and the user has to keep re-stating the rejection each turn.

Dislikes are folded into the same schema as a per-version reaction: every version holds at most one reaction of kind `like` or `dislike`, or stays Neutral. The UI is a three-way toggle on each `task_complete` message — one click to like (pin as base), one click to dislike (exclude + must-avoid), one click on the active kind to clear back to Neutral. Matches the zero-friction principle: no dialogs, one click per state change, reversible.

Invariants:

- **Single like.** At most one version per project holds `kind="like"`; setting a new like clears any prior like. A like selects the fix-turn base (§2.3 item 1).
- **Multiple dislikes.** Any number of versions may be disliked concurrently. Dislikes do not select anything; they *exclude* — a disliked version will not be used as the fix-turn base, and its structural fingerprint feeds `must_avoid` into the coder prompt.
- **One reaction per version.** Setting a dislike on a currently-liked version replaces the reaction; the version is now disliked and no version holds the like.
- **Base resolution precedence.** Liked version > `v_latest` (if not disliked) > most-recent non-disliked version (stepping past consecutive dislikes) > default.

API shape (additive to §2.4):

```
POST   /api/projects/<slug>/versions/<n>/like         # set like
POST   /api/projects/<slug>/versions/<n>/dislike      # set dislike
DELETE /api/projects/<slug>/versions/<n>/reaction     # clear to Neutral (either kind)
GET    /api/projects/<slug>/reactions                 # full map {v: {kind, at, reason}}
GET    /api/projects/<slug>/likes                     # narrow view — only the pin, or 404
```

Storage: the existing `.likes.json` sidecar absorbs dislikes under a `reactions: {"v1": {kind, at, reason}, ...}` top-level field. Schema bumps to v2; v1 files (pre-amendment) are read via backcompat path (top-level `base_version` → synthetic `reactions.<v>.kind="like"`).

Why this sits at the top of §2: dislikes change the shape of the reaction data and the UI affordance that the rest of §2 is built on. Rather than interleave the edit everywhere, subsequent sub-sections use "reaction" when the distinction matters and "like"/"pin" when like-specific behaviour is the point.

### 2.1 Granularity — staged

Three grains are plausible; we ship them in order of ROI:

| Grain | Attaches to | M | Why stage it here |
|---|---|---|---|
| **Whole version** | `out/<slug>/v{N}/` | M1 | Smallest schema. Exact match to "v1 was the keeper." Solves the conv6 case on its own. |
| **Per-file** | `out/<slug>/v{N}/<file>` | M2 | Earns its keep once sub-projects land (per [per_concept_sub_projects.md](per_concept_sub_projects.md)) and multi-file builds are common. |
| **Per-element / feature** | a tagged region inside a file | M3 | Speculative. Requires a feature registry or LLM tagging. Don't build until M1+M2 evidence says it matters. |

Chosen trade-off for M1: **whole-version only.** Store one string per project (`base_version`). Two lines of server code, one heart icon in the UI, zero new schema. If M1 doesn't change outcomes, per-file won't either — so M1 is also the falsification test for the pattern.

### 2.2 Persistence — per-project sidecar

Four candidates:

- `data/memory.json` per-session — wrong: likes are about the artifact tree, not the conversation. A user who resumes a session next week should find their like still in force.
- `data/sessions.json` under `preferences` — wrong for the same reason. Session-scoped state evaporates; likes should survive session rotation.
- **`out/<slug>/.likes.json`** per-project — chosen. The like lives next to the versions it pins. It travels with the tree if the user copies it, it's inspectable, it's greppable, and a slug rename moves it automatically.
- `.git`-tracked — out of scope; `out/` is already gitignored as a build output.

Schema (M1):

```json
{
  "schema_version": 1,
  "slug": "equation-solver",
  "base_version": "v1",
  "liked_at": "2026-04-20T14:12:00Z",
  "liked_from_message_id": "msg_8c1e...",
  "note": null
}
```

**Deliberately minimal.** No list of likes; one pinned base per project. M2 extends with `file_overrides: {"style.css": "v3", "script.js": "v5"}` when per-file lands.

### 2.3 Pipeline integration — one hint, one guard

A like is consumed at exactly two places:

1. **Pipeline — base selection.** `PA_Runtime`'s iterative-refinement path today reads `v_latest` as the input to surgical edit. It should instead read `.likes.json.base_version` if present; fall back to `v_latest` otherwise. This is the primary effect of a like. One code edit, at the spot that already resolves "prior version."
2. **Tester — preservation check (best-effort).** When a like is present, the tester gets an extra assertion family: "the following features were present in the liked base and should still be present." Start cheap: a structural fingerprint of the liked HTML (tag counts, class names, presence of specific selectors) compared against the new artifact. If the fingerprint drops, the tester flags a *preservation regression* distinct from a functional failure. Preservation failures don't auto-reject (the user may have asked for the change); they surface as a warning in the chat.

The architect manifest does **not** need to learn about likes in M1. Architect runs on build turns, not fix turns, and the like only matters on the fix side. If M3's feature-level likes ever ship, the architect becomes the natural home for "the user pinned the dark theme — include it in your manifest."

No L1 conversational-layer changes. The planner already passes `iterative_refinement=True` to the pipeline; the pipeline handles base resolution. L1 stays untouched per the constraints.

### 2.4 API shape

```
POST   /api/projects/<slug>/versions/<n>/like        → pin v_n as base
DELETE /api/projects/<slug>/versions/<n>/like        → unpin (idempotent)
GET    /api/projects/<slug>/likes                    → {base_version, liked_at, ...} or 404
```

Likes are idempotent (re-POST same version = no-op, new timestamp). Liking a different version auto-supersedes the prior pin — **most-recent-liked wins**, because "I changed my mind" is the overwhelmingly common reason to like twice. No history kept in M1; if the user wants to revert, they re-like the older version, which is a one-click action.

Bonus endpoints (`/api/projects/<slug>/elements/<element-id>/like`) are explicitly deferred to M3.

### 2.5 UI — state, not control

Per §2.0, the UI surfaces *what the system has pinned*, not a control that demands the user pin something. Two elements:

**Chat-header status line.** Always visible when a project is active: `base: v1 ♥ — because you said "v1 was better"`. This is the single source of truth for "what will the next fix turn edit on top of?" When the pin moves (via explicit click or recognized utterance), the line updates and briefly highlights. A small `× undo` link sits at the end for one-click reversal to the prior pin. No confirmation, no dialog; reversal is instant.

**Per-message indicator.** On each `task_complete` message with a `v{N}/` path, a small heart renders filled when that version is the current pin, hollow otherwise. Clicking the filled heart unpins; clicking a hollow heart moves the pin to that version. This is a *fallback* path for users who prefer explicit action — it is not the primary channel. Most pins will originate from recognition (§2.7), and the user will typically only interact with this indicator when the classifier's choice needs overriding.

**Liked-but-failing surface.** If the pinned version's last-known tester verdict was `fail`, the status line annotates: `base: v1 ♥ (had a tester failure)`. No modal, no warning dialog — just a passive badge. The user can keep v1 pinned; sometimes the failure is acceptable (a MathJax timing error a subsequent fix will address). Visibility is sufficient; a warning prompt would be friction.

**No new Svelte components** beyond the heart-icon indicator and the status-line element. Both render as inline HTML in existing components. Total delta: one message-toolbar icon + one chat-header line + one undo link. No modals, no dialogs, no popovers.

### 2.6 Coder-free parameter sweeps — likes as the selection mechanism

A second, higher-leverage use of the likes system: **iterate on design parameters without invoking the coder at all.** Colour palettes, typography pairings, spacing scales, border-radius values, shadow intensities — none of these require generative code. They require substitution into known slots in the existing artifact. The coder is massively overpowered (and expensive, and regression-prone) for parameter substitution.

The mechanism:

1. **Extract parameters** from the currently-liked (or latest) version. For CSS-driven HTML: pull CSS custom properties (`--bg`, `--fg`, `--accent`, `--font-body`, `--radius`). If the artifact doesn't expose variables, run *one* coder turn whose sole job is to hoist literals into `:root { --… }` declarations — a refactor, not a feature change. After that single hoist, every subsequent design iteration is coder-free.
2. **Generate a sweep** from a curated set. Palettes come from a pre-baked library (Coolors-style Nx5 tuples, Tailwind default scales, Material Design 3 tonal palettes). Fonts come from a Google Fonts pairings list. Spacing comes from a few named scales (8pt grid, modular scale). No LLM call. The sweep is a Cartesian product, capped at N = 12 or 16 per batch so the UI stays navigable.
3. **Render each variant** by copying the liked base to `out/<slug>/sweeps/<batch>/v{M}/` and injecting the new variable values. File write only, no code generation. Latency: milliseconds per variant.
4. **User selection** in a thumbnail grid (rendered in an iframe or via Playwright screenshot for speed). Click to like. The liked sweep variant promotes to the next top-level version `out/<slug>/v{N+1}/` and becomes the new base via the existing `.likes.json` mechanism from §2.1–§2.3.

The sweep is a *first-class version in disguise*. Once promoted, subsequent coder fix turns use it as their base exactly like any other liked version. Sweeps compose with surgical edit, with sub-projects, with the preservation fingerprint — no new integration points beyond "render variant → promote → pin."

**API shape (additive to §2.4):**

```
POST /api/projects/<slug>/sweep
     { axis: "palette" | "typography" | "spacing" | …,
       base_version: "v3",                    # defaults to .likes.json base
       count: 12 }
GET  /api/projects/<slug>/sweeps/<batch>     # list variants in the batch
POST /api/projects/<slug>/sweeps/<batch>/<M>/promote
     → creates out/<slug>/v{N+1}/ from the variant, auto-likes it
```

**UI (additive to §2.5).** Per §2.0, no dialog. Sweeps trigger from chat utterances ("try warmer palettes", "show me some font options", "sweep the spacing") via the same classifier that handles recognition (§2.7) — one additional intent class `sweep_request` with an extracted `axis` field. The sweep runs immediately; a thumbnail grid renders inline as the next assistant message. Clicking a thumbnail promotes-and-pins in one action. An explicit `✨ Sweep…` affordance on `task_complete` messages is available as a fallback but is not the primary path — most sweeps should originate from conversation.

**Cost profile.** A 12-variant palette sweep is:
- 12 × file copy + variable substitution (~10ms each on local disk)
- 12 × Playwright screenshot for thumbnails (~200ms each with a warm browser)
- 0 LLM calls

Total: ~3s wall-clock, $0. Compare to one coder fix turn on the same artifact: ~10–30s, measurable tokens, risk of regression. **Sweeps are two orders of magnitude cheaper than asking the coder to "try a warmer palette."**

**When sweeps don't apply.** Anything that requires generative code (new components, new interactions, structural layout changes, logic fixes). Sweeps are for *values in known slots*, not for *new code*. The heuristic: if the change can be expressed as "swap these N values for those N values," it's a sweep. Otherwise it's a coder turn.

**Why this lives in the likes doc.** A sweep is useless without the likes system. It generates candidates; likes are how the user commits to one. Without the pin, the winner would be lost by the next coder turn. With the pin, a sweep-produced variant becomes the durable base that the coder must preserve.

Phasing: sweeps ride in as **M1.5**, after whole-version likes land but before per-file likes (§7). One axis to start (palette), others added as the pattern earns its keep.

### 2.7 Implicit preference recognition — likes from conversation

The API in §2.4 and the heart button in §2.5 are the *explicit* channel: the user commits a preference with a click. But in practice users express preferences in chat — "v1 was better," "I liked the dark theme," "keep the warmer palette," "the textarea labels were good, don't lose them again." These signals are already in the conversation; Loki should extract them into structured preference state rather than leaving them to be forgotten by the next turn.

Recognition is a **second input path to the same likes store.** No separate preference schema — implicit recognition just writes to `.likes.json` (for version/file pins) or to a new, flatter `.preferences.json` sidecar (for free-form "keep the dark theme" style preferences that don't attach to a specific version).

**Two signal classes:**

| Class | Example utterance | Target | Storage |
|---|---|---|---|
| **Version pin** | "v1 was better", "go back to v3's design" | a specific version number | `.likes.json.base_version` |
| **Feature preference** | "keep the dark theme", "I liked the warmer palette", "don't lose the labelled textarea" | a described feature, not a version | `.preferences.json.features[]` |

Feature preferences are free-form strings in M1 ("dark theme", "warmer palette", "labelled textarea"). They flow into the coder's prompt on fix turns as a `must_preserve` list, and into the tester as preservation-fingerprint anchors (once §2.3 item 2 lands). They do not try to parse themselves into structured CSS rules — that's M3 territory.

**Extraction architecture — single low-cost classifier pass per user message.** The L1 planner already inspects each user message for intent; one additional classifier call per message asks: "does this message express a preference about the artifact? If yes, return `{class: 'version_pin' | 'feature_preference' | 'negative', target: ..., confidence: 0.0–1.0}`." Cheap model (`qwen3:1.7b` or the existing utility tier), tight JSON schema, ~200 tokens in / ~50 tokens out. The planner already runs multiple classify-only calls per turn ([coder_model_selection.md](coder_model_selection.md) §3 "utility calls"); this is one more of the same shape.

**Auto-apply, then surface — never prompt.** Per §2.0, recognized preferences apply immediately. No confirm chip, no accept/reject dialog. The chat-header status line (§2.5) updates to show the new pin and *why*: `base: v1 ♥ — because you said "v1 was better"`. A passive `× undo` affordance sits at the end of the line for one-click reversal. This is strictly better than the confirm-chip design for two reasons: (a) on the common case (classifier correct), the user pays zero clicks instead of one; (b) on the rare case (classifier wrong), the user pays one click to undo — the same cost as clicking reject on a chip, but only when actually needed. The expected-click count over a session is near-zero instead of one-per-recognized-utterance.

The "why" attribution in the status line doubles as the teaching surface the confirm chip was previously providing. Seeing *"because you said 'v1 was better'"* tells the user the mechanism exists and how it was triggered — without blocking the conversation.

**Negative signals matter too.** "The Solve button is ugly, get rid of it" is a preference just as much as "keep the dark theme." Negative features go into the same `must_preserve` list as **`must_avoid`** entries. On the next coder turn they're injected: `"The user asked us not to include: the Solve button."` This is cheap regression insurance for things the user has already rejected once.

**Scope: per-project, not user-level (M1).** A feature preference on `equation-solver` doesn't automatically apply to a new `portfolio-site` project. Cross-project user preferences ("I always want dark themes") are a different schema (`data/user_preferences.json`) and a different load-bearing decision — defer until evidence shows users want it.

**Interaction with the auto-memory system.** Claude-harness auto-memory (`/Users/ian/.claude/projects/.../memory/`) already captures *feedback* memories when the user corrects Claude's approach. Loki's implicit preference recognition is the in-app analogue for artifact-level preferences. The two should stay separate: auto-memory is about how the user wants to collaborate with the assistant across sessions; preferences are about what the current artifact should look like. Same pattern (extract, confirm, persist), different scope.

**Edge cases specific to recognition:**

- **Ambiguous referent.** "v1 was better" is unambiguous when there's an active project. "Go back to how it was" with no version number: the system picks the most-recently-succeeded version (tester-passed + most-recent) and surfaces it in the status line with the "why" attribution. If wrong, the user undoes in one click. No disambiguation prompt — that would be friction.
- **Stale implicit preferences.** The user said "keep the dark theme" on v3, but on v7 they asked for a light theme. The later explicit change supersedes. Preferences in `.preferences.json` are updated (not accumulated forever) — each new explicit change removes contradicting prior entries. The classifier gets the current preference list in its prompt so it can detect and flag contradictions.
- **Classifier false positives.** "v1 was better for testing" misread as "pin v1." The confirm chip catches this: the user clicks reject, and the classifier's per-session false-positive rate is observable in the log (feed into the self-improvement loop).
- **Token cost.** One extra classifier call per user message. ~250 tokens round-trip on a cheap tier. Acceptable in Gold mode; possibly skipped in Level-2 auto-coding where there's no user chat to parse.

Recognition is **additive** to the explicit likes API, not a replacement. The heart button remains the canonical "I am certain" channel. Recognition handles the long tail of casual utterances that today just evaporate.

Phasing: ships as **M1.7**, after explicit likes (M1) and sweeps (M1.5). It depends on the likes store already existing — you can't recognize preferences into a schema that isn't there.

### 2.8 Edge cases — stated answers

- **Like v3, next fix turn produces v7 from v6.** The pipeline reads the like and starts the fix turn from v3, producing v7 as a child-of-v3. Versions are monotonic; the tree `v1, v2, v3, v4, v5, v6, v7` remains, but v7's parent (stored as a new field in `meta.json` if we care to) is v3. In M1 we skip the parent-link bookkeeping and just note `parent_version: "v3"` in the v7 directory's `meta.json`.
- **Multiple likes.** M1 only stores one. Re-liking a different version moves the pin. If M2 introduces per-file overrides, they stack: one whole-version pin + zero-or-more per-file pins.
- **Buggy liked version.** Surfaced in the UI per §2.5. Not auto-unpinned. The user is the authority.
- **Cross-slug likes (Rubik's case, §1.1).** When the coder spawns a new slug for conceptually the same project, prior likes are stranded in the old slug's `.likes.json`. Two complementary mitigations: (a) a project-level `likes_index.json` at `out/` root that records `{liked_slug, liked_version, liked_at, keywords}` so a chat utterance like "the blue one from earlier" can resolve across slug history via the index; (b) an active like acts as an **anti-slug-spawn signal** — if any slug in the current project cluster has a fresh like (< 1hr old, or session-scoped), the L1 slug resolver refuses to invent a new slug and the coder is told to produce `v{N+1}` in the liked slug instead. (b) is the more impactful of the two and should ship in M1.7 alongside recognition. (a) is M2 territory.
- **Slug rename.** `.likes.json` lives inside the slug directory, so a rename moves it along. If the slug is re-pointed by the L1 planner (not a file rename), the existing slug-pinning work in #327/#330 already handles this — and since the file lives in `out/<slug>/`, the planner re-routing doesn't relocate the sidecar. We should add a watcher (or a one-time scan) that invalidates likes whose versions no longer exist on disk, to handle the rare "user deleted v3 manually" case. Invalidate = delete the `.likes.json`; the user will re-like.
- **Version deleted from disk.** Same as above. Invalidate on read if `out/<slug>/<base_version>/` is missing.

## 3. Pros

- **Persists user judgment across turns.** The coder stops re-deriving what was already validated. Directly addresses conv6 behaviour where v1's design had to be mentally re-communicated by the user on every turn.
- **Real agency beyond "fix this."** "Preserve this" becomes a first-class verb in the conversation.
- **Composes with surgical mode.** Surgical edit (#304/#335) already uses a prior version as its base; the like just tells it *which* prior version. Zero conflict with that system; it's additive.
- **Long conversations stay cheap.** The user accumulates trust in earlier-validated decisions rather than re-validating every turn.
- **Future-proofs sub-projects.** Per-sub-project likes fall out naturally once `out/<slug>/<sub>/v{N}/` trees exist — each sub-project gets its own `.likes.json`, and the composition layer reads them.
- **Tester gains a fingerprint signal.** Preservation checks, even crude ones, give us a structured way to surface regressions that today only appear in the user's eye.
- **Git-like mental model.** Users who cherry-pick or tag will immediately recognise the metaphor and expect "move the pin, re-run." That matches the UX on offer.
- **Decouples visual iteration from coder cost and regression risk.** Parameter sweeps (§2.6) let the user cycle through palettes, fonts, and spacing scales at ~3s/$0 per batch with zero coder involvement — and the likes system is what makes the winning variant stick. This turns "make it warmer" from a 30s coder turn with regression risk into a 3s thumbnail grid the user clicks.
- **Zero-friction by design (§2.0).** Expected user click count per recognized preference is zero — the system acts, surfaces what it did, and offers one-click undo only if wrong. The status quo (no likes) costs the user a full re-statement on every turn; the proposed design costs nothing on the common case.

## 4. Cons / risks — honest

- **UI clutter.** Every `task_complete` message grows a hollow heart indicator. Most users won't interact with it directly (recognition handles the common case per §2.7), so it renders at low contrast until the project has at least one active pin, then the pinned version's heart fills. Non-pinned hearts stay visually quiet.
- **Auto-apply increases blast radius of classifier misfires.** With no confirm chip, a false positive pins the wrong version and the next coder turn edits from it. Mitigation: (a) the status line's "why" attribution makes the misfire immediately visible; (b) one-click undo costs no more than rejecting a chip would have; (c) fix turns are versioned, so an undo + re-run rewinds the artifact cleanly. Net effect: one click of regret in the rare-misfire case, zero clicks in the common-correct case. This is strictly better than the confirm-chip alternative, which charged one click per recognition regardless.
- **Stale likes in fast-iterating sessions.** A v3 liked early may not be reachable from v7 without re-applying all the intervening fixes. The current design just pins v3 and lets the coder re-diff forward — which is exactly what we want — but the user may not understand that the pin "rewinds" them. Needs one line of UX copy in the confirm-toast.
- **Token cost per turn.** When a like is active, the pipeline reads the liked version's contents (not just the path) and the tester reads the fingerprint. That's extra context per turn. M1 numbers: liked version bytes ~= current `v_latest` bytes, so cost is neutral. Fingerprint is ~200 tokens. Acceptable.
- **Footgun: pinning a buggy version.** Mitigated by the header annotation in §2.5. Not eliminated — a determined user can keep a failing version pinned. That's fine; the user is the authority.
- **Disambiguation from existing concepts.** Loki already has `notes`, `defer`, `slug_hint`, and per-session `preferences`. A new "likes" concept has to earn its distinct place. Articulated: likes pin a *version*, notes annotate *content*, defer postpones a *turn*, slug_hint resolves *which project*. Orthogonal axes. No collisions at the schema level, but the user-facing vocabulary needs one line of onboarding copy.
- **Most-recent-liked wins is a policy choice, not a universal truth.** If two users co-edit the same project (unlikely in M1 but a real scenario long-term), their likes overwrite each other. Not addressed in M1; flagged for M2.
- **Preservation check is heuristic.** A fingerprint of tag counts and class names will miss subtle visual regressions (spacing, colour, animation). We're making a trade: cheap + imperfect beats expensive + perfect at this stage. If the user's key regression class turns out to be purely visual, M2+ may need a snapshot-diff (Playwright `toHaveScreenshot`) approach.

## 5. Open design questions

- **Meta.json parent link — worth it in M1?** Storing `parent_version` in `out/<slug>/v{N}/meta.json` costs nothing and may help the UI render the version graph ("v7 descends from v3, not v6"). Probably yes, tiny scope creep.
- **Is the like per-slug or per-`out/<slug>/`?** Same thing today. But if sub-projects land, do we want one like at `out/<slug>/.likes.json` for the composed app and one per sub-project? Probably per-sub-project, with the composed app's like being a *set* of per-sub-project bases. M2 territory.
- **Should the tester's preservation check auto-reject or only warn?** M1 proposal: warn only. If the user wants hard enforcement, a follow-on `preserve_strict: true` flag on the like. Avoid the flag until evidence asks for it.
- **How do likes interact with `!self_modify` and L2 auto-coding?** A nightly L2 pipeline run won't know the user's likes unless they're reloaded. `.likes.json` in the out tree is already persistent, so L2 reads it naturally. No bespoke plumbing needed — but worth confirming once L2 lands.
- **Shared assets across likes?** If v1 is liked for `out/<slug>/` but the user also maintains shared assets at `out/_shared/`, a like on a shared file crosses project boundaries. Defer until shared assets exist as a concept (cross-ref §5 of [per_concept_sub_projects.md](per_concept_sub_projects.md)).
- **Project-cluster identity (Rubik's §1.1).** What constitutes "the same project" across slug spawns? Options: (a) a prefix heuristic (`rubiks-*` is one cluster), (b) an LLM-classifier over slug pairs on demand, (c) an explicit user-declared cluster. (a) covers the common case cheaply and false-positives only when two genuinely different projects share a prefix (rare in practice); start there. Record the clustering decision as a `project_cluster_id` in `.likes.json` so the anti-slug-spawn logic has a stable key.
- **Does "like a version" mean "like every file in it"?** In M1 yes — whole-version semantics. In M2 the answer becomes "like v_n as the *default* source for every file, with per-file overrides taking precedence."
- **UI: dot vs heart vs pin?** Pin matches Git tag semantics better; heart matches social-app "I endorse this" semantics. We want both connotations. Start with heart (friendlier), revisit if users report confusion.

## 6. Comparison to prior art

- **Git tags / branches / cherry-pick.** Closest analogue. A like is a *floating tag* — one per project, movable, not historical. The pipeline's fix-turn-from-liked-base is exactly a cherry-pick ("bring the user-requested change onto `v3`, not `v6`"). Mental model transfers cleanly for technical users.
- **Figma component variants / Photoshop layers.** Variants express "this is the canonical state, other states are experiments." That matches "v1 was the design I want." Where the analogy breaks: Figma variants have named identities beyond a version number, and we haven't introduced naming in M1. Could in M3 (per-feature likes get names).
- **React Storybook "interactions."** Storybook pins a known-good state for test replay. Same intent as our preservation-check fingerprint, same mechanism (snapshot). Storybook's state is finer-grained (per-component) than ours — foreshadowing M2/M3.
- **Cursor / Copilot accept-vs-reject.** Per-suggestion not per-version, so a worse fit. But their "accept silently overrides the previous suggestion" semantics matches our "most-recent-like wins."

The cleanest single analogy is **Git tag + cherry-pick**: the like is the tag, the fix turn is the cherry-pick, the tree is the branch. Use that in UI copy.

## 7. Phased implementation plan

**M1 — whole-version like via REST + state-only UI + base-version hint (0.5–1 day).**
- Add `.likes.json` sidecar schema (§2.2) with single `base_version` string.
- Add REST endpoints (§2.4) in `src/api/server.py`.
- Add `base_version_hint` lookup in `PA_Runtime`'s iterative-refinement path at the spot that already resolves "prior version" (`src/runtime/pa_runtime.py`, near the existing `iterative_refinement` branch).
- Add heart-state indicator on `task_complete` chat messages — filled when pinned, hollow otherwise, one click to move or unpin (no dialog).
- Add chat-header status line: `base: v1 ♥` with inline `× undo` link for one-click reversal.
- Skip tester preservation checks; just observe outcomes for a week.
- Zero dialogs, zero confirmation prompts — per §2.0.

**M1.5 — coder-free parameter sweeps for design axes (1–2 days, parallel to M2).**
- One-shot coder hoist: pull CSS literals into `:root { --… }` variables when they aren't already.
- Palette library (~20 curated palettes) + variable-substitution renderer. No LLM.
- `POST /api/projects/<slug>/sweep` + `promote` endpoints (§2.6).
- Thumbnail grid inline in the chat: Playwright screenshots, click to promote-and-pin.
- Start with one axis (palette). Add typography/spacing/radius once the pattern lands.
- Acceptance test: pick a liked equation-solver v1, request a palette sweep, user promotes a warmer variant, next MathJax-fix turn preserves the new palette.

**M1.7 — implicit preference recognition from chat + anti-slug-spawn (1–2 days, after M1).**
- One classifier pass per user message in the L1 planner: `{class, target, confidence}` JSON.
- Auto-apply recognized preferences immediately (no confirm chip — per §2.0).
- Chat-header status line updates with the new pin + "why" attribution: `base: v1 ♥ — because you said "v1 was better"`. One-click undo inline.
- Write-path into existing `.likes.json` for version pins; new `.preferences.json` sidecar for free-form feature preferences and `must_avoid` entries.
- Inject `must_preserve` and `must_avoid` lists into the coder's fix-turn prompt.
- **Anti-slug-spawn (Rubik's mitigation, §1.1 + §2.8):** the L1 slug resolver consults `.likes.json` for the active project cluster before spawning a new slug. If a fresh like exists, fix turns stay in the liked slug as `v{N+1}` rather than inventing `rubiks-cube-sim` when `rubiks-cube-demo` has a pinned v3.
- Undo events logged for the self-improvement loop — undo rate is the classifier's measured false-positive rate.

**M2 — per-file overrides + tester fingerprint (2–3 days).**
- Extend `.likes.json` schema with `file_overrides: {filename: version}`.
- Teach the pipeline base-resolution to merge: whole-version base + per-file overrides.
- Add fingerprint preservation check in the tester (tag counts, class names, selector presence). Warn, don't reject.
- Add a "lock this file" affordance in the file-viewer UI.

**M3 — per-element likes (deferred; open-ended).**
- Requires feature registry or LLM tagging over the liked artifact.
- Architect manifest learns about liked features at build time.
- Only attempt if M1+M2 evidence shows per-version/per-file granularity is insufficient.

Stop at any milestone if evidence says it's not earning its keep. The M1 experiment is itself a falsification test for the whole pattern: if whole-version likes don't measurably change fix-turn outcomes, per-file and per-element likes won't either.

## 8. Smallest viable experiment (M1 scope — recommended green-light)

1. `.likes.json` sidecar with `{schema_version, slug, base_version, liked_at}`.
2. Three REST endpoints (`POST/DELETE/GET /api/projects/<slug>/versions/<n>/like`, `GET /api/projects/<slug>/likes`).
3. One `PA_Runtime` change: read `.likes.json` in the iterative-refinement base-resolution step, fall back to `v_latest` when absent.
4. One UI change: heart icon on `task_complete` messages + base indicator in the chat header.
5. No tester changes. No architect changes. No L1 changes.

**Re-run conv6 as the acceptance test.** Build equation-solver, pin v1 as base, ask for the MathJax fix. Expected outcome: v2 comes out with the async guard but the design (dark theme, labelled textarea, Live Preview section) is intact because the fix starts from v1, not v5. If that holds, M1 is a win and we proceed to M2.

## 9. Next step — Ian's decision

Green-light M1 (§8) as scoped. Half a day of work, no new components, no L1 touch, additive to surgical mode and sub-projects. If M1 lands and the conv6 re-run preserves v1's design, we learn that user-pinned bases are load-bearing and we fund M2. If M1 lands and the coder still drops v1's design even with the right base, the pathology is internal to the coder (see [coder_model_selection.md](coder_model_selection.md) and the rewrite-from-scratch observation in §6.4 of [per_concept_sub_projects.md](per_concept_sub_projects.md)) — and a tool-layer contract, not workspace metadata, is the actual fix. Either outcome is worth the half day.

**Specific ask:** approve M1, or propose a sharper acceptance test for the conv6 re-run.
