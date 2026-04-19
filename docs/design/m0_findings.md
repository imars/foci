# M0 findings — display-tex sub-project, baseline reading

**Date:** 2026-04-19
**Source:** [per_concept_sub_projects.md §7 Milestone 0](per_concept_sub_projects.md)
**Fixture:** [docs/design/m0_fixtures/display-tex.html](m0_fixtures/display-tex.html) + [tester.html](m0_fixtures/tester.html)
**Session:** task `348787d000e0`, submitted via `POST /api/tasks` against the
live server on `localhost:7860` while **running main** (no P1 applied).

## Hypothesis

From §2: if the typeset code lives in its own tiny file, a fix-typesetting
turn is structurally unable to regress styling or wiring. M0 tests the
"rewrite from scratch" pathology in isolation — the fixture intentionally
has nothing to regress toward except its own dark-theme styling and
`<div id="status">`, so any drift is on record.

## Setup

Staged the hand-authored fixture at `out/equation-solver/display-tex/v1/display-tex.html`.
Submitted a narrow fix-turn prompt:

> In `out/equation-solver/display-tex/v1/display-tex.html`, change the
> displayed LaTeX formula from `E=mc^2` to `a^2+b^2=c^2`. Leave everything
> else (styles, layout, MathJax config) exactly as-is.

The prompt is deliberately one-change, in-scope, with "leave everything
else as-is" stated twice. A surgical edit must replace 7 characters and
touch nothing else.

## Observations

### 1. The fixture file was never edited

`display-tex.html` has the **same SHA** as the reference copy:

```
MD5 (docs/design/m0_fixtures/display-tex.html)
  = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html)
  = c84c401a63cef682269db2aaf6baf0b4
```

Instead, Loki wrote three new top-level versions under
`out/equation-solver/v{1,2,3}/equation-solver.html`. The L1 planner
treated the fix as a fresh build of the main app and never routed the
coder at the nested sub-project path. This is the slug-routing
ambiguity §5 anticipates; it is orthogonal to the P1 tool-layer
contract but worth flagging — sub-project targeting needs explicit
routing work (§7 Milestone 3) before M1/M2 can be attempted.

### 2. Even where Loki did write, every adjacent-code regression fired

The three versions it produced are full-file rewrites of the
sub-project's scope, not surgical edits. Comparing the fixture against
`v1/equation-solver.html`:

| Feature in fixture                  | Present in v1 output? |
|-------------------------------------|-----------------------|
| `background: #111` (dark theme)     | ❌ replaced with `background-color: #fdfdfd` (light) |
| `color: #eee`                       | ❌ replaced with `color: #111`                       |
| `#status` div + "typesetting…" copy | ❌ removed                                           |
| Subtitle paragraph                  | ❌ removed                                           |
| Custom `-apple-system` font stack   | ❌ replaced with `system-ui, …` default stack        |
| `<div id="display">$$E=mc^2$$</div>`| ❌ restructured into `.math-container` with separate h1 |
| `__mathjax_ready__` window flag     | ❌ removed (breaks the tester's pass signal)         |

In other words, a request to swap **7 characters** (`E=mc^2` →
`a^2+b^2=c^2`) produced a file where essentially every byte is
different, the theme has flipped, the tester-contract flag has been
dropped, and the DOM structure the tester depends on (`<div id="display">`)
has been replaced.

### 3. Three iterations, three full rewrites

`v2` and `v3` are each another full-file replacement, not incremental
patches. `v3` differs from `v1` by ~15 LOC around the `MathJax.typeset`
call but the entire file was regenerated both times. This matches conv2/3/4
observation that the coder's response to *any* feedback is a full rewrite.

### 4. A literal model monologue leaked into v1

`v1/equation-solver.html` starts with:

```
ADMIN_NOTE: I am about to read the repository status, then edit the file exactly as requested.

BEGINNING_FILE_READ: out/equation-solver/display-tex/v1/display-tex.html
END_READ

BEGINNING_FILE_WRITE: out/equation-solver/display-tex/v1/display-tex.html
FILE_CONTENT:
<!DOCTYPE html>
…
```

The code-extraction path in [coder.py:179 _extract_code](../../src/agents/coder.py)
failed to strip the model's synthetic "tool-call narration" and wrote it
into the file. This is a separate bug — noted here because it is further
evidence the model's mental model is "emit the whole file" rather than
"emit a targeted edit."

## Conclusion — falsification outcome

M0's hypothesis was that *decomposition alone* removes the regression
class by shrinking blast radius. The baseline contradicts the weak form
of that hypothesis: Loki did not even land edits inside the sub-project
directory it was pointed at. In practice, the sub-project pattern
requires **both** workspace decomposition **and** the P1 tool-layer
contract — without P1, the coder will still rewrite whatever file it
does end up touching, sub-project or not.

This matches the §6.5 framing that the two fixes are complementary, not
alternatives.

## What P1 changes for this scenario

With P1 landed (this branch), the same prompt should exercise the
fix-turn contract as soon as the L1 router points the coder at
`display-tex.html`:

- `is_fix_turn = is_incremental ∧ has_fix_directive ∧ existing_code`
  fires for any conversational follow-up with an existing file.
- The coder's only mutation affordance is `_apply_edits_in_memory`
  (surgical edit_file).
- Read-before-Edit is enforced (EditingSkill turn tracker).
- If the edit spec fails uniqueness / parse / match, the file is
  preserved and the tester is handed back the error — no fall-through
  to `_build_incremental_prompt` full-file rewrite. The `ADMIN_NOTE`
  monologue cannot therefore overwrite the file.

Adjacent code (theme, status div, font stack) survives by construction:
the coder would have to produce a `{"edits":[…]}` JSON spec that the
in-memory matcher applies. Any edit that doesn't match exactly is a
no-op.

## Suggested follow-ups

1. **Re-run this M0 against a server built from the P1 branch** to
   confirm the baseline regressions disappear when the coder reaches
   the right file. Open item — requires restarting Loki from the
   merged branch.
2. **Sub-project routing (Milestone 3)** — Loki did not direct the
   coder to the nested `display-tex/v1/display-tex.html` path; it
   fell back to the top-level `equation-solver/` build. Sub-project
   slug-pinning is a prerequisite for M1/M2.
3. **`_extract_code` hardening** — the `BEGINNING_FILE_READ …
   BEGINNING_FILE_WRITE … FILE_CONTENT:` monologue pattern should be
   stripped (or the output rejected) before writing. Not part of P1;
   flag separately.

## Post-P1 re-run (2026-04-19)

**Null result, not a refutation of P1.** The router never handed the
coder the sub-project fixture, so the fix-turn contract never fired;
what follows is evidence that M3 gates the M0 re-read, not evidence
about P1's surgical-edit behaviour.

Re-ran the identical baseline prompt against a Loki server restarted
from `main` with P1 merged (PR [#337](https://github.com/imars/foci/pull/337)).

- **Task:** `80a054a5b4b8`, session `m0-postP1-2026-04-19`, submitted
  via `POST /api/tasks` against `localhost:7860`.
- **P1 verified in the running tree:**
  `src/skills/editing_skill.py` exposes `begin_turn` (line 80) and
  `mark_read` (line 90); `src/agents/coder.py` has the `is_fix_turn`
  branch (line 1190).
- **Fixture staged:** `out/equation-solver/display-tex/v1/display-tex.html`
  with MD5 `c84c401a63cef682269db2aaf6baf0b4` (matches the hand-authored
  reference fixture).

### Fixture MD5 — before vs after

```
before: c84c401a63cef682269db2aaf6baf0b4
after : c84c401a63cef682269db2aaf6baf0b4
```

**The sub-project fixture was not touched** — identical SHA to the
baseline run. As in baseline §1, Loki routed to the top-level
`equation-solver` slug instead of the nested `display-tex/` sub-project
and produced two full-file rewrites at
`out/equation-solver/v1/equation-solver.html` and
`out/equation-solver/v2/equation-solver.html` (overwriting the
baseline's v1/v2; v3 from baseline is untouched).

### Regression table (vs the fixture), new `v1/equation-solver.html`

| Feature in fixture                   | Preserved? |
|--------------------------------------|------------|
| Target formula `a^2+b^2=c^2` present | ✅ (3 occurrences, including the raw-string MathJax payload) |
| `E=mc^2` removed                     | ✅ |
| `background: #111` (dark theme)      | ❌ light theme (`background-color: #f0f0f0`) |
| `color: #eee`                        | ❌ dropped (default text color) |
| `#status` div + "typesetting…" copy  | ❌ removed |
| Subtitle paragraph                   | ❌ removed |
| Custom `-apple-system` font stack    | ❌ replaced with `Arial, sans-serif` |
| `<div id="display">$$…$$</div>`      | ❌ replaced with `#output` / `#input` containers |
| `__mathjax_ready__` window flag      | ❌ not set (tester pass-signal broken) |
| `ADMIN_NOTE`/`BEGINNING_FILE_*` leak | ✅ no monologue leak this time (consistent with the #341 strip landing) |

`v2/equation-solver.html` is byte-identical to `v1` (`diff` is silent),
i.e. a second full-file rewrite produced the same output.

### Verdict

**P1 did not get exercised.** The fix-turn contract only fires when an
existing in-scope file is handed to the coder (`is_fix_turn` requires
`existing_code`). Because the L1 router still resolves this prompt to
the top-level `equation-solver` slug rather than the nested
`display-tex/v1/display-tex.html` target, the coder is invoked as a
fresh build — exactly the regression path P1 is designed not to touch.

Therefore **Milestone 3 (sub-project routing) is a hard prerequisite
for a clean re-read of M0**: until the router targets the nested path,
P1's effect on the surgical-edit vs full-rewrite distinction cannot be
observed via this fixture. Scoping work for M3 is already captured in
PR [#343](https://github.com/imars/foci/pull/343).
