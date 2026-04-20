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

---

## Post-M3 re-read (2026-04-20)

**Loki:** main @ `30e6201` (PR #346 — M3 sub-project routing — merged
2026-04-20). Server restarted via `./scripts/start.sh 7860`.
**Task:** `2888b3c223b7` via `POST /api/tasks`, same prompt as §Setup
above, proactivity = 2 (active).
**Run wallclock:** ~41s (single CODER → TESTER → CODER cycle, then end).

This is the third reading of the M0 fixture (baseline §1–§4 → Post-P1 →
Post-M3). The PR #346 description claims its internal E2E
(`task e57429804f4f`, session `m0-m3-v3-2026-04-19`) produced a 1-line
diff between v1 and v4. This re-read is the independent reproduction
on a freshly restarted main.

### MD5 — fixture preserved

```
MD5 (docs/design/m0_fixtures/display-tex.html)
  = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html)  before
  = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html)  after
  = c84c401a63cef682269db2aaf6baf0b4
```

P1's surgical-edit guard held: the v1 fixture was not overwritten.
Compare with §1 (baseline), where v1 also survived only because
top-level routing missed the sub-project entirely — different reason,
same observable.

### M3 routing fired — but with wrong basename

The router log line introduced by #346 fires correctly on this prompt:

```
📁 [PA] Task slug (path-pinned): equation-solver
[PA] sub-project routing: task_slug=equation-solver
     sub_project=display-tex target_filename=display-tex.html version=1
```

So `extract_pinned_file` and the M3 path-pinner do see the nested
`out/<app>/<sub>/v<N>/` segment in the prompt and pin all four fields.
Versioned writes then land under `out/equation-solver/display-tex/`
(the correct sub-project directory) — the §1 regression of writing to
top-level `out/equation-solver/v{1,2,3}/` is gone.

But the coder did not honour the pinned `target_filename`. It read
`equation-solver.html` (the slug-default basename) at the sub-project
path, missed the fixture, and produced `v2`, `v3`, `v4` all named
`equation-solver.html`:

```
⚠️ FileSkill: out/equation-solver/display-tex/v1/equation-solver.html not found
🔧 [CoderAgent] INITIAL BUILD for: In `out/equation-solver/display-tex/v1/display-tex.html`, ch...
✅ FileSkill wrote out/equation-solver/display-tex/v2/equation-solver.html (3202 chars)
…
✅ File ready at: out/equation-solver/display-tex/v4/equation-solver.html
```

Because the coder couldn't find an existing file at that
(mis-named) path, `is_fix_turn` stayed False and CoderAgent fell into
**INITIAL BUILD** mode for v2. Tester-driven turns (cycles 5–7) did
flip into TOOL MODE / fix-turn contract — but only against the
already-regressed v2 (3202 B), so all the tool-mode edits were no-ops
(`old_string and new_string are identical`, `'edits' must be a non-empty
list`) and v3/v4 are bit-identical to v2. This is the same failure
mode the M3 commit message warned about ("the coder fell through to
INITIAL BUILD, wiped the fixture, and only later tester-driven
iterations fired the fix-turn contract against the already-regressed
v2") — the second commit on the M3 branch tried to plug it via
`AgentState.iterative_refinement` + `sub_project` in the executor's
coder-state key list. Either the basename leg of that fix didn't
land, or `target_filename` is being clobbered downstream of `add_task`
on a different code path. Worth a focused trace.

### Feature table — fixture vs final v4

`v4/equation-solver.html` is a full rewrite, not a 1-line edit. Comparing
the fixture against the final output:

| Feature in fixture                    | Present in v4 output? |
|---------------------------------------|-----------------------|
| `background: #111` (dark theme)       | ❌ replaced with `background-color: #f0f0f0` (light) |
| `color: #eee`                         | ❌ removed |
| `#status` div + "typesetting…" copy   | ❌ removed |
| `__mathjax_ready__` window flag       | ❌ removed (breaks the tester's pass signal) |
| `<div id="display">$$E = mc^2$$</div>`| ❌ restructured into JS-driven `displayEquation()` writing into a `<pre>` |
| Custom `-apple-system` font stack     | ❌ replaced with `Arial, sans-serif` |
| Subtitle paragraph                    | ❌ removed |
| Formula swap (`E=mc^2` → `a^2+b^2=c^2`) | ✅ present (`var equation = "a^2+b^2=c^2"`) |
| `ADMIN_NOTE` / monologue leak          | ✅ no leak (PR #341 fix held) |

`diff v1/display-tex.html v4/equation-solver.html` is **not** the
"exactly 1 line (formula swap)" predicted; the hunk header is
`2c2` + `4,40c4,95` — essentially every byte differs because the
basename mismatch caused INITIAL BUILD, not a fix-turn surgical edit.

> Note — fixture quoting drift. §2 above quotes the fixture line as
> `$$E=mc^2$$` (no spaces). The on-disk fixture is `$$E = mc^2$$`
> (with spaces, MD5 `c84c401a…` unchanged across all three readings).
> The §2 quote is a transcription error in the original baseline doc,
> not a fixture mutation; flagged here so future readers don't read it
> as evidence of a stealth edit.

### Verdict

**M0 not yet closed.** M3's path-pinning landed the `sub_project`
dimension correctly (the coder writes under `display-tex/`, no longer
top-level), and P1 preserved the v1 fixture exactly. But the coder
read the wrong basename inside the sub-project, so the fix-turn
contract never fired on the right file, and the same regression class
recurred at the new path: all 7 of the §2 baseline regressions
reappear in v4 (the new formula-swap and monologue-leak rows are the
only ✅). The decomposition + P1 framing remains correct, but a third bug
sits between routing and reading — `target_filename` is pinned to
`display-tex.html` by `add_task` and then overridden (or simply not
forwarded) before CoderAgent's `_resolve_existing_path` runs.

The PR #346 internal E2E (session `m0-m3-v3-2026-04-19`) reportedly
produced a 1-line diff. This independent re-read against the merged
main does not reproduce that result, which suggests either (a) a
session-state component the E2E carried that a fresh-server run does
not, or (b) the second commit on the M3 branch only fixed the
`iterative_refinement` leg and not the `target_filename` leg.

### Follow-ups (M3.1)

1. **Trace `target_filename` from `add_task` → executor → CoderAgent.**
   `[PA] sub-project routing: … target_filename=display-tex.html` fires,
   but `_resolve_existing_path` looks for `equation-solver.html`. Find
   the override site and forward the pinned basename through, then
   re-run M0 — expected outcome is the predicted 1-line diff.
2. **Re-read M0 a fourth time** once (1) lands, to close the
   falsification loop independently of any single E2E session.
3. **Reconcile with PR #346's internal E2E.** Capture session/state
   delta between `m0-m3-v3-2026-04-19` and the fresh-restart path so
   future "internal E2E ✅ but reproduction ❌" gaps are caught at
   review time, not on the next baseline reading.

---

## Post-M3.1 re-read (2026-04-20)

**Loki:** worktree `claude/nervous-gagarin-289319` — adds the basename
forwarding fix (this PR). Server started via `./scripts/start.sh 7861`.
**Task:** `9026fdda4a8d` via `POST /api/tasks`, same prompt as §Setup,
proactivity = 2.
**Run wallclock:** ~90s (CODER → TESTER → CODER → end).

### Root cause

`CoderAgent.code` derived `target_filename` from `_parse_task_context`,
which regex-matches `"Target filename: …"` in the executor's task_msg.
The executor writes that line from `state.get("target_filename")` —
**but only in in_place mode did the coder fall back to state as the
authoritative source**. In sandbox mode (the M0 scenario), message
parsing won, and any upstream drift — stale task_msg from a prior
tester cycle, session-carried prior_filename, iterative-mode slug
reuse — silently overrode the pinned basename from `add_task`.

The fix (`src/agents/coder.py` ≈L988) inverts the precedence for all
modes: prefer `state["target_filename"]` when set, use ctx only as a
legacy fallback. Belt-and-suspenders: `_run_pipeline_background`'s
iterative-mode branch no longer clobbers the pinned slug/basename when
`add_task` set `sub_project` from the prompt.

### MD5 — fixture preserved

```
MD5 (docs/design/m0_fixtures/display-tex.html)          = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html) before = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html) after  = c84c401a63cef682269db2aaf6baf0b4
```

### Coder landed at the right file

Versioned writes go to the nested sub-project dir **with the pinned
basename**:

```
out/equation-solver/display-tex/v1/display-tex.html  (fixture, untouched)
out/equation-solver/display-tex/v2/display-tex.html  (coder, fix-turn)
out/equation-solver/display-tex/v3/display-tex.html  (coder, identical to v2)
```

No top-level `out/equation-solver/v*/` directories are produced, and
no `equation-solver.html` basename appears anywhere under
`out/equation-solver/display-tex/`.

### Diff vs fixture — exactly 1 line

```
$ diff out/equation-solver/display-tex/v1/display-tex.html \
       out/equation-solver/display-tex/v3/display-tex.html
47c47
<   <div id="display">$$E = mc^2$$</div>
---
>   <div id="display">$$a^2+b^2=c^2$$</div>
```

7 characters replaced. 1553 B → 1556 B (only the 3-byte formula
expansion).

### Feature table — fixture vs final v3

| Feature in fixture                    | Present in v3 output? |
|---------------------------------------|-----------------------|
| `background: #111` (dark theme)       | ✅ preserved |
| `color: #eee`                         | ✅ preserved |
| `#status` div + "typesetting…" copy   | ✅ preserved |
| `__mathjax_ready__` window flag       | ✅ preserved |
| `<div id="display">…</div>`           | ✅ structure preserved, formula swapped |
| Custom `-apple-system` font stack     | ✅ preserved |
| Subtitle paragraph                    | ✅ preserved |
| Formula swap (`E=mc^2` → `a^2+b^2=c^2`) | ✅ present |
| `ADMIN_NOTE` / monologue leak          | ✅ no leak |

**0 ❌ / 8 ✅** — the flip the Post-M3 verdict called out.

### Verdict

**M0 closed.** P1 (surgical edit contract) + M3 (sub-project routing,
all four fields) + M3.1 (basename forwarding through the state
boundary) together produce the predicted outcome: the user names a
nested path, the fixture is preserved byte-for-byte, the coder touches
only the 7 characters the prompt requested, and every adjacent-feature
regression from the baseline §1–§2 is gone.

---

## Post-audit re-read (2026-04-20)

**Loki:** main @ `cf9e426` (PR [#350](https://github.com/imars/foci/pull/350)
— routing audit + fix, merged 2026-04-20). Server started via
`./scripts/start.sh 7861`.
**Task:** `e237ded4dc66` via `POST /api/tasks`, session
`m0-reread-postaudit-2026-04-20`, same prompt as §Setup.
**Run wallclock:** ~30s (single CODER → TESTER → end, no feedback loop).

Fourth reading (baseline → Post-P1 → Post-M3 → Post-M3.1 →
**Post-audit**). The audit fix extended the M3.1 "state is
authoritative" principle to (a) the tester's path construction, (b)
the session-memory carry for `sub_project`, and (c) the
`pinned_target` guard in iterative-mode restore. This re-read
confirms the primary M0 scenario still reaches the predicted
1-line-diff outcome on `main` after those changes, and — new this
time — the tester first-pass is load-bearing evidence that its path
construction honours `sub_project`.

### MD5 — fixture preserved

```
MD5 (docs/design/m0_fixtures/display-tex.html)            = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html) before = c84c401a63cef682269db2aaf6baf0b4
MD5 (out/equation-solver/display-tex/v1/display-tex.html) after  = c84c401a63cef682269db2aaf6baf0b4
```

### Tester now lands at the nested fixture on first attempt

Pre-audit (§Post-M3.1 re-read), the tester's path construction
omitted the `sub_project` segment — even when the coder's surgical
edit landed on the right file, the tester's "PASSED" verdict came
from an incidental path. The audit fix routes the tester through
`versioned_dir` / `project_dir` so it validates the same path the
coder wrote to.

```
🛠️ [CoderAgent] TOOL MODE: surgical edits for display-tex.html
  (model=deepseek-v3.1:671b-cloud, file=1543B,
   trigger=user_directive, fix-turn contract)
✅ [CoderAgent] Tool mode succeeded: 1 edit(s), 1543B → 1546B
✅ FileSkill wrote out/equation-solver/display-tex/v2/display-tex.html (1546 chars)
🧪 [Tester] Validating display-tex.html (attempt 1/5)
✅ [Tester] display-tex.html PASSED all checks (1546 bytes)
[PA] ✅ Tester approved — ending pipeline
```

In the pre-audit tree the tester would have reported "file does not
exist" at `out/equation-solver/v2/display-tex.html` (no sub-project
segment) and looped the coder back with a false-negative verdict.

### Diff vs fixture — exactly 1 line

```
$ diff out/equation-solver/display-tex/v1/display-tex.html \
       out/equation-solver/display-tex/v2/display-tex.html
47c47
<   <div id="display">$$E = mc^2$$</div>
---
>   <div id="display">$$a^2+b^2=c^2$$</div>
```

7 characters replaced. 1543B → 1546B. Matches Post-M3.1 byte-for-byte.

### Feature table — fixture vs final v2

| Feature in fixture                    | Present in v2 output? |
|---------------------------------------|-----------------------|
| `background: #111` (dark theme)       | ✅ preserved |
| `color: #eee`                         | ✅ preserved |
| `#status` div + "typesetting…" copy   | ✅ preserved |
| `__mathjax_ready__` window flag       | ✅ preserved |
| `<div id="display">…</div>`           | ✅ structure preserved, formula swapped |
| Custom `-apple-system` font stack     | ✅ preserved |
| Subtitle paragraph                    | ✅ preserved |
| Formula swap (`E=mc^2` → `a^2+b^2=c^2`) | ✅ present |
| `ADMIN_NOTE` / monologue leak          | ✅ no leak |

**0 ❌ / 9 ✅.** Matches Post-M3.1.

### Verdict

**M0 remains closed post-audit.** Primary fix-turn path unregressed.
The predicted follow-on — "bare 'fix the typesetting' turn N+1 still
reaches the nested fixture because session memory now carries
`sub_project`" — was not exercised by this single-turn re-read; it is
covered by `test_iterative_session_restores_sub_project_from_memory`
at the source level. Recommend a two-turn live re-read at the next M1
attempt when there is a conversational follow-up worth tracing.
