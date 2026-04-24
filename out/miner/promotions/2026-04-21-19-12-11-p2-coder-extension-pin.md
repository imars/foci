# Promotion: p2-coder-extension-pin — DEFERRED (not landed)

- Candidate id: `p2-coder-extension-pin`
- Kind: (tentatively) `coder_negative_example` — re-classified below.
- Authority level: initially hypothesised as §6 (a) (coder negative
  example), re-classified after diagnosis as §6 (e)-adjacent (L1
  CORE_PROMPT refinement / planner-prompt category). M2 v1 does not
  gate that category.
- Source report: `out/miner/reports/2026-04-21-01-09-next-steps.md`
  §5 "P2 — Planner/coder: pin output extension from architect
  decomposition".
- Source PR: #396 (miner pass 2).
- Source sessions:
  - `bench-expression-evaluator-default-1776714438` (the true P2
    misroute — default-variant bench, prompt contains no Lisp cue,
    output landed as `.lisp`).
  - `bench-conways-life-lisp-1776715631` (adjacent failure mode —
    user DID mean Lisp, but the slug generator dropped the cue so
    neither manifest nor project_slug carries it).
- Observed in: 2 sessions (sharpened denominator); 4 sessions in the
  7d harness window under the conservative per-event classifier.
- Promoted at: **not promoted** — this record documents a
  deliberate stop-and-report.

## Status

**Stop-and-report.** The metric (`coder_extension_mismatch`) and the
candidate registry entry land in this PR. The coder invariants block
is **not** modified. No rule text is appended to
`src/agents/coder_promotions.yaml`.

## Diagnosed failure chain

Session `bench-expression-evaluator-default-1776714438`:

1. **Prompt (L1).** Bench runner submitted:
   `Build an arithmetic expression evaluator that parses and
   evaluates strings like "(3 + 4) * 2 - 5" supporting + - * / and
   parentheses. Include a demo that evaluates three example
   expressions. (default version)`
   No Lisp cue anywhere — "default version" suffix flags it as the
   non-Lisp variant of the A/B bench (PR #387).

2. **Planner (L1).** `run_pipeline=true`. No `language` field set on
   the `LokiActionPlan` — user didn't name a niche language.

3. **Pipeline init (`pa_runtime._create_init_state`).**
   - `_keyword_extension_pick(query)` scanned `lang_extensions`
     from `src/runtime/pa_runtime.yaml`. No match —
     `.lisp: [lisp, common lisp, clisp, sbcl]` keywords are absent
     from the prompt.
   - Fell through to the LLM fallback
     `infer_extension(llm, query, ...)` in
     `src/utils/llm_utils.py`, which prompts with
     `_EXTENSION_PROMPT`. **The LLM returned `.lisp`** — almost
     certainly because the parenthesised example `(3 + 4) * 2 - 5`
     and the "parses and evaluates" phrasing biased it toward an
     S-expression interpreter. This is the PR #387 "false-positive
     Lisp detection on parenthesised prompts" class.
   - `_learn_extension(".lisp", query)` persisted the keywords
     into `pa_runtime.yaml` (further poisoning the corpus for
     subsequent runs — though the persistence is keyed to rare
     content words that won't typically re-trigger).
   - `target_filename` pinned to `arithmetic-evaluator.lisp`
     before the architect ran.

4. **Architect (L2).** Emitted manifest_name
   `focus_arithmetic_evaluator` (no Lisp cue). The architect does
   not currently carry or emit a target file extension; the pipeline
   has already chosen one.

5. **Coder (L2).** Received `target_filename=arithmetic-evaluator.lisp`
   as authoritative. Wrote to that filename. The coder had no
   signal that the extension was wrong — it executed the invariant
   promoted in PR #356 ("you MUST emit that exact filename") exactly
   as designed.

6. **Tester (L2).** Emitted
   `"No validation rules for .lisp files and no domain knowledge
   configured. Output as ."` on all 5 intermediate cycles, then
   rubber-stamped `success=True` at max iterations (PR #409's
   validator-gap promotion addresses that part separately).

**Evidence.** Architect event and build_outcome events from the
session (from
`/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/upbeat-clarke-347a96/data/observations/2026-04/events.jsonl`):

```
architect_decomposition  manifest_name=focus_arithmetic_evaluator
build_outcome            output_file=out/arithmetic-evaluator/v4/arithmetic-evaluator.lisp
```

## Why this isn't a coder rule

The proposed coder rule framing from the companion next-steps doc
§5 ("when the architect decomposition doesn't specify `.lisp` in the
manifest, the coder should refuse to emit a `.lisp` file") does not
match the observed failure shape:

- The coder does not choose the extension. `target_filename` is
  pinned at `_create_init_state` before the coder runs.
- The architect does not currently emit a target extension at all —
  its manifest carries `manifest_name`, `title`, `description`, but
  no `target_filename` or `extension` field.
- The existing coder invariant from PR #356 says the coder MUST
  emit the exact target_filename — the proposed rule would
  directly contradict that.

A coder-layer rule here would be measurement-theatre: the coder has
no latitude to change the extension it was handed. The prompt
addition would either (a) do nothing, or (b) introduce a conflict
with #356.

## Where the fix actually lives

Two candidate surfaces, both upstream of the coder:

1. **`_EXTENSION_PROMPT` in `src/utils/llm_utils.py`** — add an
   explicit guard against inferring Lisp from parenthesised examples
   in the prompt. Shape: one additional sentence in the inference
   prompt ("Parentheses in quoted example strings do NOT indicate
   Lisp — only infer Lisp if the user explicitly names a Lisp
   dialect."). This is the surgical fix, but it modifies a
   planner-adjacent LLM prompt.

2. **`pa_runtime._infer_extension`** — after LLM fallback returns,
   cross-check against a short list of user-prompt cues. If the LLM
   returns a niche extension but the prompt contains none of its
   cue tokens, fall back to `.py`. Same spirit as #2, surfaced in
   Python rather than prompt text.

Either is a small change. Both fall outside the M2 v1 promotion
taxonomy as currently gated:

- `_EXTENSION_PROMPT` is an LLM prompt that shapes pipeline-init
  behaviour. It's closest to §6 authority level (e) "L1 CORE_PROMPT
  refinements" in blast-radius profile — every pipeline-task that
  needs an extension runs through it. The design doc's explicit
  guidance: "strict gate — human-reviewed always + mandatory
  eval-harness delta ≥ threshold across a *large* replay set (not
  just recent sessions) + staged rollout (canary project first) +
  auto-revert on any regression signal."
- `_infer_extension` is Python control flow, not a prompt, but the
  behavioural change flows from the same classifier. Promoting a
  code-flow change under the M2 prompt-rule path would be
  category-confusion.

M2 v1 does not have the harness delta or staged-rollout
infrastructure to gate either surgery safely. The next-steps doc §5
explicitly called this out for P2: "M2 promotion here requires code
surgery on the planner, not just a prompt addition. Higher-touch
than P1. Probably needs its own design PR before the M2 promotion."

## What this PR does land

1. **Baseline metric** at `src/learner/metrics/coder_extension_mismatch.py`
   — counts sessions where architect + niche-extension output
   diverge from cue. Tests under
   `tests/test_metric_coder_extension_mismatch.py`.
2. **Candidate registry entry** `p2-coder-extension-pin` in
   `src/learner/promotions.py` with `metric_id="coder_extension_mismatch"`.
   Kind is tentatively `coder_negative_example` so the M3 harness
   (gate-eligible per §6 a/b) can measure the baseline; the rule
   text is marked `[DEFERRED]` and no invariant lands in the coder
   prompt.
3. **M3 harness wiring** — the metric is registered in
   `src/learner/eval.py::_load_builtin_metrics()` so future runs
   can re-slice the data.
4. **M3 harness run** — see below. Partial verdict (empty post
   slice), gate blocks — correctly.

## Baseline metric (pre-deferral)

- Metric id: `coder_extension_mismatch`
- `window`: `7d`
- `sessions_total`: `134`
- `sessions_architect_niche_output`: `6` (sharpened denominator —
  sessions that reached architect + niche-extension build_outcome)
- `sessions_mismatch`: `2`
- `regression_rate`: `0.3333`
- `mismatch_session_ids`:
  - `bench-conways-life-lisp-1776715631`
  - `bench-expression-evaluator-default-1776714438`
- `project_filter`: `None`

Run command:

```
python -m src.learner.metrics.coder_extension_mismatch --window 7d --json
```

## M3 harness verdict

Command:

```
python -m src.learner.eval --candidate p2-coder-extension-pin --cut-date 2026-04-21
```

Report: `out/miner/eval/2026-04-21-19-11-23-p2-coder-extension-pin.md`.

| metric | value |
|---|---|
| baseline rate | 0.0305 (4/131 sessions) |
| post rate | 0.0000 (0/3 sessions) |
| delta | −0.0305 |
| threshold | +0.0000 |
| verdict | ⚠️ PARTIAL |
| gate | blocks_promotion=True |
| reason | insufficient_data: post=3 < min_sessions=10 |

Rate divergence note: the harness applies `event_matches` per-event
and divides by *all* sessions in the window, so it reports a
conservative, diluted rate (4/131 = 0.0305). The session-level
`measure()` uses the sharpened denominator (2/6 = 0.3333). Both
are in this provenance so a reviewer can see the gap. The
per-event classifier can only see `project_slug` on a single event;
the session-level check sees the full (manifest_name ∪ project_slug)
cue set, and clears two sessions the per-event path catches
(`bench-priority-queue-lisp-1776714295`, `lisp-test-build`). The
per-event gap is documented in the metric's docstring — upgrading
the harness to pass a session view to the classifier is a
follow-up, not in scope for this PR.

Harness observations (first new-candidate gate run):

- The historical path worked end-to-end. No `NotImplementedError`
  from the live-replay path — as expected, since the candidate is
  log-visible.
- The run was fast (<10s on the canonical checkout + 15 worktrees).
- The gate correctly blocks the promotion on insufficient post
  data. This is exactly the safety behaviour M3 was designed for.
- One surprise: the harness's conservative per-event rate
  (0.0305) differs from the sharpened-denominator rate (0.3333).
  For OFE (PR #356) the two agreed by construction because the
  metric key was a `tester_verdict` error_sig check. For this
  metric the key is an architect × build_outcome relationship,
  which the single-event classifier can only approximate. Noted;
  not a blocker.

## What happens next

- **Short term.** Do not land a coder rule for P2. Keep the metric
  live; re-measure after the next batch of natural L2 runs to see
  whether the rate moves (either up as more misroutes accrue, or
  down if #387's architect fix indirectly addresses this).
- **Medium term.** A separate PR (or design doc) scoping a planner-
  prompt promotion path — where rules that modify prompts upstream
  of the coder (`_EXTENSION_PROMPT`, the planner's `CORE_PROMPT`,
  architect templates) land under a stricter gate than M2 v1
  provides. That's §6 (e)-shaped work that M3's harness is almost
  ready to support but M2's promotion CLI is not.
- **Long term.** The architect could carry a target-extension field
  in its manifest, which the coder would then validate. That is the
  structural refactor task §2 ("Do NOT refactor how extensions flow
  from planner → architect → coder") explicitly excluded from this
  PR; noted for a future design discussion.

## Next-review plan

Re-run:

```
python -m src.learner.metrics.coder_extension_mismatch --window 7d
```

after **≥ 10 natural L2 runs** that reach architect + niche-extension
build_outcome land in the observation log. The sharpened denominator
is currently 6; doubling it to 12 makes a post-promotion rate
statistically distinguishable from the baseline 0.3333 at a 1/3
detection threshold. If the rate stays flat, that's a signal the
planner-prompt promotion path should move up in priority. If the
rate drops organically (e.g. because the corpus shifts away from
A/B bench shapes), document and defer the planner-prompt work.

## Relationship to P1 / P3 / P4

- **P1 (#409)** — landed independently. The .lisp validator will
  cause the rubber-stamp path to fail honestly instead of
  succeeding, so a misrouted `.lisp` session will now exit with
  success=False rather than success=True. This means the P2 class
  is *more visible* (tester no longer masks it) but the underlying
  misroute is unchanged. P2's fix remains a planner-prompt concern.
- **P3 (cross-language router correctness)** — still deferred per
  next-steps doc §5.3. No change.
- **P4 (miner provider-health integration)** — infrastructure, not
  a promotion. No change.
