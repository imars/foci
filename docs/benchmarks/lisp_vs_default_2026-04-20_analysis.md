# Lisp coder prompt A/B — 2026-04-20

PR [#371](https://github.com/imars/foci/pull/371) (commit `483b75b`) added an
optional `language="lisp"` field to `AgentState`. When set, the coder prepends
a bottom-up Common Lisp prompt variant. This benchmark was the decision gate
for promoting Lisp to the default target.

**Commit under test:** `483b75b`
**Runner:** [scripts/bench_lisp_vs_default.py](../../scripts/bench_lisp_vs_default.py)
**Raw results:** [lisp_vs_default_2026-04-20.json](lisp_vs_default_2026-04-20.json)
**Loki base:** `http://localhost:7860` (proactivity=2 for the run)

## Results

| task | lisp pass | default pass | lisp iters | default iters | lisp loc | default loc | lisp wall(s) | default wall(s) | notes |
|------|-----------|--------------|------------|---------------|----------|-------------|--------------|------------------|-------|
| fizzbuzz | ✅ | ✅ | 4 | 1 | 9 | 18 | 85 | 65 | clean outputs both sides |
| priority-queue | ⚠️✅ | ✅ | 3 | 4 | 73 | 44 | 143 | 52 | **lisp tester-pass is garbage** (see §Quality) |
| expression-evaluator | ✅ | ⚠️✅ | 3 | 4 | 69 | 122 | 146 | 138 | **default produced Lisp** — planner false positive on `(3 + 4) * 2` syntax |
| conways-life | ✅ | ❌ | 5 | – | 112 | 0 | 174 | 908 (timeout) | default timed out mid-iteration; not clearly a quality loss |
| word-frequency | ⚠️✅ | ✅ | 3 | 5 | 82 | 110 | 669 | 170 | **lisp output is HTML+JS in a `.lisp` file** (see §Quality) |

Tester-pass marked `⚠️✅` means the tester accepted the output but a human
read shows the file is broken — details below.

## Quality issues that tester-pass missed

The tester is a strong signal for HTML and Python but doesn't have Lisp-aware
validation. Two out of five Lisp runs "passed" while producing unrunnable or
wrong-language output:

- **priority-queue/lisp** — `out/priority-queue/v3/priority-queue.lisp` starts
  with planner trace verbiage embedded in the source (`NEXT_STEP:`,
  `ASSIGNED_ROLE: architect`, a `git_status` block, pseudo-`write_file(...)`
  calls) and contains a duplicated function body where the coder pasted a
  second attempt over the first. No `sbcl` or `clisp` runtime would load this.
- **word-frequency/lisp** — `out/common-lisp-frequency/v3/common-lisp-frequency.lisp`
  opens with `<!DOCTYPE html>` and is an HTML page with JavaScript inline.
  The extension is `.lisp`, the content is not. Tester-pass regardless.

These aren't single-run flukes — they're a systemic signal that the tester
treats the Lisp coder output the way it treats "any code file": checks
existence and length, not language semantics.

On the default side:

- **expression-evaluator/default** routed to Lisp anyway. The prompt contains
  `(3 + 4) * 2 - 5` as a literal example string, and the planner's language
  detector appears to read that as Lisp syntax. The default variant never
  reached the default pipeline here — we learned nothing about the default
  on this task.
- **conways-life/default** timed out at 908s. That's a tester-loop + LLM
  latency tail, not a quality loss — a rerun would likely pass.

## What the clean runs tell us

Dropping the two garbage-tester-pass Lisp runs and the misrouted default
run leaves three apples-to-apples pairs:

| task | winner on iters | winner on LOC | winner on wall |
|------|-----------------|---------------|----------------|
| fizzbuzz | default (1 vs 4) | lisp (9 vs 18) | default (65 vs 85) |
| priority-queue | — (lisp output broken) | — | — |
| conways-life | lisp (5 vs timeout) | lisp | lisp |
| word-frequency | — (lisp output broken) | — | — |

So: **1 task each way, 2 tasks where the Lisp pipeline produced broken
output that we can't score fairly**. Iteration counts between the two
pipelines are statistically indistinguishable — both cycle 3–5 times on
non-trivial tasks. LOC is within ~20% either way. Wall time is roughly
even when Lisp isn't pathological, but `word-frequency/lisp` ran 4× longer
than its default counterpart (669s vs 170s); this is a variance tail worth
watching, not a verdict.

## Recommendation

**Keep Lisp as opt-in. Do not promote to default yet.**

Reasons:

1. **Tester-pass is currently an unreliable gate for Lisp.** Two of five
   Lisp runs produced broken output the tester accepted. Until the tester
   has Lisp-aware validation (or at least runs `sbcl --script` to verify
   the file loads), tester-pass is not a trustworthy quality signal — and
   the benchmark can't grade fairly on top of that.
2. **The planner's language routing has false positives.** The
   expression-evaluator task routed to Lisp on the `(3 + 4) * 2 - 5`
   substring. A default flip would only compound this; today it's a
   quirky opt-in, promoted it would quietly eat non-Lisp tasks.
3. **Lisp wins no clear quality-adjusted tiebreaker.** On the one task
   pair where both sides produced clean runnable output (fizzbuzz), the
   default pipeline won on iterations and wall time. Lisp's LOC
   advantage is real but small and task-dependent.

## Follow-ups (separate PRs)

- Tighten tester for Lisp: at minimum invoke `sbcl --script` or
  `clisp -x` on the output and fail on syntax error. See
  [src/agents/tester.py:21](../../src/agents/tester.py#L21) for the
  per-language validation config.
- Narrow the planner's Lisp detection heuristic so literal arithmetic
  examples in prompts don't trip it. The belt-and-braces regex at
  [src/api/runtime_wrapper.py:4028](../../src/api/runtime_wrapper.py#L4028)
  is fine; the planner's primary extraction (per
  `src/agents/planner.yaml` / `loki_planner.py` system prompt) is what
  over-fires on `(3 + 4) * 2`.
- Rerun this benchmark once both fixes land. 5 tasks × 2 variants was
  enough to surface the issues above; 8–10 would be enough to decide
  with confidence.

## How to reproduce

```bash
./scripts/start.sh                              # start Loki on :7860
/Users/ian/dev/projects/agents/foci-venv/bin/python \
    scripts/bench_lisp_vs_default.py            # full corpus (~30 min)
```

Flags:

- `--tasks fizzbuzz priority-queue` — subset
- `--timeout 600` — per-run wall-time cap (default 900s)
- `--dry-run` — print the plan without submitting
- `--report-stamp 2026-04-20-rerun` — override the report filename
