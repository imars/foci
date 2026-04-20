# Coder model selection — design notes

**Status:** draft (2026-04-19). Option A shipped; Option B captured for later review.

## Trigger: conv4 T2 failure (2026-04-19)

Conversational E2E session `/tmp/loki-conv4.log`:

1. T1 builds `out/equation-solver/v1/equation-solver.html` cleanly.
2. T2 user asks: "the MathJax preview shows raw text — please fix only the typeset call".
3. `PA_Runtime` correctly detects iterative refinement:
     `[PA] Iterative refinement detected for slug=equation-solver (prior_ext=.html)
      — coder will use surgical edits`
4. `ModelSelector` routes the fix turn to `qwen3:1.7b`:
     `🎯 [ModelSelector] Task 'I tested v1 in browser...'
      → complexity=simple, selected=qwen3:1.7b (2.0B)`
5. `coder._should_use_tool_mode` gates on `min_model_params_b=3.0`.
6. **qwen3:1.7b < 3.0 → tool mode skipped → full-file rewrite drops prior edits.**

The irony: the task IS conceptually simple (one-line typeset fix), but it requires the
model to emit valid SEARCH/REPLACE JSON — which 1.7B params can't reliably do. "Simple
complexity" means "the *change* is small," which is precisely when surgical mode wins.

## Root cause

The selector's `complexity` axis conflates two independent signals:

| Axis                 | Question it answers                                 | Signal source                   |
| -------------------- | --------------------------------------------------- | ------------------------------- |
| **change size**      | How much code needs to move?                        | keyword match on prompt         |
| **output structure** | Does the model have to emit well-formed JSON/DSL?   | downstream routing (tool mode)  |

Today the selector only knows about the first. The coder's tool-mode gate introduces
an implicit floor on the second. When the first axis picks a model that violates the
second, tool mode silently degrades to rewrite.

## What shipped — Option A

**One-line behavioral change** (`src/runtime/model_selector.py` + `src/agents/coder.py`):

- `select_model(..., iterative_refinement: bool = False)` — new kwarg.
- When `iterative_refinement=True` AND classification is "simple", bump the tier to
  "moderate" (min_params 3.0B). Moderate + complex classifications are unaffected.
- Coder passes `is_iterative_refinement=state.get("iterative_refinement", False)`
  through at [src/agents/coder.py:991](../../src/agents/coder.py:991).

Test: [tests/test_model_selector_iterative_tier.py](../../tests/test_model_selector_iterative_tier.py) —
six cases covering the bump, the no-op paths, and the preference override.

**Tradeoff accepted:** iterative turns that don't actually need SEARCH/REPLACE
(e.g. tester says "missing DOCTYPE", coder appends it) will run on a 3B+ model even
though a 1.7B could technically handle the append. The latency cost is small
(~1–2s per turn on local) and the reliability win is large.

## Longer-term — Option B: tier by output structure, not complexity

### Framing

Split selection into two independent axes:

1. **`complexity`** — already exists. Governs reasoning depth / raw capability.
2. **`structure_requirement`** — NEW. Governs whether the model must emit structured
   output (SEARCH/REPLACE JSON, tester JSON, schedule spec, tool-call JSON).
   Possible values:
   - `none` — free-form prose or completion; 1.7B is fine.
   - `tool_call` — must emit valid JSON tool-call args; ≥3B.
   - `dsl` — must emit strict DSL/SEARCH-REPLACE; ≥4B.

### Request shape

```python
selected = model_selector.select_model(
    query=user_request,
    preference=model_preference,
    structure_requirement="dsl" if is_iterative_refinement else "none",
)
```

### Where the signal comes from

`structure_requirement` is a *routing* signal, not a prompt signal. It should be set
by the caller who knows which downstream mode will run:

| Caller site                                      | Value        | Reason                           |
| ------------------------------------------------ | ------------ | -------------------------------- |
| coder.py — iterative refinement path             | `"dsl"`      | will attempt tool-mode SEARCH/REPLACE |
| coder.py — fresh build                           | `"none"`     | full-file write, no structure enforcement |
| tester.py                                        | `"tool_call"` | tester emits JSON verdict        |
| architect.py — schedule spec                     | `"dsl"`      | emits schedule DSL               |
| PA_Runtime — classify-only (infer_extension etc) | `"tool_call"` | short JSON output                |

### Migration path

1. Add `structure_requirement` kwarg to `ModelSelector.select_model` (default `"none"`).
2. Move the `iterative_refinement → moderate tier` rule from Option A into the new
   axis: `structure_requirement in ("tool_call", "dsl")` enforces min 3.0B.
3. Switch callers one by one. Option A's `iterative_refinement` kwarg becomes
   deprecated but not removed — we keep it as a convenience shim that sets
   `structure_requirement="dsl"` internally.
4. Re-tune the floors against measured success rates
   (see "Calibration" below).

### Interactions to watch

- **Remote provider tiers** (`remote_tiers` in `model_selector.yaml`) are also
  "simple/moderate/complex". They need the same split — `cloudflare` (3B) should
  not serve tool-call tasks. Add a `structure_capable: true/false` flag per provider.
- **Provider health** (#306) — when a tool-mode-capable provider is rate-limited,
  falling back to a "simple"-tier provider must continue to respect the structure
  floor. Today `_pick_remote_sentinel` iterates a flat chain; it should filter by
  capability.
- **Escalation** — `escalate()` already walks up by param size, which naturally
  preserves structure capability. No change needed there.

## Broader audit surface (from the trigger task — captured, not actioned)

These are peripheral to the conv4 T2 fix but worth revisiting:

### 1. Tier calibration vs. real workloads

`config/model_selector.yaml` tiers were set by eyeballing Ollama model sizes, not
measured against outcomes. We should:

- Aggregate per-model `llm_stats` from `data/memory.json` (if present) into a
  coverage × success-rate matrix.
- Re-derive the min_params cutoffs empirically.
- Revisit the keyword lists: "test" currently forces `simple`, which is the bug
  that triggered this whole exercise — a fix-turn prompt often contains "test".

### 2. Provider health integration is loose

`select_model` does not consult `provider_health.py`. It picks a "best" model
naively and only learns about rate limits / outages when the invoke fails. The
`select_remote_provider` method does consult health, but the main `select_model`
path doesn't. Consider: health filtering at `_usable_models()` level so every
code path inherits it.

### 3. `safe_invoke(timeout_seconds=10)` for fast-LLM utility calls

`src/utils/llm_utils.py` hardcodes 10s for classify/infer utility calls. Cold
starts on SambaNova/GitHub Models routinely exceed this. Either:

- Bump to 30s (cost: slower failure detection).
- Split into "warm" vs "cold" paths and adapt per provider.
- Let the provider-health layer report observed cold-start latencies and pick
  a timeout from that.

### 4. Iterative refinement + small file → wasted tool mode?

`coder.py:904` currently unconditionally skips tool-calling mode on iterative
refinement. For small files (< ~1KB), a fresh rewrite may be cheaper than a
round-trip to emit + apply SEARCH/REPLACE JSON. A size threshold
(`iterative_min_bytes_for_tool_mode`, default 500B?) is worth an experiment,
but only after Option A has shown meaningful gains on the large-file case.

## Decision

- **Ship Option A now** (done).
- **Option B**: draft above. Leave for Ian's review — do not ship without
  approval. The right trigger to revisit: once we have 2–3 more motivating
  cases where `complexity` and `structure_requirement` disagree, the abstraction
  will pay for itself. With only one case, Option A's one-line bump is enough.
