# Plan: Limited Integration Test for Loki Self-Reflection

## Context

The 26 unit/scenario tests verify the full reflection chain with mocked LLMs. Now we need a limited integration test that hits a real LLM to confirm Loki actually changes its behavior when reflections are present — not just that the plumbing works, but that a real model responds meaningfully to reflection context.

## Approach

Add 2 integration tests to the existing `tests/test_loki_reflection_scenarios.py` file (keeping everything together). Mark them `@pytest.mark.live` so they're skipped when no Ollama model is available, and only run on demand.

### Test 1: `test_live_loki_references_pdf_reflections`
- Pre-populate journal with 4 PDF failures (reuse existing `_populate_journal` helper)
- Call `loki_planner.plan()` with a real LLM: "Build me a PDF report of monthly sales"
- Assert the reply mentions PDF issues, alternatives, or research — i.e. Loki doesn't blindly say "building it now"
- **1 LLM call**

### Test 2: `test_live_loki_normal_without_reflections`  
- Empty journal (clean slate)
- Call `loki_planner.plan()` with same LLM: "Build me a counter app"
- Assert the reply does NOT contain reflection warnings — confirms no false positives with a real model
- **1 LLM call**

**Total: 2 LLM calls.** Uses the existing `live_llm` fixture which prefers `deepseek-v3.1:671b-cloud` and falls back to local models.

## Files to modify

- **`tests/test_loki_reflection_scenarios.py`** — Add a new `TestLiveReflectionIntegration` class at the bottom with the 2 tests, both marked `@pytest.mark.live`

## Verification

```bash
# Run just the integration tests (requires Ollama)
python -m pytest tests/test_loki_reflection_scenarios.py::TestLiveReflectionIntegration -v -s

# Confirm unit tests still pass
python -m pytest tests/test_loki_reflection_scenarios.py -m 'not live' -v
```
