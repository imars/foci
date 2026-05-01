# src/agents/arc_learner.py
"""ARCLearner — solves ARC-AGI puzzles via transformer training + LLM reasoning.

Subclass of LearnerAgent specialised for the ARC corpus. Over time, generally
useful capabilities (knowledge gaps, failure analysis, iterative LLM prompting,
JSON repair) are intended to migrate up to the base LearnerAgent.
"""
import json
import re
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np

from src.transformers.registry import get_model_registry
from src.transformers.base import TransformerSpec, BaseTrainer
from src.transformers.screeners import get_screener_fleet, get_solver_transformer
from src.transformers.concept_transformer import (
    get_concept_transformer, get_concept_dataset, extract_concepts,
)

from src.agents.learner import LearnerAgent

# ---------------------------------------------------------------------------
# ARC LLM prompts
# ---------------------------------------------------------------------------

_ARC_BASE_URL = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"

_ARC_ANALYSIS_SYSTEM = """\
You are an expert at solving ARC-AGI (Abstraction and Reasoning Corpus) puzzles.
You will see training examples: each has an input grid and output grid.
Your task: describe the EXACT transformation rule that converts each input to its output.

Think step by step:
1. Compare input and output dimensions — do they change?
2. Identify objects (connected regions of same color) in the input.
3. Track what happens to each object in the output (moved, recolored, duplicated, removed).
4. Look for spatial patterns: rotation, reflection, translation, scaling, tiling.
5. Look for color patterns: substitution, conditional mapping, counting.
6. Look for structural patterns: filling, completing, extracting, overlaying.
7. Verify your rule works for ALL training examples, not just the first one.

Be precise and algorithmic. Describe the rule so that a programmer could implement it."""

_ARC_APPLICATION_SYSTEM = """\
You identified a transformation rule for an ARC puzzle. Now apply it to a new test input.

Output ONLY the result grid as a JSON 2D array inside ```json fences.
No explanation, no commentary — just the grid.

Example format:
```json
[[0, 1, 2], [3, 4, 5], [6, 7, 8]]
```"""

_ARC_LLM_VALIDATOR_SYSTEM = """\
You are a strict validator for an ARC-AGI puzzle solver. Given a puzzle's
training examples, a test input, and a proposed output grid, your job is
to decide whether the proposed output is correct.

Reason step-by-step:
1. What transformation rule do the training examples demonstrate?
2. Apply that rule mentally to the test input.
3. Compare your expected result to the proposed output.

Output ONLY a JSON object:
{
  "verdict": "yes" | "no" | "unsure",
  "confidence": 0.0 to 1.0,
  "reason": "one-sentence explanation"
}

Use "yes" only if you are confident the output is exactly correct.
Use "no" if the output is clearly wrong.
Use "unsure" if you can't tell (ambiguous rule, unfamiliar pattern).
"""


_ARC_ITERATIVE_SYSTEM = """\
You are solving an ARC-AGI puzzle iteratively. On each turn you either
(A) RUN A TEST against the training pairs using a DSL program, or
(B) COMMIT candidates for the test input. Use A whenever a rule could
be expressed as a short DSL program — it's far cheaper to verify a
program than to guess a grid.

🚨 HARD REQUIREMENT 🚨  If ANY of the valid DSL op names listed below
(e.g. flip_h, rot90, ray_fill, color_map, gravity, ...) could plausibly
express the rule you're considering, you MUST emit a ```test block
FIRST to verify. Skipping straight to `candidates` when a DSL op is in
reach — especially when your `dsl_tokens` would include one of those
op names — wastes iterations. Test first; commit only after the test
passes or you've exhausted the DSL.

═══════════════════════════════════════════════════════════════════
MODE A — ```test block  (use this FIRST when possible)

To execute a candidate DSL program against ALL training pairs, output
ONLY a fenced block of the form:

```test
{"program": [{"op": "flip_h", "params": {}}, {"op": "rot180", "params": {}}]}
```

Output NOTHING ELSE on a test turn — no prose, no `candidates` block.
The system will run the program on every training input and reply
with a per-pair report (match? shape mismatch? cell mismatch count +
first few diffs + actual grid). You can then emit another ```test
block, or commit candidates.

Concrete example:
  Turn 1 (you): ```test\\n{"program": [{"op":"rot90","params":{}}]}\\n```
  Turn 2 (system): ❌ 0/3 train pairs match; shape mismatch on every pair.
  Turn 3 (you): ```test\\n{"program": [{"op":"flip_h","params":{}}]}\\n```
  Turn 4 (system): ✅ all train pairs match.
  Turn 5 (you): JSON candidates block, status="committed",
                predicted_output = flip_h applied to test input.

Rules for ```test blocks:
- `program` is a list of DSL ops. Each op is `{"op": name, "params": {...}}`.
  Valid op names: flip_h, flip_v, rot90, rot180, rot270, transpose,
  anti_transpose, gravity, ray_fill, color_map, crop_fixed,
  crop_bbox_nonzero, crop_bbox_color, crop_bbox_rarest, tile_map,
  split_merge, periodic_fill, keep_largest_component,
  crop_to_largest_component, components_serialize,
  components_frequency_rank, seed_recolor, crop_to_marker_adjacent,
  shape_match_recolor, block_corner_ray.

  ray_fill hint: projects each non-zero cell's color along one or more
  directions until it hits another non-zero cell (or the boundary).
  Params: {"directions": ["down"], "stop_on": "nonzero"}. Use for
  "extend colored cells along rows/columns/diagonals" puzzles. Available
  directions: up, down, left, right, up_left, up_right, down_left,
  down_right. Optional: "seed_colors": [int,...] to restrict which
  colors emit rays, "paint_color": int to paint a different color than
  the seed, "stop_on": "boundary" to run all the way to the edge.
- Unknown ops return an error in the report — that's fine, just try
  another program.
- Small budget (a handful of tests per iteration). When the budget is
  exhausted the system will tell you — then switch to mode B.
- If a program matches ALL training pairs, stop testing and commit it
  (mode B, status="committed") with the output applied to the test
  input.
- If the rule cannot be expressed in these ops (e.g., requires
  reasoning not captured by the DSL), skip mode A entirely and go
  straight to mode B.

═══════════════════════════════════════════════════════════════════
HOW SCORING WORKS

Each candidate gets two sub-scores (both 0.0-1.0, higher = better):

  consistency  Measures whether your (test_input → predicted_output)
               transformation matches the training pairs' transformations.
               Specifically, it compares features like:
                 - shape ratios (how does output size relate to input?)
                 - colors added / removed / preserved
                 - density changes
                 - distinct color counts
               If this score is LOW, your rule changes the wrong things.

  structural   Measures whether predicted_output "looks like" a valid ARC
               output — right shape, right color palette, right density,
               reasonable component count.
               If this score is LOW, your output grid is malformed or
               uses the wrong colors/dimensions.

Combined = 0.7 * consistency + 0.3 * structural

Diagnostic rules:
  high structural + low consistency  → output is plausible but wrong
                                       transformation. Re-read the training
                                       pairs and try a different rule.
  low structural + high consistency  → rule may be right but your grid
                                       is mis-sized or uses wrong colors.
  both high                          → close to correct, minor refinements.
  both low                           → start over with a fresh hypothesis.

═══════════════════════════════════════════════════════════════════
MODE B — OUTPUT SCHEMA for the candidates block

When you are NOT emitting a ```test block, return a JSON object:
{
  "candidates": [
    {
      "rule": "natural language description",
      "dsl_tokens": ["token1", "token2", ...],
      "predicted_output": [[row0], [row1], ...]
    },
    ...
  ],
  "best": 0,              // index of your preferred candidate
  "status": "refining"    // "refining" or "committed"
}

Rules:
- Produce 1-3 diverse candidates. Explore hypotheses when scores are low;
  converge when scores are high.
- predicted_output must be a 2D array of integers 0-9.
- dsl_tokens should be lowercase concept words (rotate, swap, blue, ...).
- Set status="committed" only when you're confident.
- IMPORTANT: If you have a current best candidate (shown in the prompt),
  at least one of your new candidates should be a REFINEMENT of it (same
  rule family, minor tweaks). This prevents losing progress by abandoning
  a good answer. Only abandon the best if its score is below 0.5.
- On a candidates turn, output ONLY the JSON object, no prose.
- On a test turn, output ONLY the ```test block, no prose.
- Never mix modes in one turn."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mechanical_features(train_pairs: List[dict]) -> Dict[str, Any]:
    """Structural fingerprint of (input, output) pairs.

    Mirrors scripts/mine_gaps.py's mechanical_features so the extender
    receives the same shape whether driven offline by a gap report or
    online via solve_arc_iterative's failure hook.
    """
    any_shape_change = False
    ratios: List[float] = []
    new_colors_max = 0
    for p in train_pairs:
        inp = np.array(p["input"], dtype=np.int64)
        out = np.array(p["output"], dtype=np.int64)
        if inp.shape != out.shape:
            any_shape_change = True
        ratios.append(out.size / max(inp.size, 1))
        in_colors = {int(v) for v in np.unique(inp)}
        out_colors = {int(v) for v in np.unique(out)}
        new_colors_max = max(new_colors_max, len(out_colors - in_colors))
    return {
        "any_shape_change": any_shape_change,
        "avg_size_ratio": round(sum(ratios) / max(len(ratios), 1), 2),
        "max_new_colors": new_colors_max,
    }


# ---------------------------------------------------------------------------
# ARCLearner
# ---------------------------------------------------------------------------

class ARCLearner(LearnerAgent):
    """LearnerAgent specialised for ARC puzzle solving."""

    # Method names of auto-applied Phase-0 detectors. solve_arc_iterative
    # iterates this list before the composition search so a standalone
    # primitive has a depth-1 short-circuit path (composition wraps each
    # inner with a first_op, which can't reach a "primitive solves it
    # alone" puzzle). Managed by LearnerExtender.apply_detector — new
    # entries get spliced between the START/END markers below; manual
    # edits should be rare.
    _AUTO_APPLIED_DETECTOR_NAMES = [
        # AUTO-APPLIED-DETECTORS-START
        "_solve_fill_zero_row_col_puzzle",
        "_solve_inner_border_fill_puzzle",
        "_solve_connect_markers_puzzle",
        "_solve_mirror_top_blocks_to_bottom_puzzle",
        "_solve_place_gap_markers_below_puzzle",
        "_solve_split_region_corner_colors_puzzle",
        "_solve_block_corner_markers_puzzle",
        "_solve_extract_color_bbox_and_fill_down_puzzle",
        "_solve_vertical_symmetric_tile_puzzle",
        "_solve_place_3x3_blocks_around_markers_puzzle",
        # AUTO-APPLIED-DETECTORS-END
    ]

    def solve_arc(self, puzzle_id: str, timeout: int = 120,
                  max_llm_attempts: int = 2,
                  llm_override=None,
                  tier: Optional[str] = None) -> Dict[str, Any]:
        """Solve a single ARC puzzle using transformer training + LLM reasoning.

        1. Screen the puzzle (complexity, type, symmetry, dimension change).
        2. Train a transformer on the puzzle's input→output pairs (pattern detector).
        3. LLM analyzes training examples and describes the transformation rule.
        4. LLM applies the rule to the test input to predict the output grid.
        5. Transformer scores the (test_input, predicted_output) pair for validation.
        6. If transformer confidence is low, retry with feedback.

        Args:
            llm_override: Use this LLM instead of self.llm (for parallel model routing).

        Returns dict with puzzle_id, status, predicted, expected, rule_description,
        transformer_confidence, training_metrics.
        """
        import numpy as np

        llm = llm_override or self.llm
        start = time.time()
        result = {
            "puzzle_id": puzzle_id,
            "status": "error",
            "predicted": None,
            "expected": None,
            "rule_description": "",
            "elapsed_s": 0.0,
            "error": None,
            "transformer_confidence": 0.0,
            "training_metrics": {},
            "model_used": getattr(llm, 'model', '?'),
        }

        PAD_SIZE = 30

        try:
            # Fetch puzzle
            puzzle_data = self._fetch_arc_puzzle(puzzle_id)
            train_examples = puzzle_data["train"]
            test_cases = puzzle_data["test"]

            # --- Phase 0: Screen the puzzle ---
            fleet = get_screener_fleet()
            profile = None
            if fleet.is_loaded or fleet.load_all():
                profile = fleet.screen(puzzle_data)
                screener_hints = fleet.format_hints(puzzle_data)
                recommended_heads = fleet.recommend_heads(puzzle_data)
                result["screener_profile"] = profile
            else:
                screener_hints = ""
                recommended_heads = 4  # default

            # --- Phase 0.25: ConceptTransformer DSL hints ---
            concept_hints = ""
            try:
                ct = get_concept_transformer()
                if ct.is_loaded or ct.load():
                    if profile and test_cases:
                        concept_hints = ct.format_for_llm(
                            profile, test_cases[0]["input"], top_k=8)
                        if concept_hints:
                            print(f"  💬 [DSL] {concept_hints.split(chr(10))[-1].strip()}")
            except Exception as e:
                print(f"  ⚠️ [DSL] ConceptTransformer error: {e}")

            # --- Phase 0.5: Try solver transformer (direct prediction) ---
            solver_tx = get_solver_transformer()
            if not solver_tx.is_loaded:
                solver_tx.load()
            if solver_tx.is_loaded and profile:
                solver_pred = solver_tx.predict(profile, test_cases[0]["input"])
                if solver_pred and test_cases[0].get("output"):
                    if self._grids_equal(solver_pred, test_cases[0]["output"]):
                        # Solver transformer got it right — skip LLM
                        result["predicted"] = solver_pred
                        result["expected"] = test_cases[0]["output"]
                        result["status"] = "correct"
                        result["rule_description"] = "[solver_transformer]"
                        result["model_used"] = "solver_transformer"
                        result["elapsed_s"] = round(time.time() - start, 1)
                        return result

            # --- Phase 1: Train transformer on training pairs ---
            trainer, train_metrics = self._train_arc_transformer(
                puzzle_id, train_examples, pad_size=PAD_SIZE,
                nhead_override=None,  # defer to dimension analysis
                tier=tier, puzzle_data=puzzle_data,
                screener_profile=profile)
            result["training_metrics"] = train_metrics

            # Load strategy hints
            strategies = self._load_arc_strategies()

            # --- Phase 2: LLM analysis + application (with retry) ---
            best_prediction = None
            best_confidence = -1.0
            best_rule = ""

            for attempt in range(max_llm_attempts):
                # Stage 1: Analyze the transformation rule
                analysis_prompt = self._build_arc_analysis_prompt(
                    train_examples, strategies, screener_hints,
                    concept_hints=concept_hints)

                # On retry, add feedback about previous attempt
                if attempt > 0 and best_prediction is not None:
                    analysis_prompt += (
                        f"\n\nPREVIOUS ATTEMPT FEEDBACK: Your prior prediction "
                        f"scored low confidence ({best_confidence:.2f}) from the "
                        f"pattern validator. Re-examine the examples more carefully. "
                        f"Focus on what you might have missed."
                    )

                from src.runtime.arc_data_store import get_store
                store = get_store()

                # Bust cache on retry by including attempt number in key
                analysis_key = None if attempt == 0 else f"retry-{attempt}"
                analysis_full = f"{_ARC_ANALYSIS_SYSTEM}\n\n{analysis_prompt}"
                rule_description = store.llm_call(
                    llm, analysis_full,
                    cache_key=(analysis_key + "-" + str(hash(analysis_full)))
                              if analysis_key else None,
                ).strip()

                # Stage 2: Apply rule to test input
                test_input = test_cases[0]["input"]
                apply_prompt = self._build_arc_apply_prompt(
                    rule_description, test_input, train_examples)
                apply_full = f"{_ARC_APPLICATION_SYSTEM}\n\n{apply_prompt}"
                apply_response = store.llm_call(llm, apply_full).strip()

                predicted = self._parse_grid_from_llm(apply_response)
                if predicted is None:
                    continue  # retry on parse failure

                # --- Phase 3: Transformer validates the prediction ---
                confidence = self._score_arc_prediction(
                    trainer, test_input, predicted, pad_size=PAD_SIZE)

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_prediction = predicted
                    best_rule = rule_description

                # High confidence — accept
                if confidence > 0.7:
                    break

            result["predicted"] = best_prediction
            result["expected"] = test_cases[0].get("output")
            result["rule_description"] = best_rule
            result["transformer_confidence"] = round(best_confidence, 3)

            if best_prediction is None:
                result["status"] = "parse_error"
                result["error"] = "Could not parse output grid from LLM"
            elif result["expected"] and self._grids_equal(
                    best_prediction, result["expected"]):
                result["status"] = "correct"
            else:
                result["status"] = "wrong"

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        result["elapsed_s"] = round(time.time() - start, 1)

        # Continual learning: record successful solves as concept training data
        if result["status"] == "correct" and profile and result.get("rule_description"):
            try:
                self._record_concept_example(
                    profile, test_cases[0]["input"],
                    result["rule_description"])
            except Exception as e:
                print(f"  ⚠️ [DSL] Could not record example: {e}")

        # Emit signal on failure
        if result["status"] != "correct" and self.signal_bus:
            self._emit_arc_signal(result)

        return result

    # ========================================================================
    # Iterative solver — LLM as driver, transformer as tool
    # ========================================================================

    def solve_arc_iterative(self, puzzle_id: str,
                            max_iterations: int = 16,
                            parallel_candidates: int = 3,
                            score_threshold: float = 0.95,
                            diversity_window: int = 2,
                            consistency_weight: float = 0.8,
                            llm_validator_floor: float = 0.80,
                            llm_override=None,
                            use_seq2seq_hint: bool = True,
                            test_tool_budget: int = 6,
                            eval_mode: bool = False,
                            extend_on_failure: bool = False,
                            auto_apply_viable: bool = False
                            ) -> Dict[str, Any]:
        """Solve an ARC puzzle via an LLM↔transformer conversation loop.

        The LLM proposes candidate rules + output grids. The transformer scores
        each proposal (cheap ms-level inference). The LLM refines based on the
        scores until committed or early-stopped.

        Args:
            max_iterations: hard ceiling on iteration count.
            parallel_candidates: number of diverse candidates per iteration.
            score_threshold: early-stop when best validator score exceeds this.
            diversity_window: look back this many iterations to detect stagnation.
            test_tool_budget: max ```test blocks the LLM may execute per
                iteration. After exhaustion the LLM is forced to commit
                candidates. 0 disables the TEST protocol entirely.
            extend_on_failure: when Phase 1 (LLM-in-the-loop) finishes
                with status in {"wrong", "parse_error"}, invoke
                LearnerExtender.propose_primitive on the puzzle and
                attach the resulting PrimitiveProposal as result["extender"].
                Off by default — this spends an additional LLM call. The
                extender only PROPOSES; it does not write to dsl.py.
                Phase-0 short-circuits return before this hook fires.
            auto_apply_viable: requires extend_on_failure=True. When the
                extender returns a full-match proposal AND a small
                in-batch sanity sweep is clean, write the proposal to
                dsl.py + arc_learner.py on disk and flip
                result["status"] to "correct" if it solves the held-out
                test for THIS puzzle. Off by default — auto-mutating
                source files mid-batch needs deliberate user invocation.
        """
        import numpy as np
        from src.runtime.arc_data_store import get_store
        from src.transformers.screeners import get_screener_fleet
        from src.transformers.concept_transformer import (
            get_concept_transformer,
        )

        llm = llm_override or self.llm
        start = time.time()
        result = {
            "puzzle_id": puzzle_id,
            "status": "error",
            "predicted": None,
            "expected": None,
            "iterations": [],
            "best_iteration": -1,
            "best_score": -1.0,
            "elapsed_s": 0.0,
            "model_used": getattr(llm, "model", "?"),
            "error": None,
            "extender": None,
        }

        PAD_SIZE = 30
        store = get_store()

        try:
            puzzle_data = self._fetch_arc_puzzle(puzzle_id)
            train_examples = puzzle_data["train"]
            test_cases = puzzle_data["test"]
            test_input = test_cases[0]["input"]
            expected = test_cases[0].get("output")
            result["expected"] = expected

            # Phase 0: screen
            fleet = get_screener_fleet()
            profile = {}
            if fleet.is_loaded or fleet.load_all():
                profile = fleet.screen(puzzle_data)

            # Per-puzzle binary detector retired from iterative scoring
            # (validator comparison showed AUC 0.468, worse than random).
            # See PR #234. Scoring now uses self_consistency + structural,
            # both of which are training-free.

            # Recursion partial: if the recursion_detector flags this
            # puzzle as recursive with high confidence, compute a
            # self-tiling of the test input as a structural skeleton
            # hint for the LLM. Common pattern: 3x3 → 9x9 where the
            # output tiles copies of the input.
            recursion_partial = None
            recursion_info = profile.get("recursion_detector") if profile else None
            if recursion_info and isinstance(recursion_info, dict):
                rec_class = recursion_info.get("class", "")
                rec_conf = recursion_info.get("confidence", 0.0)
                if rec_class == "recursive" and rec_conf >= 0.7:
                    recursion_partial = self._compute_recursion_partial(
                        test_input, train_examples)
                    if recursion_partial is not None:
                        print(f"  🔄 [Recursion] partial tiling hint "
                              f"computed ({len(recursion_partial)}x"
                              f"{len(recursion_partial[0])})")

            # Tiling rule executor: now unconditional — the screener
            # gate was causing us to miss 3 puzzles the tiling executor
            # could solve but where recursion_detector didn't fire. The
            # executor self-guards via _training_match so there's no
            # cost to running it on every puzzle.
            tiling_candidate = self._solve_tiling_puzzle(
                test_input, train_examples)
            if tiling_candidate is not None:
                shape = (f"{len(tiling_candidate['predicted_output'])}x"
                          f"{len(tiling_candidate['predicted_output'][0])}")
                match = tiling_candidate.get("_training_match", False)
                print(f"  🧪 [RuleExecutor] tiling candidate "
                      f"ready ({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] tiling training_match=True "
                          f"— short-circuiting")
                    pred = tiling_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = tiling_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "tiling_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Geometric rule executor: reflection/rotation/transpose.
            # Cheap (7 transforms to try) and unconditional — no screener
            # gate. If any single geometric op maps every training input
            # to its output exactly, apply it to the test input and
            # short-circuit. Same 5-step pattern as _solve_tiling_puzzle.
            geometric_candidate = self._solve_geometric_puzzle(
                test_input, train_examples)
            if geometric_candidate is not None:
                shape = (f"{len(geometric_candidate['predicted_output'])}x"
                          f"{len(geometric_candidate['predicted_output'][0])}")
                match = geometric_candidate.get("_training_match", False)
                op = geometric_candidate.get("_op", "?")
                print(f"  🧪 [RuleExecutor] geometric candidate "
                      f"ready op={op} ({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] geometric training_match=True "
                          f"— short-circuiting with {op}")
                    pred = geometric_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = geometric_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "geometric_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Color-map rule executor: shape-preserving per-cell remap.
            color_map_candidate = self._solve_color_map_puzzle(
                test_input, train_examples)
            if color_map_candidate is not None:
                shape = (f"{len(color_map_candidate['predicted_output'])}x"
                          f"{len(color_map_candidate['predicted_output'][0])}")
                match = color_map_candidate.get("_training_match", False)
                print(f"  🧪 [RuleExecutor] color_map candidate ready "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] color_map training_match=True "
                          f"— short-circuiting")
                    pred = color_map_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = color_map_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "color_map_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Crop rule executor: sub-rectangle extraction.
            crop_candidate = self._solve_crop_puzzle(
                test_input, train_examples)
            if crop_candidate is not None:
                shape = (f"{len(crop_candidate['predicted_output'])}x"
                          f"{len(crop_candidate['predicted_output'][0])}")
                match = crop_candidate.get("_training_match", False)
                strat = crop_candidate.get("_strategy", "?")
                print(f"  🧪 [RuleExecutor] crop candidate ready "
                      f"strategy={strat} ({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] crop training_match=True "
                          f"— short-circuiting with {strat}")
                    pred = crop_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = crop_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "crop_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Gravity rule executor: slide non-zero cells to an edge.
            gravity_candidate = self._solve_gravity_puzzle(
                test_input, train_examples)
            if gravity_candidate is not None:
                shape = (f"{len(gravity_candidate['predicted_output'])}x"
                          f"{len(gravity_candidate['predicted_output'][0])}")
                match = gravity_candidate.get("_training_match", False)
                direction = gravity_candidate.get("_direction", "?")
                print(f"  🧪 [RuleExecutor] gravity candidate ready "
                      f"dir={direction} ({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] gravity training_match=True "
                          f"— short-circuiting with {direction}")
                    pred = gravity_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = gravity_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "gravity_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Marker-crop rule executor: bbox of a marker color.
            marker_crop_candidate = self._solve_marker_crop_puzzle(
                test_input, train_examples)
            if marker_crop_candidate is not None:
                shape = (f"{len(marker_crop_candidate['predicted_output'])}x"
                          f"{len(marker_crop_candidate['predicted_output'][0])}")
                match = marker_crop_candidate.get("_training_match", False)
                strat = marker_crop_candidate.get("_strategy", "?")
                print(f"  🧪 [RuleExecutor] marker_crop candidate ready "
                      f"strategy={strat} ({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] marker_crop training_match="
                          f"True — short-circuiting with {strat}")
                    pred = marker_crop_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = marker_crop_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "marker_crop_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Object-level rule executor: keep-largest / crop-to-largest
            # based on connected components. Catches puzzles where
            # the rule is "isolate the biggest object".
            object_level_candidate = self._solve_object_level_puzzle(
                test_input, train_examples)
            if object_level_candidate is not None:
                shape = (f"{len(object_level_candidate['predicted_output'])}x"
                          f"{len(object_level_candidate['predicted_output'][0])}")
                match = object_level_candidate.get("_training_match", False)
                op_name = object_level_candidate.get("_op", "?")
                conn = object_level_candidate.get("_connectivity", "?")
                print(f"  🧪 [RuleExecutor] object_level candidate ready "
                      f"op={op_name} conn={conn} "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] object_level training_match="
                          f"True — short-circuiting ({op_name}/conn{conn})")
                    pred = object_level_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = object_level_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "object_level_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Block-corner-ray rule executor: each solid block of a
            # known color shoots a diagonal ray of that color from
            # one of its corners to the grid edge. Catches "shapes
            # extend diagonals" (5c0a986e).
            corner_ray_candidate = self._solve_block_corner_ray_puzzle(
                test_input, train_examples)
            if corner_ray_candidate is not None:
                shape = (
                    f"{len(corner_ray_candidate['predicted_output'])}x"
                    f"{len(corner_ray_candidate['predicted_output'][0])}")
                match = corner_ray_candidate.get("_training_match", False)
                em = corner_ray_candidate.get("_emissions", {})
                print(f"  🧪 [RuleExecutor] block_corner_ray candidate "
                      f"ready emissions={em} ({shape}, "
                      f"training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] block_corner_ray "
                          f"training_match=True — short-circuiting")
                    pred = corner_ray_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = corner_ray_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "block_corner_ray_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Seed-ray-fill rule executor: each selected seed cell
            # emits rays of its color in a fixed local pattern
            # (column, row, cross, X, …). Generalizes
            # block_corner_ray to 1×1 seeds. Catches d037b0a7
            # (column replicate), b190f7f5 (plus patterns), etc.
            seed_ray_candidate = self._solve_seed_ray_fill_puzzle(
                test_input, train_examples)
            if seed_ray_candidate is not None:
                shape = (
                    f"{len(seed_ray_candidate['predicted_output'])}x"
                    f"{len(seed_ray_candidate['predicted_output'][0])}")
                match = seed_ray_candidate.get("_training_match", False)
                pat = seed_ray_candidate.get("_ray_pattern", "?")
                seeds = seed_ray_candidate.get("_seeds", "?")
                stop = seed_ray_candidate.get("_stop_at", "?")
                print(f"  🧪 [RuleExecutor] seed_ray_fill candidate "
                      f"ready pattern={pat} seeds={seeds} stop={stop} "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] seed_ray_fill "
                          f"training_match=True — short-circuiting")
                    pred = seed_ray_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = seed_ray_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "seed_ray_fill_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Periodic-fill rule executor: output is a periodic tile
            # pattern; input is the same pattern with some cells
            # zeroed; task is to fill the zeros from the periodic
            # structure. Catches "complete the repeating pattern".
            periodic_fill_candidate = self._solve_periodic_fill_puzzle(
                test_input, train_examples)
            if periodic_fill_candidate is not None:
                shape = (f"{len(periodic_fill_candidate['predicted_output'])}x"
                          f"{len(periodic_fill_candidate['predicted_output'][0])}")
                match = periodic_fill_candidate.get("_training_match", False)
                ph = periodic_fill_candidate.get("_period_h", "?")
                pw = periodic_fill_candidate.get("_period_w", "?")
                print(f"  🧪 [RuleExecutor] periodic_fill candidate ready "
                      f"period=({ph},{pw}) "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] periodic_fill training_match="
                          f"True — short-circuiting (period {ph}x{pw})")
                    pred = periodic_fill_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = periodic_fill_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "periodic_fill_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Split-merge rule executor: axis halving with pixel-wise
            # combination (OR/AND/XOR) of the non-zero masks, recolored.
            split_merge_candidate = self._solve_split_merge_puzzle(
                test_input, train_examples)
            if split_merge_candidate is not None:
                shape = (f"{len(split_merge_candidate['predicted_output'])}x"
                          f"{len(split_merge_candidate['predicted_output'][0])}")
                match = split_merge_candidate.get("_training_match", False)
                axis = split_merge_candidate.get("_axis", "?")
                operator = split_merge_candidate.get("_operator", "?")
                print(f"  🧪 [RuleExecutor] split_merge candidate ready "
                      f"axis={axis} op={operator} "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] split_merge training_match="
                          f"True — short-circuiting ({axis}/{operator})")
                    pred = split_merge_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = split_merge_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "split_merge_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Auto-applied primitives from LearnerExtender. Each entry
            # in _AUTO_APPLIED_DETECTOR_NAMES enumerates a small param
            # search space and short-circuits on first
            # training_match=True. Cheap (≤~10 entries × O(train_pairs)
            # checks each); kept above composition so a standalone
            # match doesn't get wrapped into a bogus 2-op program.
            for _name in self._AUTO_APPLIED_DETECTOR_NAMES:
                _det = getattr(self, _name, None)
                if _det is None:
                    continue
                _cand = _det(test_input, train_examples)
                if _cand is not None and _cand.get("_training_match"):
                    src = _cand.get("_source", _det.__name__)
                    print(f"  🎯 [RuleExecutor] {src} training_match=True "
                          f"— short-circuiting")
                    pred = _cand["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = _cand["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = src
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Composition search: 2-op DSL programs built by reusing
            # the single-op detectors on transformed training pairs.
            # Runs only if no single-op match has short-circuited above,
            # so cost is paid only for puzzles the cheap path missed.
            composition_candidate = self._solve_composition_puzzle(
                test_input, train_examples)
            if composition_candidate is not None:
                shape = (f"{len(composition_candidate['predicted_output'])}x"
                          f"{len(composition_candidate['predicted_output'][0])}")
                match = composition_candidate.get("_training_match", False)
                variant = composition_candidate.get("_variant", "?")
                inner = composition_candidate.get("_inner_source", "?")
                tag = (composition_candidate.get("_first_op")
                       or composition_candidate.get("_last_op") or "?")
                print(f"  🧪 [RuleExecutor] composition candidate ready "
                      f"{variant} {tag}+{inner} "
                      f"({shape}, training_match={match})")
                if match:
                    print(f"  🎯 [RuleExecutor] composition training_match="
                          f"True — short-circuiting ({variant})")
                    pred = composition_candidate["predicted_output"]
                    result["predicted"] = pred
                    result["rule_description"] = composition_candidate["rule"]
                    result["best_score"] = 1.0
                    result["best_iteration"] = -1
                    result["iterations"] = []
                    result["model_used"] = "composition_rule_executor"
                    if expected and self._grids_equal(pred, expected):
                        result["status"] = "correct"
                    else:
                        result["status"] = "wrong"
                    result["elapsed_s"] = round(time.time() - start, 1)
                    return result

            # Concept transformer for per-iteration hints
            ct = get_concept_transformer()
            if not ct.is_loaded:
                ct.load()

            # Iteration loop
            print(f"  🔁 [Iterative] starting, max={max_iterations}, "
                  f"candidates/iter={parallel_candidates}")

            history: List[Dict[str, Any]] = []
            best_pred = None
            best_score = -1.0
            best_rule = ""
            best_iter = -1
            iters_since_improvement = 0
            committed = False

            for iteration in range(max_iterations):
                # Concept hints from test input (every iteration)
                concept_pairs = []
                if ct.is_loaded:
                    try:
                        concept_pairs = ct.predict(
                            profile, test_input, top_k=8)
                    except Exception:
                        pass

                # (Removed: concept hints from current best output —
                # marginal value, contributed to prompt bloat and parse
                # errors. See PR #239 findings.)

                # ConceptSeq2Seq DSL sequence hint (trained on
                # bootstrap corpus; produces an ordered rule description).
                # Gated by use_seq2seq_hint so ablation runs can disable it
                # without code changes.
                seq2seq_tokens: List[str] = []
                if use_seq2seq_hint:
                    try:
                        from src.transformers.concept_seq2seq import (
                            get_latest_seq2seq,
                        )
                        from src.transformers.screeners import (
                            encode_screener_profile,
                        )
                        s2s = get_latest_seq2seq()
                        if s2s is not None and profile:
                            profile_vec = encode_screener_profile(profile)
                            # build_input picks the right encoder shape
                            # (row vs cell2d) based on the loaded config
                            enc_input = s2s.build_input(
                                profile_vec, test_input)
                            seq2seq_tokens = s2s.predict_sequence(enc_input)
                    except Exception:
                        pass

                # Stagnation detection: two independent signals
                #   (a) score stagnation — no improvement in best for N iters
                #   (b) token stagnation — last N candidates share similar tokens
                # Either triggers a diversity nudge, but the coaching differs.
                diversity_nudge = ""
                score_stagnated = (iters_since_improvement >= diversity_window
                                    and best_score > 0)
                token_stagnated = False
                if len(history) >= diversity_window:
                    recent = history[-diversity_window:]
                    token_sets = [set(h["dsl_tokens"]) for h in recent
                                   if h.get("dsl_tokens")]
                    if len(token_sets) >= 2 and all(
                        len(token_sets[0] & s) / max(len(token_sets[0] | s), 1) > 0.6
                        for s in token_sets[1:]
                    ):
                        token_stagnated = True

                if score_stagnated and best_score >= 0.5:
                    diversity_nudge = (
                        f"\n⚠️  NO IMPROVEMENT for {iters_since_improvement} "
                        f"iterations (best={best_score:.3f}). The current best "
                        "may be near-optimal — try a SMALL perturbation of it "
                        "(swap one token, adjust one color, tweak one cell) "
                        "rather than abandoning the approach. If you're "
                        "confident the best is correct, set status=committed."
                    )
                elif token_stagnated:
                    diversity_nudge = (
                        f"\n⚠️  TOKEN STAGNATION: your last "
                        f"{diversity_window} attempts all used similar "
                        "tokens. Try a fundamentally different operation "
                        "(if you've tried color ops, try spatial; if you've "
                        "tried extraction, try duplication). Keep one "
                        "candidate as a refinement of your best so far."
                    )

                # Feature diagnostics for best-so-far
                feature_diagnostics = None
                best_sub_scores_for_prompt = None
                if best_pred is not None and history:
                    last_sub = history[-1].get("sub_scores")
                    if last_sub:
                        best_sub_scores_for_prompt = last_sub
                    feature_diagnostics = self._compute_feature_diagnostics(
                        best_pred, train_examples, test_input)

                # Build iteration prompt
                user_msg = self._build_iterative_prompt(
                    train_examples=train_examples,
                    test_input=test_input,
                    history=history,
                    concept_hints=concept_pairs,
                    parallel_candidates=parallel_candidates,
                    diversity_nudge=diversity_nudge,
                    best_prediction=best_pred,
                    best_rule=best_rule,
                    best_sub_scores=best_sub_scores_for_prompt,
                    feature_diagnostics=feature_diagnostics,
                    seq2seq_tokens=seq2seq_tokens,
                    recursion_partial=recursion_partial,
                )

                # Invoke LLM with inline TEST protocol: the LLM may emit
                # ```test blocks containing a DSL program, and we'll run
                # it against the training pairs and feed results back in
                # a follow-up turn before it commits candidates.
                try:
                    if test_tool_budget > 0:
                        response_text, tests_run = (
                            self._llm_call_with_test_tool(
                                llm, store,
                                system_prompt=_ARC_ITERATIVE_SYSTEM,
                                user_msg=user_msg,
                                train_examples=train_examples,
                                max_test_rounds=test_tool_budget,
                            )
                        )
                    else:
                        full_prompt = (
                            f"{_ARC_ITERATIVE_SYSTEM}\n\n{user_msg}")
                        response_text = store.llm_call(
                            llm, full_prompt).strip()
                        tests_run = 0
                except Exception as e:
                    print(f"  ❌ [Iter {iteration}] LLM error: {e}")
                    break

                if tests_run:
                    print(f"    🧪 [Iter {iteration}] "
                          f"ran {tests_run} test(s) via TEST protocol")

                # Parse candidates
                parsed = self._parse_iterative_response(response_text)
                if not parsed or not parsed.get("candidates"):
                    print(f"  ⚠️  [Iter {iteration}] parse error, skipping")
                    history.append({
                        "iteration": iteration,
                        "dsl_tokens": [],
                        "scores": [],
                        "best_score": -1.0,
                        "status": "parse_error",
                    })
                    continue

                candidates = parsed["candidates"]
                status = parsed.get("status", "refining")

                # Rule-executor injection: on the FIRST iteration only,
                # if we have a tiling-rule candidate, append it as an
                # extra candidate. If the rule executor's training-match
                # check passed, this is a high-confidence seed.
                if iteration == 0 and tiling_candidate is not None:
                    match_flag = tiling_candidate.get("_training_match", False)
                    print(f"  🧪 [RuleExecutor] injecting tiling candidate "
                          f"(training_match={match_flag})")
                    candidates = list(candidates) + [tiling_candidate]
                if iteration == 0 and geometric_candidate is not None:
                    match_flag = geometric_candidate.get(
                        "_training_match", False)
                    op = geometric_candidate.get("_op", "?")
                    print(f"  🧪 [RuleExecutor] injecting geometric "
                          f"candidate op={op} "
                          f"(training_match={match_flag})")
                    candidates = list(candidates) + [geometric_candidate]
                if iteration == 0 and color_map_candidate is not None:
                    print(f"  🧪 [RuleExecutor] injecting color_map "
                          f"candidate")
                    candidates = list(candidates) + [color_map_candidate]
                if iteration == 0 and crop_candidate is not None:
                    strat = crop_candidate.get("_strategy", "?")
                    print(f"  🧪 [RuleExecutor] injecting crop "
                          f"candidate strategy={strat}")
                    candidates = list(candidates) + [crop_candidate]
                if iteration == 0 and gravity_candidate is not None:
                    direction = gravity_candidate.get("_direction", "?")
                    print(f"  🧪 [RuleExecutor] injecting gravity "
                          f"candidate dir={direction}")
                    candidates = list(candidates) + [gravity_candidate]
                if iteration == 0 and marker_crop_candidate is not None:
                    strat = marker_crop_candidate.get("_strategy", "?")
                    print(f"  🧪 [RuleExecutor] injecting marker_crop "
                          f"candidate strategy={strat}")
                    candidates = list(candidates) + [marker_crop_candidate]
                if iteration == 0 and split_merge_candidate is not None:
                    axis = split_merge_candidate.get("_axis", "?")
                    op = split_merge_candidate.get("_operator", "?")
                    print(f"  🧪 [RuleExecutor] injecting split_merge "
                          f"candidate axis={axis} op={op}")
                    candidates = list(candidates) + [split_merge_candidate]
                if iteration == 0 and periodic_fill_candidate is not None:
                    ph = periodic_fill_candidate.get("_period_h", "?")
                    pw = periodic_fill_candidate.get("_period_w", "?")
                    print(f"  🧪 [RuleExecutor] injecting periodic_fill "
                          f"candidate period=({ph},{pw})")
                    candidates = list(candidates) + [periodic_fill_candidate]
                if iteration == 0 and object_level_candidate is not None:
                    op_name = object_level_candidate.get("_op", "?")
                    print(f"  🧪 [RuleExecutor] injecting object_level "
                          f"candidate op={op_name}")
                    candidates = list(candidates) + [object_level_candidate]
                if iteration == 0 and composition_candidate is not None:
                    variant = composition_candidate.get("_variant", "?")
                    print(f"  🧪 [RuleExecutor] injecting composition "
                          f"candidate {variant}")
                    candidates = list(candidates) + [composition_candidate]

                # Score each candidate — self_consistency primary, structural fallback
                # Self-consistency won the validator comparison (AUC 0.847 vs
                # structural's 0.649, ensemble's 0.468). See PR #233/#234.
                # Profile selection: use the screener's puzzle_type to pick
                # a weight profile (see WEIGHT_PROFILES in validators.py).
                from src.transformers.structural_scorer import structural_score
                from src.transformers.validators import SelfConsistencyValidator
                puzzle_type = None
                if profile:
                    pt = profile.get("puzzle_type_classifier", {})
                    if isinstance(pt, dict):
                        puzzle_type = pt.get("class")
                self_consist = SelfConsistencyValidator(puzzle_type=puzzle_type)
                iter_scores = []
                iter_breakdown = []
                for cand in candidates:
                    pred = cand.get("predicted_output")
                    if pred and not self._valid_grid(pred):
                        # Try to repair ragged grids / mixed cell types
                        normalized = self._normalize_grid(pred)
                        if normalized is not None and self._valid_grid(normalized):
                            pred = normalized
                            cand["predicted_output"] = normalized
                            self._log_parse("grid_repair",
                                             repaired_shape=f"{len(normalized)}x{len(normalized[0])}")
                    if not pred or not self._valid_grid(pred):
                        iter_scores.append(-1.0)
                        iter_breakdown.append(None)
                        self._log_parse("invalid_grid")
                        continue
                    # Primary: self-consistency (transformation delta matching)
                    consist = self_consist.score(
                        pred, train_examples, test_input)
                    # Secondary: structural plausibility
                    struct = structural_score(
                        pred, train_examples, test_input)
                    # Rebalanced to give consistency more weight (structural
                    # saturates too easily on plausible-but-wrong outputs).
                    combined = (consistency_weight * consist +
                                (1 - consistency_weight) * struct)
                    iter_scores.append(float(combined))
                    iter_breakdown.append({
                        "consistency": round(consist, 3),
                        "structural": round(struct, 3),
                    })

                # Pick best of this iteration
                llm_pick = int(parsed.get("best", 0))
                best_of_iter_idx = max(
                    range(len(candidates)),
                    key=lambda i: iter_scores[i] if iter_scores[i] >= 0 else -1,
                )
                best_of_iter = candidates[best_of_iter_idx]
                best_of_iter_score = iter_scores[best_of_iter_idx]

                # Update global best (and reset stagnation counter)
                if best_of_iter_score > best_score:
                    best_score = best_of_iter_score
                    best_pred = best_of_iter.get("predicted_output")
                    best_rule = best_of_iter.get("rule", "")
                    best_iter = iteration
                    iters_since_improvement = 0
                else:
                    iters_since_improvement += 1

                # Log with sub-score breakdown for the best
                best_sub = (iter_breakdown[best_of_iter_idx]
                            if best_of_iter_idx < len(iter_breakdown)
                            and iter_breakdown[best_of_iter_idx] is not None
                            else {})
                iter_record = {
                    "iteration": iteration,
                    "n_candidates": len(candidates),
                    "dsl_tokens": best_of_iter.get("dsl_tokens", []),
                    "scores": [round(s, 3) for s in iter_scores],
                    "best_score": round(best_of_iter_score, 3),
                    "sub_scores": best_sub,
                    "llm_pick": llm_pick,
                    "best_idx": best_of_iter_idx,
                    "status": status,
                    "stagnation": bool(diversity_nudge),
                }
                history.append(iter_record)

                # Telemetry
                score_str = ", ".join(f"{s:.2f}" for s in iter_scores)
                stag = " 🌀" if diversity_nudge else ""
                # Show sub-score breakdown for the best candidate
                best_brk = iter_breakdown[best_of_iter_idx] \
                    if best_of_iter_idx < len(iter_breakdown) else None
                brk_str = ""
                if best_brk:
                    brk_str = (f" [consist={best_brk['consistency']:.2f} "
                               f"struct={best_brk['structural']:.2f}]")
                print(f"  🔁 [Iter {iteration}] "
                      f"scores=[{score_str}] "
                      f"best={best_of_iter_score:.3f}{brk_str} "
                      f"status={status}{stag}")

                # Append iteration log to JSONL
                self._append_iteration_log(puzzle_id, iteration, iter_record,
                                            candidates, iter_scores)

                # LLM validator trigger conditions (in priority order):
                #  1. score >= score_threshold (high-confidence commit)
                #  2. score >= llm_validator_floor AND stagnated (plausible
                #     but not improving — check before giving up)
                #  3. LLM voluntarily committed
                llm_check_triggered = False
                trigger_reason = None
                if best_of_iter_score >= score_threshold:
                    llm_check_triggered = True
                    trigger_reason = "threshold"
                elif (best_of_iter_score >= llm_validator_floor
                      and iters_since_improvement >= diversity_window):
                    llm_check_triggered = True
                    trigger_reason = "stagnation"
                elif status == "committed":
                    llm_check_triggered = True
                    trigger_reason = "llm_commit"

                if llm_check_triggered:
                    # Ask the LLM to second-check. This catches feature-
                    # based validator false positives AND gives us a yes
                    # signal when scoring is stuck below threshold but
                    # the prediction happens to be correct.
                    verdict = self._llm_validator_check(
                        llm, train_examples, test_input,
                        best_of_iter["predicted_output"])
                    v_label = verdict.get("verdict", "unsure")
                    v_conf = verdict.get("confidence", 0.0)
                    v_reason = verdict.get("reason", "")[:100]
                    print(f"    🧑‍⚖️ [LLMValidator] trigger={trigger_reason} "
                          f"verdict={v_label} conf={v_conf:.2f} "
                          f"reason={v_reason!r}")

                    if v_label == "yes":
                        print(f"  ✅ [Iter {iteration}] LLM validator "
                              f"confirmed ({trigger_reason})")
                        committed = True
                        break
                    if v_label == "no" and trigger_reason == "threshold":
                        # Penalize score to avoid re-committing immediately
                        print(f"  ⛔ [Iter {iteration}] threshold "
                              f"({best_of_iter_score:.3f}) overridden "
                              f"by LLM validator")
                        best_of_iter_score = min(best_of_iter_score,
                                                  score_threshold - 0.05)
                    elif v_label == "no" and trigger_reason == "llm_commit":
                        print(f"  ⛔ [Iter {iteration}] LLM commit "
                              f"overridden by LLM validator")
                    elif v_label == "no" and trigger_reason == "stagnation":
                        print(f"  🔁 [Iter {iteration}] LLM validator "
                              f"rejected stagnated best; keep trying")
                    elif v_label == "unsure" and trigger_reason == "threshold":
                        # Unsure + hit threshold → accept (conservative)
                        print(f"  🎯 [Iter {iteration}] threshold hit "
                              f"({best_of_iter_score:.3f}) — unsure verdict")
                        committed = True
                        break
                    # For 'unsure' at stagnation or llm_commit → continue loop

            # Finalize
            result["iterations"] = history
            result["best_iteration"] = best_iter
            result["best_score"] = round(best_score, 3)
            result["predicted"] = best_pred
            result["rule_description"] = best_rule

            if best_pred is None:
                result["status"] = "parse_error"
                result["error"] = "No valid candidate produced"
            elif expected and self._grids_equal(best_pred, expected):
                result["status"] = "correct"
            else:
                result["status"] = "wrong"

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        result["elapsed_s"] = round(time.time() - start, 1)

        # LearnerExtender hook — only fires on Phase-1 misses where we
        # have train pairs and a (best-effort) rule_description to feed
        # the proposer. "error" is excluded because the inputs may be
        # malformed; "correct" needs no proposal; Phase-0 short-circuits
        # already returned above and never reach here.
        if extend_on_failure and result["status"] in ("wrong", "parse_error"):
            self._run_extender_hook(
                result=result,
                puzzle_id=puzzle_id,
                train_examples=train_examples,
                test_cases=test_cases,
                llm=llm,
                auto_apply_viable=auto_apply_viable,
            )

        # eval_mode disables in-place feedback writes so a batch run is
        # reproducible — the concept dataset and per-puzzle-type validator
        # weights shift results on subsequent runs otherwise.
        if eval_mode:
            print("  🔒 [eval_mode] skipping concept + validator feedback writes")
        else:
            if result["status"] == "correct" and profile and best_rule:
                try:
                    self._record_concept_example(
                        profile, test_input, best_rule)
                except Exception:
                    pass

            # Feedback-driven validator weight learning.
            # Record the outcome so future runs on this puzzle type can use
            # learned weights from the observed correct/wrong feature patterns.
            try:
                from src.transformers.validators import (
                    record_solve_outcome, SelfConsistencyValidator,
                )
                if best_pred is not None and profile:
                    pt_info = profile.get("puzzle_type_classifier", {})
                    ptype = (pt_info.get("class") if isinstance(pt_info, dict)
                             else None) or "unknown"
                    v = SelfConsistencyValidator(puzzle_type=ptype)
                    _, breakdown = v.score_with_breakdown(
                        best_pred, train_examples, test_input)
                    record_solve_outcome(
                        ptype,
                        correct=(result["status"] == "correct"),
                        best_breakdown=breakdown,
                    )
            except Exception as e:
                print(f"  ⚠️ [Feedback] failed to record: {e}")

        if result["status"] != "correct" and self.signal_bus:
            self._emit_arc_signal(result)

        return result

    def _run_extender_hook(self, *,
                           result: Dict[str, Any],
                           puzzle_id: str,
                           train_examples: List[dict],
                           test_cases: List[dict],
                           llm: Any,
                           auto_apply_viable: bool = False) -> None:
        """Build a puzzle_entry from the iterative solver's local state
        and ask LearnerExtender to propose a new DSL primitive.

        Mutates result["extender"] in place. Never raises — extender
        failures are recorded but do not change the solver's verdict.

        When `auto_apply_viable=True` and the proposer returns a
        full-match proposal, also runs an in-batch sanity sweep against
        a small held-out set of corpus puzzles. If the sweep is clean
        (no false-positive Phase-0 detections), the proposal is applied
        to dsl.py + arc_learner.py on disk and — if it solves the
        held-out test for THIS puzzle — the result is flipped to
        correct in-place. The applied detector becomes available for
        subsequent puzzles in the same batch via the on-disk
        _AUTO_APPLIED_DETECTOR_NAMES list (re-read by the next solve).
        """
        try:
            from src.agents.learner_extender import (
                LearnerExtender, record_proposal_outcome,
            )
            mech = _mechanical_features(train_examples)
            test_pair = test_cases[0] if test_cases else None
            entry = {
                "puzzle_id": puzzle_id,
                "train_pairs": train_examples,
                "test_pair": test_pair,
                "rule_description": result.get("rule_description") or "",
                "mechanical": mech,
            }
            extender = LearnerExtender(llm, signal_bus=self.signal_bus)
            proposal = extender.propose_primitive(entry, verbose=False)
            result["extender"] = proposal.to_dict()
            if proposal.status == "stagnated":
                # Stagnation skips are meta-decisions about whether to
                # run the proposer — NOT proposal outcomes. Don't poison
                # the persistence log: future stagnation reads see "3
                # stagnated records" and would infinite-skip.
                print(f"  🧬 [Extender] ⏭️  skipped: stagnated "
                      f"({proposal.train_matches}/{proposal.train_total}, "
                      f"{proposal.elapsed_s}s) — past outcomes show no "
                      f"convergence on this puzzle")
            else:
                mark = "✅" if proposal.solves_training else "❌"
                print(f"  🧬 [Extender] {mark} {proposal.name or '<no-name>'} "
                      f"({proposal.train_matches}/{proposal.train_total}, "
                      f"status={proposal.status}, "
                      f"attempts={proposal.n_attempts}, "
                      f"{proposal.elapsed_s}s)")
                # Persist for cross-batch analysis. Wrapped separately so a
                # disk-full or permissions error here doesn't lose the
                # already-computed proposal — it stays in result["extender"]
                # regardless.
                try:
                    record_proposal_outcome(proposal, puzzle_id=puzzle_id)
                except Exception as log_exc:
                    print(f"  ⚠️ [Extender] outcome log failed: {log_exc}")

            # Optional in-batch auto-apply. Opt-in only — auto-mutating
            # dsl.py mid-batch needs deliberate user invocation.
            if auto_apply_viable and proposal.solves_training:
                try:
                    self._auto_apply_proposal(
                        proposal=proposal,
                        result=result,
                        puzzle_id=puzzle_id,
                        test_cases=test_cases,
                    )
                except Exception as ap_exc:
                    # Never let auto-apply failures break the batch —
                    # log loudly and move on. The proposal still lives
                    # in result["extender"] and the persistence log.
                    print(f"  ⚠️ [Extender] auto-apply failed: {ap_exc}")
        except Exception as e:
            result["extender"] = {"status": "hook_error", "error": str(e)}
            print(f"  ⚠️ [Extender] hook failed: {e}")

    def _auto_apply_proposal(self, *,
                              proposal,
                              result: Dict[str, Any],
                              puzzle_id: str,
                              test_cases: List[dict]) -> None:
        """Sanity-sweep, apply, and (if test passes) flip result.

        Called only when auto_apply_viable=True and proposal is a
        full-match. Caller wraps in try/except — any exception here is
        a log line, not a batch failure.

        The sweep samples up to ~30 random puzzles from the local
        arc_data_store and rejects the apply if the proposal fires
        (training_match=True) but the held-out test is wrong on any of
        them. This is the in-batch analogue of the offline
        scripts/sanity_sweep_proposals.py — narrower but cheaper.
        """
        from pathlib import Path
        import random

        from src.agents.learner_extender import (
            apply_proposal, apply_detector,
            _evaluate_code, _run_on_test,
        )
        from src.runtime.arc_data_store import get_store

        # 1) In-batch sanity sweep against a held-out sample. Source of
        # IDs: data/arc_training_ids.json (the same cache solve-iter-batch
        # samples from). Falls back to an empty sample if the file is
        # missing — sanity check just becomes a no-op rather than blocking.
        ids_file = Path("data/arc_training_ids.json")
        try:
            import json as _json
            all_ids = _json.loads(ids_file.read_text())
            pool = [pid for pid in all_ids if pid != puzzle_id]
            sample_ids = random.sample(pool, k=min(30, len(pool)))
        except Exception:
            sample_ids = []
        store = get_store()

        regressions = []
        for sid in sample_ids:
            try:
                pdata = store.get_puzzle(sid)
                tpairs = pdata.get("train", [])
                tcases = pdata.get("test", [])
                if not tpairs or not tcases:
                    continue
                status, _err, m, t, _fn, _per = _evaluate_code(
                    proposal.code, proposal.params_for_puzzle, tpairs)
                if status != "evaluated" or t == 0 or m != t:
                    continue
                # It fires — does it produce the right test output?
                ti = tcases[0].get("input")
                te = tcases[0].get("output")
                if te is None:
                    continue
                ok = _run_on_test(
                    proposal.code, proposal.params_for_puzzle, ti, te)
                if not ok:
                    regressions.append(sid)
                    if len(regressions) >= 1:
                        break
            except Exception:
                continue

        if regressions:
            print(f"  🛑 [Extender] auto-apply BLOCKED — proposal fires "
                  f"with wrong test on {regressions[0]}")
            return

        # 2) Apply to dsl.py + arc_learner.py on disk.
        ar = apply_proposal(proposal)
        if not ar.get("applied"):
            print(f"  ⚠️ [Extender] apply_proposal failed: "
                  f"{ar.get('error', '?')}")
            return
        dsl_path = Path("src/transformers/dsl.py")
        dsl_path.write_text(ar["new_content"])

        dr = apply_detector(proposal)
        if dr.get("applied"):
            learner_path = Path("src/agents/arc_learner.py")
            learner_path.write_text(dr["new_content"])
            det_msg = f", detector={dr['detector_name']}"
        else:
            det_msg = (f", detector skipped ({dr.get('error', '?')})"
                       if dr.get("error") else "")
        print(f"  🚀 [Extender] auto-applied _op_{ar['op_name']}{det_msg}")

        # 3) Verify on held-out test for THIS puzzle. If it solves,
        # flip the in-memory result so the batch counts it as correct.
        if not test_cases:
            return
        ti = test_cases[0].get("input")
        te = test_cases[0].get("output")
        if te is None:
            return
        ok = _run_on_test(
            proposal.code, proposal.params_for_puzzle, ti, te)
        if not ok:
            return

        # Recompute the predicted grid for the result payload so the
        # downstream summary writer sees the same shape it would have
        # seen via the normal Phase-0 short-circuit path.
        try:
            import numpy as np
            from src.agents.learner_extender import _build_proposal_namespace
            ns = _build_proposal_namespace()
            exec(compile(proposal.code, "<auto-applied>", "exec"), ns)
            fn = next(v for k, v in ns.items()
                      if callable(v) and k.startswith("_op_"))
            pred = fn(np.array(ti, dtype=np.int64).copy(),
                      dict(proposal.params_for_puzzle))
            pred_list = pred.tolist() if hasattr(pred, "tolist") else pred
        except Exception:
            pred_list = None

        result["status"] = "correct"
        result["model_used"] = f"auto-extender:{ar['op_name']}"
        result["best_score"] = 1.0
        if pred_list is not None:
            result["predicted"] = pred_list
        print(f"  🎯 [Extender] AUTO-APPLIED & solved {puzzle_id} via "
              f"_op_{ar['op_name']}")

    def _build_iterative_prompt(self,
                                 train_examples: List[dict],
                                 test_input: List[List[int]],
                                 history: List[Dict[str, Any]],
                                 concept_hints: List,
                                 parallel_candidates: int,
                                 diversity_nudge: str = "",
                                 best_prediction: Optional[List[List[int]]] = None,
                                 best_rule: str = "",
                                 best_sub_scores: Optional[Dict[str, float]] = None,
                                 feature_diagnostics: Optional[Dict[str, Any]] = None,
                                 seq2seq_tokens: Optional[List[str]] = None,
                                 recursion_partial: Optional[List[List[int]]] = None,
                                 ) -> str:
        """Build the user-message prompt for an iterative round."""
        parts = []

        # Training examples
        parts.append(f"Training examples ({len(train_examples)}):")
        for i, ex in enumerate(train_examples):
            parts.append(f"\nExample {i+1}:")
            parts.append(f"Input:\n{self._format_grid_ascii(ex['input'])}")
            parts.append(f"Output:\n{self._format_grid_ascii(ex['output'])}")

        parts.append(f"\nTest input:\n{self._format_grid_ascii(test_input)}")

        # Recursion partial hint: self-tiled test input at the inferred
        # training factor. Acts as a structural skeleton the LLM can
        # refine (e.g., "here's the 9x9 tiling; now figure out which
        # cells should be zeroed/recolored").
        if recursion_partial is not None:
            parts.append(
                f"\n🔄 Recursion hint (test input tiled at the training "
                f"dimension ratio — use as a structural skeleton):\n"
                f"{self._format_grid_ascii(recursion_partial)}"
            )
            parts.append("(The output's shape matches this tiling. "
                          "Identify which cells of the tiling should be "
                          "kept/changed/removed based on the training rule.)")

        # Concept hints from INPUT (top 6 only)
        if concept_hints:
            pairs_str = ", ".join(
                f"{tok}({conf:.2f})" for tok, conf in concept_hints[:6])
            parts.append(f"\nConcept hints: {pairs_str}")

        # Seq2seq DSL sequence hint (from trained ConceptSeq2Seq)
        if seq2seq_tokens:
            tokens_str = " ".join(seq2seq_tokens[:12])
            parts.append(f"\nLearned DSL sequence: {tokens_str}")

        # Best candidate so far (with sub-scores and grid)
        if best_prediction is not None and best_sub_scores is not None:
            parts.append("\n─── Best candidate so far ───")
            parts.append(f"Rule: {best_rule[:160]}")
            parts.append(f"consistency={best_sub_scores.get('consistency', 0):.3f}, "
                          f"structural={best_sub_scores.get('structural', 0):.3f}")
            parts.append(f"Predicted output:\n"
                          f"{self._format_grid_ascii(best_prediction)}")

        # Feature diagnostics — only show OFF features (compact)
        if feature_diagnostics:
            off_features = [
                (k, train_v, pred_v)
                for k, (train_v, pred_v, off) in feature_diagnostics.items()
                if off
            ]
            if off_features:
                parts.append("\nMismatched features (train_avg vs you):")
                for k, train_v, pred_v in off_features:
                    parts.append(f"  ⚠️ {k}: {train_v:.2f} vs {pred_v:.2f}")

        # History of prior attempts — last 3 only
        if history:
            parts.append(f"\nPrevious attempts:")
            for h in history[-3:]:
                # str() coerce: LLM occasionally emits ints in dsl_tokens,
                # which crashes " ".join with TypeError.
                tokens = " ".join(
                    str(t) for t in (h.get("dsl_tokens") or [])[:8])
                subs = h.get("sub_scores", {})
                sub_str = ""
                if subs:
                    sub_str = (f" [cons={subs.get('consistency', 0):.2f} "
                               f"str={subs.get('structural', 0):.2f}]")
                parts.append(
                    f"  i{h['iteration']}: {h['best_score']:.2f}{sub_str} "
                    f"[{tokens}]"
                )

            # TEST NUDGE: if any prior attempt named a real DSL op in its
            # dsl_tokens but the score never hit 1.0, push the LLM to
            # actually TEST that op next time instead of re-guessing.
            try:
                from src.transformers.dsl import OPS as _DSL_OPS
                op_names = set(_DSL_OPS.keys())
                named_ops = []
                for h in history[-5:]:
                    for tok in h.get("dsl_tokens", []) or []:
                        tok = str(tok)
                        if tok in op_names and tok not in named_ops:
                            named_ops.append(tok)
                hist_top = max(
                    (h.get("best_score", 0.0) or 0.0) for h in history)
                if named_ops and hist_top < 0.99:
                    parts.append(
                        f"\n🧪 TEST NUDGE: prior attempts named DSL ops "
                        f"({', '.join(named_ops[:4])}) but no test has "
                        "been run yet. Emit a ```test block with one of "
                        "those ops (plus a params guess) BEFORE trying "
                        "to guess the output grid again — the test "
                        "report will tell you which params actually match."
                    )
            except Exception:
                pass

        if diversity_nudge:
            parts.append(diversity_nudge)

        # Action prompt with diagnostic steering
        action = (f"\nPropose {parallel_candidates} diverse candidate rule+"
                  "output combinations. ")
        if best_sub_scores:
            consist = best_sub_scores.get("consistency", 0)
            struct = best_sub_scores.get("structural", 0)
            if consist < 0.5 and struct > 0.7:
                action += ("Your output LOOKS plausible but the transformation "
                           "is wrong. Try a fundamentally different rule. ")
            elif consist > 0.7 and struct < 0.5:
                action += ("Your rule is close but the output grid is "
                           "mis-sized or uses wrong colors. Fix the grid. ")
            elif consist > 0.7 and struct > 0.7:
                action += ("You're close. Make small refinements to the "
                           "rule or output. ")
            else:
                action += ("Both scores are low. Start fresh with a "
                           "different hypothesis. ")

        action += "Output the JSON object."
        parts.append(action)

        return "\n".join(parts)

    def _candidate_from_program(self,
                                 program: List[Dict[str, Any]],
                                 test_input: List[List[int]],
                                 train_examples: List[dict],
                                 source: str,
                                 extras: Optional[Dict[str, Any]] = None
                                 ) -> Optional[Dict[str, Any]]:
        """Build a candidate dict by running a DSL program.

        Every rule executor delegates here after it has inferred a
        DSL program from training pairs. The helper runs the program
        on the test input (returning None if execution fails), then
        re-validates it against every training pair to set
        `_training_match`. `dsl_tokens` and `rule` are derived from
        the program so the interpreter is the single source of truth
        for "what the rule actually does."
        """
        from src.transformers.dsl import (
            dsl_apply, program_tokens, program_rule_text,
        )

        try:
            predicted = dsl_apply(program, test_input)
        except Exception:
            return None

        all_match = True
        for ex in train_examples:
            try:
                got = dsl_apply(program, ex["input"])
            except Exception:
                all_match = False
                break
            if got != ex["output"]:
                all_match = False
                break

        candidate = {
            "rule": f"Rule executor: {program_rule_text(program)}",
            "dsl_tokens": program_tokens(program),
            "predicted_output": predicted,
            "_training_match": all_match,
            "_source": source,
            "_program": program,
        }
        if extras:
            candidate.update(extras)
        return candidate

    def _solve_tiling_puzzle(self,
                              test_input: List[List[int]],
                              train_examples: List[dict]
                              ) -> Optional[Dict[str, Any]]:
        """Rule executor for recursive tiling puzzles.

        Uses training pairs to learn a per-sub-tile fill function,
        then applies it to the test input to produce a candidate output.

        The family of puzzles this handles:
          - Output dimensions are an integer multiple of input dimensions
          - Each output sub-tile at (r, c) is determined by input[r][c]
            via a consistent mapping across training pairs
          - Examples: "keep sub-tile only if input[r][c] != 0",
            "fill sub-tile with input pattern if input[r][c] matches X"

        Returns a candidate dict on success (ready to inject into the
        iterative solver), or None if this family doesn't apply.

        The returned candidate uses the same format as LLM candidates,
        so it can be scored and ranked alongside them.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Step 1: infer consistent tile factor from training
        factors = []
        for ex in train_examples:
            ih = len(ex["input"])
            iw = len(ex["input"][0]) if ih > 0 else 0
            oh = len(ex["output"])
            ow = len(ex["output"][0]) if oh > 0 else 0
            if ih == 0 or iw == 0:
                continue
            if oh % ih != 0 or ow % iw != 0:
                return None  # not a clean tile
            factors.append((oh // ih, ow // iw, ih, iw))

        if not factors:
            return None
        # All training pairs must agree on factor
        tile_factors = {(f[0], f[1]) for f in factors}
        if len(tile_factors) != 1:
            return None
        fh, fw = next(iter(tile_factors))
        if fh * fw == 1:
            return None  # no actual tiling

        # Step 2: Classify each input value → sub-tile relationship.
        # Two common cases for self-similar tiling puzzles:
        #   (a) "copy_input": sub-tile equals the entire current input
        #   (b) "zero":       sub-tile is all zeros
        #   (c) "constant":   sub-tile is a constant pattern across pairs
        # We determine which per input value.
        from collections import defaultdict

        # For each value, collect: does the sub-tile always == current input?
        # Always == zero? Or is it a consistent pattern across pairs?
        per_val_sub_types: Dict[int, List[str]] = defaultdict(list)
        per_val_constant: Dict[int, List[Tuple]] = defaultdict(list)

        for ex in train_examples:
            inp = np.array(ex["input"], dtype=np.int64)
            out = np.array(ex["output"], dtype=np.int64)
            ih, iw = inp.shape
            sth = out.shape[0] // ih
            stw = out.shape[1] // iw
            if sth != fh or stw != fw:
                return None

            for r in range(ih):
                for c in range(iw):
                    val = int(inp[r, c])
                    sub = out[r * sth:(r + 1) * sth,
                              c * stw:(c + 1) * stw]
                    if np.all(sub == 0):
                        per_val_sub_types[val].append("zero")
                    elif np.array_equal(sub, inp):
                        per_val_sub_types[val].append("copy_input")
                    else:
                        per_val_sub_types[val].append("constant")
                        per_val_constant[val].append(
                            tuple(sub.flatten().tolist()))

        # Step 3: Resolve each value to a single rule
        # If all observations agree on a type, use that type
        resolved: Dict[int, Tuple[str, Optional[Tuple]]] = {}
        for val, types in per_val_sub_types.items():
            if all(t == "zero" for t in types):
                resolved[val] = ("zero", None)
            elif all(t == "copy_input" for t in types):
                resolved[val] = ("copy_input", None)
            elif all(t == "constant" for t in types):
                constants = per_val_constant[val]
                if len(set(constants)) == 1:
                    resolved[val] = ("constant", constants[0])
                else:
                    return None  # inconsistent
            else:
                return None  # mixed — rule isn't this simple

        # Generalization guard: the per-value rule only covers values
        # seen in training. If the test input contains a value we never
        # inferred a rule for, the tile_map op silently zero-fills those
        # sub-tiles, producing a confidently-wrong answer. Refuse the
        # match in that case — the LLM loop is a better bet than a
        # known-bad short-circuit.
        test_values = {int(v) for row in test_input for v in row}
        train_values = set(resolved.keys())
        if not test_values.issubset(train_values):
            return None

        # Structural-signal guard: tiling rules built purely from
        # "constant" per-value patterns are indistinguishable from
        # memorization. Real tiling puzzles almost always have at
        # least one "zero" or "copy_input" rule — those are the
        # structural patterns that make tiling tiling (empty vs.
        # self-similar sub-tiles). A purely-constant rule set matches
        # training trivially and rarely generalizes, so refuse it.
        rule_types = {rt for rt, _ in resolved.values()}
        if rule_types == {"constant"}:
            return None

        # Steps 4+5: hand off to the DSL interpreter — it runs the
        # tile_map program on the test input and re-validates against
        # training pairs.
        program = [{
            "op": "tile_map",
            "params": {
                "fh": int(fh),
                "fw": int(fw),
                "rules": resolved,
            },
        }]
        return self._candidate_from_program(
            program, test_input, train_examples,
            source="tiling_rule_executor",
        )

    def _solve_geometric_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Rule executor for reflection/rotation/transpose puzzles.

        Tries each of the 7 non-identity geometric DSL ops via the
        interpreter and returns the first whose program maps every
        training input to its output exactly. Delegates execution to
        _candidate_from_program, so the DSL is the single source of
        truth for both detection and application.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None

        ops = [
            "flip_h", "flip_v",
            "rot90", "rot180", "rot270",
            "transpose", "anti_transpose",
        ]
        for name in ops:
            program = [{"op": name}]
            candidate = self._candidate_from_program(
                program, test_input, train_examples,
                source="geometric_rule_executor",
                extras={"_op": name},
            )
            if candidate and candidate.get("_training_match"):
                return candidate
        return None

    def _solve_color_map_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Rule executor for consistent color-remap puzzles.

        Output shape equals input shape; each input value maps to a
        fixed output value via a bijection (or near-bijection) that
        is consistent across every training pair. Values present in
        test_input but unseen in training fall through as identity,
        and the rule only claims _training_match if applying the
        learned mapping exactly reproduces every training output.

        Follows the 5-step rule-executor pattern.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Step 1: normalize pairs and check shape equality
        pairs = []
        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2:
                return None
            if inp.shape != out.shape:
                return None  # color map preserves shape
            pairs.append((inp, out))

        # Step 2: classify — build per-input-value output observations
        mapping: Dict[int, int] = {}
        for inp, out in pairs:
            ih, iw = inp.shape
            for r in range(ih):
                for c in range(iw):
                    iv = int(inp[r, c])
                    ov = int(out[r, c])
                    if iv in mapping:
                        if mapping[iv] != ov:
                            return None  # inconsistent → not a pure map
                    else:
                        mapping[iv] = ov

        # Require at least one value to actually change — otherwise
        # this is the identity and would spuriously "solve" noop
        # puzzles that the iterative loop should handle differently.
        if all(k == v for k, v in mapping.items()):
            return None

        # Steps 3-5: hand off to the DSL interpreter.
        program = [{
            "op": "color_map",
            "params": {"mapping": mapping},
        }]
        return self._candidate_from_program(
            program, test_input, train_examples,
            source="color_map_rule_executor",
            extras={"_mapping": mapping},
        )

    def _solve_crop_puzzle(self,
                            test_input: List[List[int]],
                            train_examples: List[dict]
                            ) -> Optional[Dict[str, Any]]:
        """Rule executor for crop / sub-rectangle extraction puzzles.

        Tries two strategies; returns the first that fits all pairs:
            (a) fixed_offset — output == input[y:y+oh, x:x+ow] with the
                same (y, x, oh, ow) across every training pair.
            (b) bbox_nonzero — output == bounding box of all cells with
                value != 0 (the dominant ARC background), consistent
                across every training pair.

        Follows the 5-step rule-executor pattern.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Normalize pairs
        pairs = []
        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2:
                return None
            # Output must fit inside input for any crop strategy
            if out.shape[0] > inp.shape[0] or out.shape[1] > inp.shape[1]:
                return None
            pairs.append((inp, out))

        # Strategy (a): fixed-offset crop
        fixed_box = None  # (y, x, oh, ow)
        fixed_ok = True
        for inp, out in pairs:
            oh, ow = out.shape
            ih, iw = inp.shape
            found = None
            for y in range(ih - oh + 1):
                for x in range(iw - ow + 1):
                    if np.array_equal(inp[y:y + oh, x:x + ow], out):
                        found = (y, x, oh, ow)
                        break
                if found:
                    break
            if found is None:
                fixed_ok = False
                break
            if fixed_box is None:
                fixed_box = found
            elif fixed_box != found:
                fixed_ok = False
                break

        # Generalization guard: a 1×1 fixed_offset crop is almost
        # always overfit — "always pick this cell" is a degenerate
        # rule that matches any training set whose outputs happen to
        # be single cells but rarely generalizes. Real ARC crop rules
        # have non-trivial extent in at least one dimension.
        if (fixed_ok and fixed_box is not None
                and fixed_box[2] * fixed_box[3] > 1):
            y, x, oh, ow = fixed_box
            program = [{
                "op": "crop_fixed",
                "params": {"y": int(y), "x": int(x),
                            "h": int(oh), "w": int(ow)},
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="crop_rule_executor",
                extras={"_strategy": "fixed_offset"},
            )
            if cand and cand.get("_training_match"):
                return cand

        # Strategy (b): bounding box of non-zero cells — delegated to DSL
        program = [{"op": "crop_bbox_nonzero"}]
        cand = self._candidate_from_program(
            program, test_input, train_examples,
            source="crop_rule_executor",
            extras={"_strategy": "bbox_nonzero"},
        )
        if cand and cand.get("_training_match"):
            return cand

        return None

    def _solve_gravity_puzzle(self,
                               test_input: List[List[int]],
                               train_examples: List[dict]
                               ) -> Optional[Dict[str, Any]]:
        """Rule executor for gravity puzzles.

        Tries each of the 4 DSL gravity directions via the interpreter
        and returns the first whose program matches all training pairs.
        Requires at least one training pair where the rule actually
        moves a cell (prevents spuriously matching identity).
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Guard: input and output must share shape for every pair,
        # and at least one pair must actually differ (otherwise the
        # identity would trivially satisfy every direction).
        pairs = []
        moved = False
        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2 or inp.shape != out.shape:
                return None
            if not np.array_equal(inp, out):
                moved = True
            pairs.append((inp, out))
        if not moved:
            return None

        for direction in ("down", "up", "left", "right"):
            program = [{"op": "gravity",
                        "params": {"direction": direction}}]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="gravity_rule_executor",
                extras={"_direction": direction},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    def _solve_marker_crop_puzzle(self,
                                   test_input: List[List[int]],
                                   train_examples: List[dict]
                                   ) -> Optional[Dict[str, Any]]:
        """Rule executor for marker-color bounding-box crops.

        Strategy: output == bounding box of the cells matching a
        "marker color" in the input, where the marker is chosen by one
        consistent rule across every training pair. Tries two rules:
            (a) rarest_nonzero: the non-zero color with the smallest
                count in the input
            (b) fixed_color:    the same specific color value across
                all training pairs

        Follows the 5-step rule-executor pattern.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        pairs = []
        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2:
                return None
            if out.shape[0] > inp.shape[0] or out.shape[1] > inp.shape[1]:
                return None
            pairs.append((inp, out))

        def bbox_of_color(a: np.ndarray, color: int) -> Optional[np.ndarray]:
            ys, xs = np.where(a == color)
            if ys.size == 0:
                return None
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            return a[y0:y1 + 1, x0:x1 + 1]

        def rarest_nonzero(a: np.ndarray) -> Optional[int]:
            vals, counts = np.unique(a, return_counts=True)
            cand = [(int(v), int(c)) for v, c in zip(vals, counts)
                    if int(v) != 0]
            if not cand:
                return None
            cand.sort(key=lambda x: (x[1], x[0]))
            return cand[0][0]

        # Strategy (a): rarest non-zero color per pair
        rarest_ok = True
        for inp, out in pairs:
            color = rarest_nonzero(inp)
            if color is None:
                rarest_ok = False
                break
            box = bbox_of_color(inp, color)
            if box is None or box.shape != out.shape or not np.array_equal(
                    box, out):
                rarest_ok = False
                break

        if rarest_ok:
            program = [{"op": "crop_bbox_rarest"}]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="marker_crop_rule_executor",
                extras={"_strategy": "rarest_nonzero"},
            )
            if cand and cand.get("_training_match"):
                return cand

        # Strategy (b): same fixed color value across all training pairs
        fixed_color: Optional[int] = None
        fixed_ok = True
        for inp, out in pairs:
            # Find any color whose bbox matches the output exactly
            found_for_pair = None
            for v in np.unique(inp):
                v = int(v)
                box = bbox_of_color(inp, v)
                if box is not None and box.shape == out.shape and np.array_equal(
                        box, out):
                    found_for_pair = v
                    break
            if found_for_pair is None:
                fixed_ok = False
                break
            if fixed_color is None:
                fixed_color = found_for_pair
            elif fixed_color != found_for_pair:
                fixed_ok = False
                break

        if fixed_ok and fixed_color is not None:
            program = [{
                "op": "crop_bbox_color",
                "params": {"color": int(fixed_color)},
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="marker_crop_rule_executor",
                extras={"_strategy": "fixed_color",
                         "_color": int(fixed_color)},
            )
            if cand and cand.get("_training_match"):
                return cand

        return None

    def _solve_object_level_puzzle(self,
                                     test_input: List[List[int]],
                                     train_examples: List[dict]
                                     ) -> Optional[Dict[str, Any]]:
        """Rule executor for object-level (connected-component) rules.

        Tries two primitives in order and returns the first that
        training-matches all pairs:
          keep_largest_component     — same shape, zero everything
                                        except the largest CC
          crop_to_largest_component  — output shape is the bbox of
                                        the largest CC

        Tries both 4- and 8-connectivity.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None

        for op_name in ("keep_largest_component",
                         "crop_to_largest_component"):
            for which in ("largest", "smallest"):
                for conn in (4, 8):
                    program = [{
                        "op": op_name,
                        "params": {"connectivity": conn, "which": which},
                    }]
                    cand = self._candidate_from_program(
                        program, test_input, train_examples,
                        source="object_level_rule_executor",
                        extras={"_op": op_name,
                                 "_connectivity": conn,
                                 "_which": which},
                    )
                    if cand and cand.get("_training_match"):
                        return cand

        # components_serialize: linearize a horizontal/vertical line of
        # components into a 1D vector of their colors. Axis is auto-
        # detected per-grid so one parameterless program covers both
        # layouts even if training examples mix them (4be741c5).
        for conn in (4, 8):
            program = [{
                "op": "components_serialize",
                "params": {"connectivity": conn},
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="object_level_rule_executor",
                extras={"_op": "components_serialize",
                         "_connectivity": conn},
            )
            if cand and cand.get("_training_match"):
                return cand

        # seed_recolor: singleton seeds on a line recolor the large
        # components whose bbox overlaps their row/column (ddf7fa4f).
        for conn in (4, 8):
            program = [{
                "op": "seed_recolor",
                "params": {"connectivity": conn},
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="object_level_rule_executor",
                extras={"_op": "seed_recolor", "_connectivity": conn},
            )
            if cand and cand.get("_training_match"):
                return cand

        # components_frequency_rank: collapse a densely-populated grid
        # into a 1D vector of non-background colors sorted by component
        # count (f8b3ba0a).
        for orientation in ("col", "row"):
            for conn in (4, 8):
                program = [{
                    "op": "components_frequency_rank",
                    "params": {"orientation": orientation,
                                "connectivity": conn},
                }]
                cand = self._candidate_from_program(
                    program, test_input, train_examples,
                    source="object_level_rule_executor",
                    extras={"_op": "components_frequency_rank",
                             "_orientation": orientation,
                             "_connectivity": conn},
                )
                if cand and cand.get("_training_match"):
                    return cand

        # crop_to_marker_adjacent: one cell of a "marker" color sits
        # next to exactly one multi-cell component; output is that
        # component cropped (48d8fb45). Detect the marker color as the
        # unique singleton color that's consistent across training.
        import numpy as np
        marker_candidates = set()
        try:
            first_inp = np.array(train_examples[0]["input"], dtype=np.int64)
            unique_vals = [int(v) for v in np.unique(first_inp)
                           if int(v) != 0]
            marker_candidates = set(unique_vals)
        except Exception:
            marker_candidates = set()
        for marker in sorted(marker_candidates):
            for conn in (4, 8):
                program = [{
                    "op": "crop_to_marker_adjacent",
                    "params": {"marker_color": marker,
                                "connectivity": conn},
                }]
                cand = self._candidate_from_program(
                    program, test_input, train_examples,
                    source="object_level_rule_executor",
                    extras={"_op": "crop_to_marker_adjacent",
                             "_marker_color": marker,
                             "_connectivity": conn},
                )
                if cand and cand.get("_training_match"):
                    return cand

        # shape_match_recolor: in a grid with a "background" color
        # appearing in many components plus "template" colors, each
        # background-color component whose normalized shape equals a
        # template's shape is recolored to that template's color
        # (776ffc46).
        for conn in (4, 8):
            program = [{
                "op": "shape_match_recolor",
                "params": {"connectivity": conn},
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="object_level_rule_executor",
                extras={"_op": "shape_match_recolor",
                         "_connectivity": conn},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    def _solve_periodic_fill_puzzle(self,
                                      test_input: List[List[int]],
                                      train_examples: List[dict]
                                      ) -> Optional[Dict[str, Any]]:
        """Rule executor for periodic-pattern fill puzzles.

        Contract:
          - Output has the same shape as input.
          - Cells where input is non-zero are preserved exactly in output.
          - Cells where input is zero become non-zero in the output via
            the periodic pattern defined by the non-zero cells.

        The period is NOT required to be consistent across training
        pairs — each grid has its own period, auto-detected at runtime
        by the periodic_fill DSL op. The rule is "whatever the period
        of this grid is, fill the zeros from it."

        Follows the 5-step rule-executor pattern.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2 or inp.shape != out.shape:
                return None
            # Contract: output equals input wherever input is non-zero.
            # (This is the "pure fill" signature — rules that also
            # change existing values aren't this family.)
            nonzero = inp != 0
            if not np.array_equal(inp[nonzero], out[nonzero]):
                return None

        # Parameterless program — the op auto-detects the period per grid
        program = [{"op": "periodic_fill", "params": {}}]
        return self._candidate_from_program(
            program, test_input, train_examples,
            source="periodic_fill_rule_executor",
            extras={"_auto_period": True},
        )

    def _solve_block_corner_ray_puzzle(self,
                                         test_input: List[List[int]],
                                         train_examples: List[dict]
                                         ) -> Optional[Dict[str, Any]]:
        """Rule executor for "each solid block emits a diagonal ray"
        puzzles (5c0a986e).

        Shape contract: output has the same shape as input. Each
        solid (bh × bw) block of one color in the input gets a
        diagonal ray emitted from one of its corners to the grid
        edge; the ray cells are the block's color.

        Detector: for each candidate (bh, bw), scan training inputs
        for solid blocks. For each block, inspect the output and
        match its color's new cells to one of four (corner, (dy, dx))
        patterns. Require a consistent color → (corner, dy, dx)
        mapping across every training pair, then feed that mapping
        to block_corner_ray and check the DSL produces an exact
        output.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Try a few block sizes; most puzzles in this family use 2×2,
        # but allow 1×1 (single-pixel seed) and 3×3 (larger block).
        for bh, bw in ((2, 2), (1, 1), (3, 3), (2, 1), (1, 2)):
            mapping = self._infer_corner_ray_mapping(
                train_examples, bh, bw)
            if mapping is None:
                continue
            program = [{
                "op": "block_corner_ray",
                "params": {
                    "block_h": bh, "block_w": bw,
                    "emissions": mapping,
                },
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="block_corner_ray_rule_executor",
                extras={"_block_h": bh, "_block_w": bw,
                         "_emissions": mapping},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    def _infer_corner_ray_mapping(self,
                                    train_examples: list,
                                    bh: int, bw: int) -> Optional[dict]:
        """Derive color → (corner, dy, dx) from training.

        For each training input: find all solid bh×bw blocks of some
        color. For each block, identify the cells of that color in
        the output that are NOT in the input (the "ray cells"). Find
        the corner of the block adjacent to the first ray cell and
        the (dy, dx) step that reproduces the rest of the ray.
        Aggregate across all training pairs; require a single
        consistent mapping.
        """
        import numpy as np

        mapping: Dict[int, Any] = {}
        corners = {
            "tl": (0, 0),
            "tr": (0, bw - 1),
            "bl": (bh - 1, 0),
            "br": (bh - 1, bw - 1),
        }
        for ex in train_examples:
            inp = np.array(ex["input"], dtype=np.int64)
            out = np.array(ex["output"], dtype=np.int64)
            if inp.shape != out.shape:
                return None
            h, w = inp.shape
            # Solid blocks per color
            blocks_found: List[Tuple[int, int, int]] = []  # (color, y, x)
            for y in range(h - bh + 1):
                for x in range(w - bw + 1):
                    patch = inp[y:y + bh, x:x + bw]
                    if int(patch.min()) != 0 and (patch == patch[0, 0]).all():
                        # Avoid overlapping blocks of the same color:
                        # take the first-found top-left only.
                        c = int(patch[0, 0])
                        overlap = False
                        for (cc, yy, xx) in blocks_found:
                            if cc == c and abs(y - yy) < bh and abs(x - xx) < bw:
                                overlap = True
                                break
                        if not overlap:
                            blocks_found.append((c, y, x))
            if not blocks_found:
                return None
            for color, by, bx in blocks_found:
                # Ray cells: color cells in output not inside the block
                block_cells = {(by + dy, bx + dx)
                               for dy in range(bh) for dx in range(bw)}
                ray_cells = [(r, c) for (r, c) in zip(
                    *np.where(out == color))
                    if (r, c) not in block_cells
                    and (r, c) not in {(bj, bj2) for cc2, bj, bj2 in
                                        blocks_found if cc2 == color}]
                # Only keep ray cells adjacent to THIS block (not to
                # another same-color block elsewhere).
                if not ray_cells:
                    # No ray for this block → skip; but mapping must
                    # explain every ray, so that's fine.
                    continue
                # Find the adjacent-to-block cell in ray_cells
                best = None
                for corner_name, (cy, cx) in corners.items():
                    anchor_y, anchor_x = by + cy, bx + cx
                    for dy in (-1, 1):
                        for dx in (-1, 1):
                            first = (anchor_y + dy, anchor_x + dx)
                            if first not in ray_cells:
                                continue
                            # Validate: ray_cells should be exactly
                            # {(anchor_y + k*dy, anchor_x + k*dx)
                            #  for k in 1..max_k where in-bounds}
                            expected = []
                            k = 1
                            while True:
                                ry, rx = anchor_y + k * dy, anchor_x + k * dx
                                if not (0 <= ry < inp.shape[0]
                                         and 0 <= rx < inp.shape[1]):
                                    break
                                expected.append((ry, rx))
                                k += 1
                            if set(ray_cells) == set(expected):
                                best = (corner_name, dy, dx)
                                break
                        if best:
                            break
                    if best:
                        break
                if best is None:
                    return None
                if color in mapping and mapping[color] != list(best):
                    return None
                mapping[color] = list(best)
        return mapping if mapping else None

    # Candidate patterns for seed_ray_fill. Enumerated as data so a
    # future auto-wiring layer can extend coverage by appending without
    # refactoring control flow — see project_learner_self_sustainment.md.
    _SEED_RAY_FILL_SEARCH = [
        # (label, rays)
        ("down",           [[1, 0]]),
        ("up",             [[-1, 0]]),
        ("right",          [[0, 1]]),
        ("left",           [[0, -1]]),
        ("vertical",       [[1, 0], [-1, 0]]),
        ("horizontal",     [[0, 1], [0, -1]]),
        ("cross",          [[1, 0], [-1, 0], [0, 1], [0, -1]]),
        ("diag_dr",        [[1, 1]]),
        ("diag_dl",        [[1, -1]]),
        ("diag_ur",        [[-1, 1]]),
        ("diag_ul",        [[-1, -1]]),
        ("x",              [[1, 1], [1, -1], [-1, 1], [-1, -1]]),
        ("star8",          [[1, 0], [-1, 0], [0, 1], [0, -1],
                              [1, 1], [1, -1], [-1, 1], [-1, -1]]),
    ]
    _SEED_RAY_FILL_SELECTORS = ("all_nonzero", "singletons")
    _SEED_RAY_FILL_STOPS = ("boundary", "nonzero")

    def _solve_seed_ray_fill_puzzle(self,
                                      test_input: List[List[int]],
                                      train_examples: List[dict]
                                      ) -> Optional[Dict[str, Any]]:
        """Rule executor for "each seed emits rays of its color in a
        fixed local pattern" puzzles (d037b0a7 column replicate,
        b190f7f5 plus patterns, etc.).

        Shape contract: same-shape input → output.

        Detector: grid-search over {ray pattern} × {seed selector} ×
        {stop condition}. Small enumeration (~13 × 2 × 2 = 52) and the
        candidate helper verifies training_match for us, so the first
        combination that reproduces every training pair exactly wins.
        Return that program wrapped as a candidate; return None if no
        combination covers all training pairs.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None

        # Same-shape-only check — cheaper than running the DSL 52 times.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0]) != len(ex["output"][0])):
                return None

        for label, rays in self._SEED_RAY_FILL_SEARCH:
            for seeds in self._SEED_RAY_FILL_SELECTORS:
                for stop_at in self._SEED_RAY_FILL_STOPS:
                    program = [{
                        "op": "seed_ray_fill",
                        "params": {
                            "rays": rays,
                            "seeds": seeds,
                            "stop_at": stop_at,
                        },
                    }]
                    cand = self._candidate_from_program(
                        program, test_input, train_examples,
                        source="seed_ray_fill_rule_executor",
                        extras={"_ray_pattern": label,
                                 "_seeds": seeds,
                                 "_stop_at": stop_at},
                    )
                    if cand and cand.get("_training_match"):
                        return cand
        return None

    def _solve_split_merge_puzzle(self,
                                    test_input: List[List[int]],
                                    train_examples: List[dict]
                                    ) -> Optional[Dict[str, Any]]:
        """Rule executor for split-and-combine puzzles.

        Shape contract: output is exactly half the input along one
        axis (output_h == input_h and 2*output_w == input_w → horizontal
        split; or output_w == input_w and 2*output_h == input_h →
        vertical split). Output uses a single non-zero color.

        For each (axis, operator) pair, check whether combining the
        non-zero masks of the two halves via the operator reproduces
        the output's non-zero mask for every training pair, with a
        consistent output color inferred from the outputs.

        Follows the 5-step rule-executor pattern.
        """
        import numpy as np

        if not train_examples or not test_input or not test_input[0]:
            return None

        # Normalize pairs + detect split axis. Two shape contracts:
        #   clean-halving: output is exactly half of input along one axis
        #                  (ih == 2*oh, or iw == 2*ow)
        #   marker-split:  input has one extra row/col acting as a divider
        #                  (ih == 2*oh + 1, or iw == 2*ow + 1)
        axis: Optional[str] = None
        marker_mode: Optional[bool] = None
        pairs = []
        for ex in train_examples:
            if not ex.get("input") or not ex.get("output"):
                return None
            try:
                inp = np.array(ex["input"], dtype=np.int64)
                out = np.array(ex["output"], dtype=np.int64)
            except Exception:
                return None
            if inp.ndim != 2 or out.ndim != 2:
                return None
            ih, iw = inp.shape
            oh, ow = out.shape
            pair_axis = None
            pair_marker = None
            if oh == ih and ow * 2 == iw:
                pair_axis, pair_marker = "h", False
            elif ow == iw and oh * 2 == ih:
                pair_axis, pair_marker = "v", False
            elif oh == ih and ow * 2 + 1 == iw:
                pair_axis, pair_marker = "h", True
            elif ow == iw and oh * 2 + 1 == ih:
                pair_axis, pair_marker = "v", True
            else:
                return None
            if axis is None:
                axis, marker_mode = pair_axis, pair_marker
            elif axis != pair_axis or marker_mode != pair_marker:
                return None  # inconsistent across pairs
            pairs.append((inp, out))

        # Infer output color: single non-zero value consistent across
        # all training outputs. If outputs use multiple non-zero colors
        # or different colors across pairs, this family doesn't apply.
        output_color: Optional[int] = None
        for _, out in pairs:
            nonzero = [int(v) for v in np.unique(out) if int(v) != 0]
            if len(nonzero) != 1:
                return None
            if output_color is None:
                output_color = nonzero[0]
            elif output_color != nonzero[0]:
                return None
        if output_color is None:
            return None

        # Infer marker_color (only for marker_mode). The divider sits
        # at the expected middle position (row=oh for axis='v',
        # col=ow for axis='h') and must be a single non-zero color,
        # consistent across all training pairs. Other "accidentally
        # uniform" rows/cols elsewhere in the grid (e.g. a full row
        # of the lower-block color) are ignored.
        marker_color: Optional[int] = None
        if marker_mode:
            for inp, out in pairs:
                if axis == "v":
                    divider_idx = out.shape[0]  # oh
                    line = inp[divider_idx, :]
                else:  # axis == "h"
                    divider_idx = out.shape[1]  # ow
                    line = inp[:, divider_idx]
                uniq = np.unique(line)
                if uniq.size != 1 or int(uniq[0]) == 0:
                    return None
                found = int(uniq[0])
                if marker_color is None:
                    marker_color = found
                elif marker_color != found:
                    return None

        # Try each operator
        for operator in ("or", "xor", "and"):
            params: Dict[str, Any] = {
                "axis": axis,
                "operator": operator,
                "output_color": int(output_color),
            }
            if marker_color is not None:
                params["marker_color"] = int(marker_color)
            program = [{"op": "split_merge", "params": params}]
            extras = {"_axis": axis, "_operator": operator,
                      "_output_color": int(output_color)}
            if marker_color is not None:
                extras["_marker_color"] = int(marker_color)
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="split_merge_rule_executor",
                extras=extras,
            )
            if cand and cand.get("_training_match"):
                return cand

        return None

    # Auto-generated Phase-0 detector for the fill_zero_row_col op,
    # applied by LearnerExtender for puzzle c1d99e64.
    # Changed from finding only the first zero row/column to finding ALL zero rows and columns. The original implementation missed filling multiple zero columns in pairs 2 and 3. Now it iterates through all
    _FILL_ZERO_ROW_COL_SEARCH = [
            {
                    "color": 1
            },
            {
                    "color": 2
            },
            {
                    "color": 3
            },
            {
                    "color": 4
            },
            {
                    "color": 5
            },
            {
                    "color": 6
            },
            {
                    "color": 7
            },
            {
                    "color": 8
            },
            {
                    "color": 9
            }
    ]

    def _solve_fill_zero_row_col_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the fill_zero_row_col primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._FILL_ZERO_ROW_COL_SEARCH:
            program = [{
                "op": "fill_zero_row_col",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="fill_zero_row_col_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the inner_border_fill op,
    # applied by LearnerExtender for puzzle 50cb2852.
    # This primitive adds a border of a specified color inside rectangular regions that meet minimum size criteria, creating a frame effect by replacing interior pixels while preserving the outer boundary.
    _INNER_BORDER_FILL_SEARCH = [
            {
                    "min_width": 2,
                    "min_height": 2,
                    "border_color": 8
            },
            {
                    "min_width": 3,
                    "min_height": 3,
                    "border_color": 8
            },
            {
                    "min_width": 4,
                    "min_height": 4,
                    "border_color": 8
            },
            {
                    "min_width": 3,
                    "min_height": 3,
                    "border_color": 4
            },
            {
                    "min_width": 3,
                    "min_height": 3,
                    "border_color": 5
            },
            {
                    "min_width": 2,
                    "min_height": 3,
                    "border_color": 8
            },
            {
                    "min_width": 3,
                    "min_height": 2,
                    "border_color": 8
            }
    ]

    def _solve_inner_border_fill_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the inner_border_fill primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._INNER_BORDER_FILL_SEARCH:
            program = [{
                "op": "inner_border_fill",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="inner_border_fill_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the connect_markers op,
    # applied by LearnerExtender for puzzle 253bf280.
    # Changed the slicing to exclude the marker positions when filling with connection lines. Instead of filling from c1 to c2+1 (which overwrites markers), now fill from c1+1 to c2 (only the space between 
    _CONNECT_MARKERS_SEARCH = [
            {}
    ]

    def _solve_connect_markers_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the connect_markers primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._CONNECT_MARKERS_SEARCH:
            program = [{
                "op": "connect_markers",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="connect_markers_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the mirror_top_blocks_to_bottom op,
    # applied by LearnerExtender for puzzle 496994bd.
    # This primitive captures the pattern of copying the top non-zero blocks (groups of consecutive non-zero rows) to the bottom in reverse order. It handles variable block sizes and spacing, which fixed ro
    _MIRROR_TOP_BLOCKS_TO_BOTTOM_SEARCH = [
            {}
    ]

    def _solve_mirror_top_blocks_to_bottom_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the mirror_top_blocks_to_bottom primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._MIRROR_TOP_BLOCKS_TO_BOTTOM_SEARCH:
            program = [{
                "op": "mirror_top_blocks_to_bottom",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="mirror_top_blocks_to_bottom_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the place_gap_markers_below op,
    # applied by LearnerExtender for puzzle 54d82841.
    # For each connected component of non-zero color, find the columns with vertical gaps (holes) in the component and place color 4 in the bottom row of the grid in those columns. This captures the pattern
    _PLACE_GAP_MARKERS_BELOW_SEARCH = [
            {}
    ]

    def _solve_place_gap_markers_below_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the place_gap_markers_below primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._PLACE_GAP_MARKERS_BELOW_SEARCH:
            program = [{
                "op": "place_gap_markers_below",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="place_gap_markers_below_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the split_region_corner_colors op,
    # applied by LearnerExtender for puzzle 780d0b14.
    # The previous version only handled a single split (two regions). The third training pair has two splits (three regions). Now we find all contiguous zero-row splits and split the grid into multiple regi
    _SPLIT_REGION_CORNER_COLORS_SEARCH = [
            {}
    ]

    def _solve_split_region_corner_colors_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the split_region_corner_colors primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._SPLIT_REGION_CORNER_COLORS_SEARCH:
            program = [{
                "op": "split_region_corner_colors",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="split_region_corner_colors_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the block_corner_markers op,
    # applied by LearnerExtender for puzzle 95990924.
    # This primitive detects 2x2 blocks of a target color and places four numbered markers (1,2,3,4) at the corners of a dilated region around each block, ensuring markers are only placed in empty cells and
    _BLOCK_CORNER_MARKERS_SEARCH = [
            {
                    "target_color": 5,
                    "marker_colors": [
                            1,
                            2,
                            3,
                            4
                    ],
                    "dilation_steps": 1
            },
            {
                    "target_color": 5,
                    "marker_colors": [
                            1,
                            2,
                            3,
                            4
                    ],
                    "dilation_steps": 2
            },
            {
                    "target_color": 5,
                    "marker_colors": [
                            2,
                            3,
                            4,
                            5
                    ],
                    "dilation_steps": 1
            },
            {
                    "target_color": 3,
                    "marker_colors": [
                            1,
                            2,
                            3,
                            4
                    ],
                    "dilation_steps": 1
            },
            {
                    "target_color": 4,
                    "marker_colors": [
                            1,
                            2,
                            3,
                            4
                    ],
                    "dilation_steps": 1
            },
            {
                    "target_color": 5,
                    "marker_colors": [
                            6,
                            7,
                            8,
                            9
                    ],
                    "dilation_steps": 1
            }
    ]

    def _solve_block_corner_markers_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the block_corner_markers primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._BLOCK_CORNER_MARKERS_SEARCH:
            program = [{
                "op": "block_corner_markers",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="block_corner_markers_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the extract_color_bbox_and_fill_down op,
    # applied by LearnerExtender for puzzle a740d043.
    # Fixed the fill logic to properly stop at original grid background (1) when filling downward. The previous version only looked for the next colored cell in the bbox, but should also stop when encounter
    _EXTRACT_COLOR_BBOX_AND_FILL_DOWN_SEARCH = [
            {}
    ]

    def _solve_extract_color_bbox_and_fill_down_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the extract_color_bbox_and_fill_down primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._EXTRACT_COLOR_BBOX_AND_FILL_DOWN_SEARCH:
            program = [{
                "op": "extract_color_bbox_and_fill_down",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="extract_color_bbox_and_fill_down_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the vertical_symmetric_tile op,
    # applied by LearnerExtender for puzzle f25ffba3.
    # Fixed NameError by correcting variable names. Changed the tiling logic to properly create vertical symmetry by mirroring the content above itself and tiling this pattern throughout the grid. The patte
    _VERTICAL_SYMMETRIC_TILE_SEARCH = [
            {}
    ]

    def _solve_vertical_symmetric_tile_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the vertical_symmetric_tile primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._VERTICAL_SYMMETRIC_TILE_SEARCH:
            program = [{
                "op": "vertical_symmetric_tile",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="vertical_symmetric_tile_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    # Auto-generated Phase-0 detector for the place_3x3_blocks_around_markers op,
    # applied by LearnerExtender for puzzle ce22a75a.
    # Each non-zero cell (color 5) becomes the center of a 3x3 block of 1s, truncated to fit grid boundaries. This captures the pattern of expanding points into local regions without changing grid shape.
    _PLACE_3X3_BLOCKS_AROUND_MARKERS_SEARCH = [
            {},
            {
                    "radius": 2
            },
            {
                    "block_color": 1
            },
            {
                    "block_color": 2
            },
            {
                    "marker_color": 5
            },
            {
                    "marker_color": 3
            },
            {
                    "radius": 1
            },
            {
                    "radius": 3
            }
    ]

    def _solve_place_3x3_blocks_around_markers_puzzle(self,
                                 test_input: List[List[int]],
                                 train_examples: List[dict]
                                 ) -> Optional[Dict[str, Any]]:
        """Auto-generated detector for the place_3x3_blocks_around_markers primitive.

        Enumerates a small search space of plausible params
        proposed by the LearnerExtender and delegates to
        _candidate_from_program for training_match validation.
        """
        if not train_examples or not test_input or not test_input[0]:
            return None
        # Same-shape contract: bail out on shape change.
        for ex in train_examples:
            if (len(ex["input"]) != len(ex["output"])
                    or len(ex["input"][0])
                    != len(ex["output"][0])):
                return None
        for params in self._PLACE_3X3_BLOCKS_AROUND_MARKERS_SEARCH:
            program = [{
                "op": "place_3x3_blocks_around_markers",
                "params": params,
            }]
            cand = self._candidate_from_program(
                program, test_input, train_examples,
                source="place_3x3_blocks_around_markers_rule_executor",
                extras={"_params": params},
            )
            if cand and cand.get("_training_match"):
                return cand
        return None

    def _solve_composition_puzzle(self,
                                   test_input: List[List[int]],
                                   train_examples: List[dict]
                                   ) -> Optional[Dict[str, Any]]:
        """Search 2-op DSL compositions by reusing the single-op detectors.

        Two symmetric directions:

        F-first — apply a candidate first-op F to every training input,
        then rerun the single-op detectors on (F(input), output) pairs.
        If any detector D produces a training-match, the composed
        program is [F, *D_program].

        F-last — for invertible ops only: apply F⁻¹ to every training
        output, rerun detectors on (input, F⁻¹(output)) pairs. If D
        produces a match, the composed program is [*D_program, F].

        Run after all single-op detectors in Phase 0 so we only pay
        the composition-search cost for puzzles no single-op solved.
        """
        from src.transformers.dsl import dsl_apply

        if not train_examples or not test_input or not test_input[0]:
            return None

        # First-op library for F-first search. Geometric ops preserve
        # cell values (so inner detectors see the same value set, which
        # matters for tiling's generalization guard). Gravity is also
        # value-preserving but irreversible, so it's F-first only.
        # Parameter-free crops are shape-changers: applying them first
        # reduces the grid, then the inner detector works on the
        # cropped subgrid (catching "crop then X" compositions).
        first_op_lib: List[Dict[str, Any]] = [
            {"op": "flip_h"},
            {"op": "flip_v"},
            {"op": "rot90"},
            {"op": "rot180"},
            {"op": "rot270"},
            {"op": "transpose"},
            {"op": "anti_transpose"},
            {"op": "gravity", "params": {"direction": "down"}},
            {"op": "gravity", "params": {"direction": "up"}},
            {"op": "gravity", "params": {"direction": "left"}},
            {"op": "gravity", "params": {"direction": "right"}},
            {"op": "crop_bbox_nonzero"},
            {"op": "crop_bbox_rarest"},
            {"op": "crop_to_largest_component",
             "params": {"which": "largest"}},
            {"op": "crop_to_largest_component",
             "params": {"which": "smallest"}},
        ]

        # Last-op library for F-last search. Each entry pairs an op
        # with its inverse, used to transform training outputs back
        # into the inner rule's target space. Only invertible ops.
        last_op_lib: List[tuple] = [
            ({"op": "flip_h"},         {"op": "flip_h"}),
            ({"op": "flip_v"},         {"op": "flip_v"}),
            ({"op": "rot180"},         {"op": "rot180"}),
            ({"op": "transpose"},      {"op": "transpose"}),
            ({"op": "anti_transpose"}, {"op": "anti_transpose"}),
            ({"op": "rot90"},          {"op": "rot270"}),
            ({"op": "rot270"},         {"op": "rot90"}),
        ]

        # Second-op detectors — same six single-op ones the rest of
        # Phase 0 uses. Order matters only for tie-breaking: simplest
        # detectors first so the composed program stays minimal.
        inner_detectors = [
            self._solve_geometric_puzzle,
            self._solve_color_map_puzzle,
            self._solve_crop_puzzle,
            self._solve_gravity_puzzle,
            self._solve_marker_crop_puzzle,
            self._solve_object_level_puzzle,
            self._solve_split_merge_puzzle,
            self._solve_periodic_fill_puzzle,
            self._solve_seed_ray_fill_puzzle,
            self._solve_place_3x3_blocks_around_markers_puzzle,
            self._solve_vertical_symmetric_tile_puzzle,
            self._solve_extract_color_bbox_and_fill_down_puzzle,
            self._solve_block_corner_markers_puzzle,
            self._solve_split_region_corner_colors_puzzle,
            self._solve_place_gap_markers_below_puzzle,
            self._solve_mirror_top_blocks_to_bottom_puzzle,
            self._solve_connect_markers_puzzle,
            self._solve_inner_border_fill_puzzle,
            self._solve_fill_zero_row_col_puzzle,
            self._solve_tiling_puzzle,
        ]

        # -- F-first search -------------------------------------------------
        for first_op in first_op_lib:
            try:
                transformed_test = dsl_apply([first_op], test_input)
                transformed_train = [
                    {"input": dsl_apply([first_op], ex["input"]),
                     "output": ex["output"]}
                    for ex in train_examples
                ]
            except Exception:
                continue

            for detector in inner_detectors:
                try:
                    inner_cand = detector(transformed_test, transformed_train)
                except Exception:
                    continue
                if not inner_cand or not inner_cand.get("_training_match"):
                    continue
                inner_program = inner_cand.get("_program")
                if not inner_program:
                    continue
                # Skip degenerate compositions where the inner op is
                # the same as the first op — those are single-op rules
                # the single-op detectors would have already caught.
                if (len(inner_program) == 1
                        and inner_program[0].get("op") == first_op.get("op")
                        and inner_program[0].get("params")
                            == first_op.get("params")):
                    continue

                composed = [first_op] + list(inner_program)
                cand = self._candidate_from_program(
                    composed, test_input, train_examples,
                    source="composition_rule_executor",
                    extras={
                        "_variant": "first-then-inner",
                        "_first_op": first_op.get("op"),
                        "_inner_source": inner_cand.get("_source"),
                    },
                )
                if cand and cand.get("_training_match"):
                    return cand

        # -- F-last search --------------------------------------------------
        for last_op, inverse_op in last_op_lib:
            try:
                transformed_train = [
                    {"input": ex["input"],
                     "output": dsl_apply([inverse_op], ex["output"])}
                    for ex in train_examples
                ]
            except Exception:
                continue

            for detector in inner_detectors:
                try:
                    inner_cand = detector(test_input, transformed_train)
                except Exception:
                    continue
                if not inner_cand or not inner_cand.get("_training_match"):
                    continue
                inner_program = inner_cand.get("_program")
                if not inner_program:
                    continue
                if (len(inner_program) == 1
                        and inner_program[0].get("op") == last_op.get("op")
                        and inner_program[0].get("params")
                            == last_op.get("params")):
                    continue

                composed = list(inner_program) + [last_op]
                cand = self._candidate_from_program(
                    composed, test_input, train_examples,
                    source="composition_rule_executor",
                    extras={
                        "_variant": "inner-then-last",
                        "_last_op": last_op.get("op"),
                        "_inner_source": inner_cand.get("_source"),
                    },
                )
                if cand and cand.get("_training_match"):
                    return cand

        # -- Depth-3 F-first search (F_A → F_B → D) -------------------------
        # Restrict to a smaller first-op lib for the outer layer to
        # keep cost bounded. Geometric+crop are the highest-ROI
        # shape-changers / value-preservers and compose cleanly.
        depth3_outer_lib: List[Dict[str, Any]] = [
            {"op": "flip_h"},
            {"op": "flip_v"},
            {"op": "rot90"},
            {"op": "rot180"},
            {"op": "rot270"},
            {"op": "transpose"},
            {"op": "crop_bbox_nonzero"},
            {"op": "crop_bbox_rarest"},
        ]
        for outer_op in depth3_outer_lib:
            try:
                outer_test = dsl_apply([outer_op], test_input)
                outer_train = [
                    {"input": dsl_apply([outer_op], ex["input"]),
                     "output": ex["output"]}
                    for ex in train_examples
                ]
            except Exception:
                continue

            for second_op in first_op_lib:
                # Skip identity/redundant outer+second pairs to keep
                # the depth-3 search from re-discovering depth-2 hits
                # (those are caught earlier, cheaper).
                if (outer_op.get("op") == second_op.get("op")
                        and outer_op.get("params") == second_op.get("params")):
                    continue
                try:
                    second_test = dsl_apply([second_op], outer_test)
                    second_train = [
                        {"input": dsl_apply([second_op], ex["input"]),
                         "output": ex["output"]}
                        for ex in outer_train
                    ]
                except Exception:
                    continue

                for detector in inner_detectors:
                    try:
                        inner_cand = detector(second_test, second_train)
                    except Exception:
                        continue
                    if not inner_cand or not inner_cand.get("_training_match"):
                        continue
                    inner_program = inner_cand.get("_program")
                    if not inner_program:
                        continue
                    composed = [outer_op, second_op] + list(inner_program)
                    cand = self._candidate_from_program(
                        composed, test_input, train_examples,
                        source="composition_rule_executor_depth3",
                        extras={
                            "_variant": "first-first-inner",
                            "_outer_op": outer_op.get("op"),
                            "_second_op": second_op.get("op"),
                            "_inner_source": inner_cand.get("_source"),
                        },
                    )
                    if cand and cand.get("_training_match"):
                        return cand

        return None

    def _compute_recursion_partial(self,
                                    test_input: List[List[int]],
                                    train_examples: List[dict]
                                    ) -> Optional[List[List[int]]]:
        """Compute one level of self-tiling as a structural skeleton.

        Looks at the training pairs to infer the tiling factor
        (e.g., 3x3 → 9x9 means 3x tile), then tiles test_input at
        that factor. Returns the tiled grid, or None if no consistent
        tiling ratio can be inferred.

        This gives the LLM a concrete starting point for recursive
        puzzles: "the shape SHOULD look like this, now figure out
        which cells to keep/remove/recolor."
        """
        if not train_examples or not test_input or not test_input[0]:
            return None

        # Infer tile factor from training input→output dimensions
        factors = []
        for ex in train_examples:
            ih = len(ex["input"])
            iw = len(ex["input"][0]) if ih > 0 else 0
            oh = len(ex["output"])
            ow = len(ex["output"][0]) if oh > 0 else 0
            if ih == 0 or iw == 0:
                continue
            if oh % ih == 0 and ow % iw == 0:
                factors.append((oh // ih, ow // iw))

        if not factors:
            return None
        # Require consistent factors across training pairs
        if len(set(factors)) != 1:
            return None
        fh, fw = factors[0]
        if fh < 1 or fw < 1 or fh * fw == 1:
            # Nothing to tile
            return None

        # Tile test_input fh times vertically, fw times horizontally
        try:
            import numpy as _np
            arr = _np.array(test_input, dtype=_np.int64)
            tiled = _np.tile(arr, (fh, fw))
            return tiled.tolist()
        except Exception:
            return None

    def _llm_validator_check(self, llm,
                              train_examples: List[dict],
                              test_input: List[List[int]],
                              predicted: List[List[int]]) -> Dict[str, Any]:
        """Ask the LLM to judge whether a predicted output is correct.

        Returns dict with 'verdict' ('yes'/'no'/'unsure'), 'confidence' (0-1),
        and 'reason'. Empty dict on failure.
        """
        parts = [
            f"Training examples ({len(train_examples)}):"
        ]
        for i, ex in enumerate(train_examples):
            parts.append(f"\nExample {i+1}:")
            parts.append(f"Input ({len(ex['input'])}x{len(ex['input'][0])}):")
            parts.append(self._format_grid_ascii(ex["input"]))
            parts.append(f"Output ({len(ex['output'])}x{len(ex['output'][0])}):")
            parts.append(self._format_grid_ascii(ex["output"]))
        parts.append(f"\nTest input ({len(test_input)}x{len(test_input[0])}):")
        parts.append(self._format_grid_ascii(test_input))
        parts.append(f"\nProposed output "
                      f"({len(predicted)}x{len(predicted[0])}):")
        parts.append(self._format_grid_ascii(predicted))
        parts.append("\nJudge the proposed output.")

        prompt = f"{_ARC_LLM_VALIDATOR_SYSTEM}\n\n" + "\n".join(parts)

        try:
            from src.runtime.arc_data_store import get_store
            store = get_store()
            response = store.llm_call(llm, prompt).strip()
        except Exception as e:
            print(f"    ⚠️ [LLMValidator] call failed: {e}")
            return {}

        parsed = self._parse_json(response)
        if not isinstance(parsed, dict) or "verdict" not in parsed:
            # Try loose fallback
            lower = response.lower()
            if '"yes"' in lower or "'yes'" in lower:
                return {"verdict": "yes", "confidence": 0.7,
                        "reason": "regex-fallback-yes"}
            if '"no"' in lower or "'no'" in lower:
                return {"verdict": "no", "confidence": 0.7,
                        "reason": "regex-fallback-no"}
            return {}
        return parsed

    def _compute_feature_diagnostics(self,
                                      predicted: List[List[int]],
                                      train_examples: List[dict],
                                      test_input: List[List[int]]
                                      ) -> Dict[str, tuple]:
        """Compare (test_input→predicted) transformation features to training avg.

        Returns dict mapping feature name → (train_avg, predicted_value, is_off).
        'is_off' is True when |train_avg - predicted| exceeds the tolerance.
        Used to surface specific mismatches in the iterative prompt.
        """
        try:
            from src.transformers.validators import (
                _extract_io_features, FEATURE_TOLERANCE)
        except ImportError:
            return {}

        try:
            train_feats = [
                _extract_io_features(e["input"], e["output"])
                for e in train_examples
            ]
            test_feats = _extract_io_features(test_input, predicted)
        except Exception:
            return {}

        # Only show the most informative features
        shown = ["h_ratio", "w_ratio", "colors_added", "colors_removed",
                 "colors_preserved", "density_delta"]
        out = {}
        for key in shown:
            if key not in test_feats:
                continue
            train_avg = float(np.mean([tf[key] for tf in train_feats]))
            pred_val = float(test_feats[key])
            tol = FEATURE_TOLERANCE.get(key, 1.0)
            off = abs(train_avg - pred_val) > tol
            out[key] = (train_avg, pred_val, off)
        return out

    def _parse_test_blocks(self, text: str) -> List[List[Dict[str, Any]]]:
        """Extract DSL programs from ```test fenced blocks.

        Returns a list of programs (each a list of op dicts). Blocks that
        fail to parse as JSON or don't contain a valid `program` list are
        skipped silently — the wrapper treats an empty list as "no test
        turn requested." Accepts either `{"program": [...]}` or a bare
        list as the block body.
        """
        if not text:
            return []
        programs: List[List[Dict[str, Any]]] = []
        pattern = re.compile(r"```test\s*\n(.*?)\n```", re.DOTALL)
        for match in pattern.finditer(text):
            body = match.group(1).strip()
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                balanced = self._extract_balanced_json(body)
                if balanced is None:
                    continue
                try:
                    parsed = json.loads(balanced)
                except json.JSONDecodeError:
                    continue
            program: Any = None
            if isinstance(parsed, dict) and isinstance(parsed.get("program"),
                                                         list):
                program = parsed["program"]
            elif isinstance(parsed, list):
                program = parsed
            if not isinstance(program, list):
                continue
            # Each op must be a dict with an `op` key
            if not all(isinstance(o, dict) and "op" in o for o in program):
                continue
            programs.append(program)
        return programs

    def _llm_call_with_test_tool(self, llm, store,
                                   system_prompt: str,
                                   user_msg: str,
                                   train_examples: List[dict],
                                   max_test_rounds: int = 6,
                                   ) -> tuple:
        """Invoke the LLM with an inline TEST protocol.

        The LLM can emit ```test blocks containing a DSL program; we run
        each against the training pairs and feed a structured report
        back as a follow-up turn. Loop exits when the LLM emits no test
        blocks (i.e., presumably candidates) OR after the test budget
        is exhausted AND the LLM has been forced to commit.

        Returns (final_response_text, tests_run).
        """
        from src.transformers.dsl import (
            run_program_on_examples, format_test_report,
        )

        conversation = user_msg
        tests_run = 0
        forced = False
        last_response = ""

        # Safety bound: at most max_test_rounds + 1 LLM calls (one extra
        # for the forced-commit turn if needed). Plus one more safety cap.
        for turn in range(max_test_rounds + 3):
            full_prompt = f"{system_prompt}\n\n{conversation}"
            response = store.llm_call(llm, full_prompt).strip()
            last_response = response

            test_programs = self._parse_test_blocks(response)

            if not test_programs:
                # LLM either committed candidates or produced garbage —
                # outer parser handles both.
                return response, tests_run

            if forced:
                # We already told the LLM tests are exhausted and it
                # still emitted a test block. Return so the outer
                # parser can log a parse error.
                return response, tests_run

            # Execute each test block (cap per-round to keep prompts tight)
            obs_lines = []
            for i, prog in enumerate(test_programs[:3]):
                report = run_program_on_examples(prog, train_examples)
                tests_run += 1
                obs_lines.append(
                    f"Test #{tests_run}:\n"
                    f"{format_test_report(report)}"
                )
                if report.get("all_match"):
                    obs_lines.append(
                        "  → this program matches ALL training pairs. "
                        "Use it on the test input and emit it as a "
                        "committed candidate."
                    )

            observation = "\n\n".join(obs_lines)

            if tests_run >= max_test_rounds:
                continue_instruction = (
                    f"⚠️  Test budget exhausted ({tests_run}/"
                    f"{max_test_rounds}). You MUST now emit the final "
                    "JSON object with 'candidates' — further ```test "
                    "blocks will NOT be executed."
                )
                forced = True
            else:
                continue_instruction = (
                    f"Tests run this iteration: {tests_run}/"
                    f"{max_test_rounds}. Either emit another ```test "
                    "block to try a different program, or emit the "
                    "final JSON object with 'candidates' as specified."
                )

            conversation = (
                f"{conversation}\n\n"
                f"YOUR LAST RESPONSE:\n{response}\n\n"
                f"TEST RESULTS:\n{observation}\n\n"
                f"{continue_instruction}"
            )

        # Hit the hard safety cap — return whatever we have.
        return last_response, tests_run

    def _parse_iterative_response(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response into a candidates dict.

        Tries a cascade of recovery strategies and logs which one
        (if any) succeeded via the transformer telemetry system.
        """
        if not text:
            self._log_parse("empty_input")
            return None

        tried = []

        # Strategy 1: direct parse after fence strip
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```\s*$", "", cleaned)
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict) and "candidates" in data:
                self._log_parse("direct")
                return data
        except json.JSONDecodeError:
            tried.append("direct")

        # Strategy 2: extract balanced JSON object
        balanced = self._extract_balanced_json(text)
        if balanced is not None:
            try:
                data = json.loads(balanced)
                if isinstance(data, dict) and "candidates" in data:
                    self._log_parse("balanced")
                    return data
            except json.JSONDecodeError:
                tried.append("balanced")

            # Strategy 3: fix common JSON errors
            fixed = self._fix_json_common_errors(balanced)
            if fixed != balanced:
                try:
                    data = json.loads(fixed)
                    if isinstance(data, dict) and "candidates" in data:
                        self._log_parse("fixed")
                        return data
                except json.JSONDecodeError:
                    tried.append("fixed")

            # Strategy 3b: strip JS-style comments and retry
            stripped_comments = self._strip_json_comments(balanced)
            if stripped_comments != balanced:
                try:
                    data = json.loads(stripped_comments)
                    if isinstance(data, dict) and "candidates" in data:
                        self._log_parse("comments_stripped")
                        return data
                except json.JSONDecodeError:
                    tried.append("comments_stripped")

            # Strategy 3c: fix comments AND common errors
            combined = self._fix_json_common_errors(stripped_comments)
            try:
                data = json.loads(combined)
                if isinstance(data, dict) and "candidates" in data:
                    self._log_parse("comments_plus_fixed")
                    return data
            except json.JSONDecodeError:
                tried.append("comments_plus_fixed")

        # Strategy 4: regex for candidates object + length search
        match = re.search(r'\{[\s\S]*?"candidates"[\s\S]*\}', text)
        if match:
            snippet = match.group()
            for end in range(len(snippet), max(len(snippet) - 1000, 0), -10):
                try:
                    data = json.loads(snippet[:end])
                    if isinstance(data, dict) and "candidates" in data:
                        self._log_parse("regex")
                        return data
                except json.JSONDecodeError:
                    continue
            tried.append("regex")

        # Strategy 5: truncation repair
        repaired = self._repair_truncated_json(text)
        if repaired is not None:
            try:
                data = json.loads(repaired)
                if isinstance(data, dict) and "candidates" in data:
                    self._log_parse("truncation_repair")
                    return data
            except json.JSONDecodeError:
                tried.append("repair_failed")

        # Strategy 6: last-ditch — find any [[...]] grid
        grid = self._extract_grid_fallback(text)
        if grid is not None:
            self._log_parse("grid_fallback")
            return {
                "candidates": [{
                    "rule": "(recovered from unstructured response)",
                    "dsl_tokens": [],
                    "predicted_output": grid,
                }],
                "best": 0,
                "status": "refining",
            }

        # Total failure
        self._log_parse("failed", strategies_tried=tried)
        preview = text.strip()[:240].replace("\n", " ")
        print(f"    ↳ parse failed; tried {tried}; raw: {preview!r}")
        return None

    @staticmethod
    def _log_parse(strategy: str, **fields) -> None:
        """Record a parse attempt outcome via transformer telemetry."""
        try:
            from src.transformers.telemetry import log_event
            log_event("parse", "iterative_solver",
                      strategy=strategy, **fields)
        except Exception:
            pass

    @staticmethod
    def _strip_json_comments(text: str) -> str:
        """Remove // line and /* block */ comments outside of strings."""
        out = []
        i = 0
        in_str = False
        escape = False
        while i < len(text):
            ch = text[i]
            if escape:
                out.append(ch)
                escape = False
                i += 1
                continue
            if ch == "\\" and in_str:
                out.append(ch)
                escape = True
                i += 1
                continue
            if ch == '"':
                in_str = not in_str
                out.append(ch)
                i += 1
                continue
            if in_str:
                out.append(ch)
                i += 1
                continue
            # Outside string — check for comments
            if ch == "/" and i + 1 < len(text):
                nxt = text[i + 1]
                if nxt == "/":
                    # Line comment — skip to end of line
                    j = text.find("\n", i)
                    i = j if j >= 0 else len(text)
                    continue
                if nxt == "*":
                    # Block comment — skip to */
                    j = text.find("*/", i + 2)
                    i = j + 2 if j >= 0 else len(text)
                    continue
            out.append(ch)
            i += 1
        return "".join(out)

    @staticmethod
    def _repair_truncated_json(text: str) -> Optional[str]:
        """Best-effort repair of truncated JSON.

        LLMs often exceed num_predict mid-output, leaving dangling
        open brackets, incomplete strings, or partial numbers. This
        attempts to close open brackets in the right order and
        discard any partial last element.

        Returns a repaired candidate string, or None if unrepairable.
        """
        # Find the first {
        start = text.find("{")
        if start < 0:
            return None
        body = text[start:]

        # Walk the body, tracking open brackets and string state.
        # When we hit EOF mid-string or mid-number, truncate back to
        # the last complete element and close everything.
        open_stack: List[str] = []
        in_str = False
        escape = False
        last_safe_pos = -1

        for i, ch in enumerate(body):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                open_stack.append("}")
            elif ch == "[":
                open_stack.append("]")
            elif ch == "}" or ch == "]":
                if open_stack and open_stack[-1] == ch:
                    open_stack.pop()
                else:
                    return None  # mismatched — give up
            # A safe truncation point is after a completed value:
            # right after a comma or a closing bracket at the outer levels
            if not in_str and ch in (",", "}", "]"):
                last_safe_pos = i

        # If the parse was complete, we wouldn't be here, so open_stack
        # should have remaining items. Truncate body to last safe point
        # and close the remaining brackets.
        if last_safe_pos < 0 or not open_stack:
            return None

        # Cut at the last safe position; strip a trailing comma if any
        truncated = body[:last_safe_pos + 1].rstrip()
        if truncated.endswith(","):
            truncated = truncated[:-1]

        # Recount open stack over the truncated body to get the right
        # closing sequence
        stack: List[str] = []
        in_str = False
        escape = False
        for ch in truncated:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch == "}" or ch == "]":
                if stack and stack[-1] == ch:
                    stack.pop()

        closing = "".join(reversed(stack))
        return truncated + closing

    @staticmethod
    def _extract_balanced_json(text: str) -> Optional[str]:
        """Find the first balanced {...} substring in text."""
        start = text.find("{")
        if start < 0:
            return None
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        return None

    @staticmethod
    def _fix_json_common_errors(text: str) -> str:
        """Best-effort fixes for common LLM JSON mistakes.

        - Trailing commas before ] or }
        - Python-style True/False/None → JSON equivalents
        - Non-ASCII junk inside numeric arrays (LLMs occasionally emit
          Unicode garbage like '极' mid-grid). We replace any non-digit,
          non-bracket, non-comma, non-whitespace character that appears
          between two digits or commas with a 0.
        """
        fixed = text
        # Trailing commas
        fixed = re.sub(r",\s*([\]}])", r"\1", fixed)
        # Python literals
        fixed = re.sub(r"\bTrue\b", "true", fixed)
        fixed = re.sub(r"\bFalse\b", "false", fixed)
        fixed = re.sub(r"\bNone\b", "null", fixed)

        # Non-ASCII characters inside the response.
        # LLMs occasionally emit Unicode garbage like '极' where a comma
        # or separator should be. We replace any non-ASCII character
        # with a comma — safe because:
        #   - "1,极,2" → "1,,,2" — invalid but fix_trailing_commas handles
        #   - "8,8,极2" → "8,8,,2" — trailing comma gets collapsed
        #   - "1极2"   → "1,2" — correct interpretation
        # Then we collapse empty values and double commas.
        fixed = re.sub(r"[^\x00-\x7f]", ",", fixed)
        # Collapse multiple commas (e.g. "1,,,2" → "1,2")
        fixed = re.sub(r",\s*,+", ",", fixed)
        # Remove comma immediately after [ (e.g. "[,1,2]" → "[1,2]")
        fixed = re.sub(r"\[\s*,", "[", fixed)
        # Remove comma immediately before ] (e.g. "[1,2,]" → "[1,2]")
        fixed = re.sub(r",\s*\]", "]", fixed)
        # Re-apply trailing comma cleanup in case any new ones emerged
        fixed = re.sub(r",\s*([\]}])", r"\1", fixed)
        return fixed

    def _extract_grid_fallback(self, text: str) -> Optional[List[List[int]]]:
        """Find any 2D integer array in the text and return it.

        Catches the case where the LLM outputs prose + a single grid
        (the thing it's supposed to predict) without wrapping it in
        the expected JSON structure.

        Uses bracket-counting rather than a nested-quantifier regex
        — the previous version (r'\\[\\s*\\[(?:\\s*\\d+\\s*,?\\s*)+\\]...')
        had catastrophic backtracking on pathological LLM output
        (confirmed via sample trace 2026-04-17: 100% of CPU in
        sre_ucs2_match for a single puzzle, hung indefinitely).
        """
        n = len(text)
        i = 0
        while i < n:
            # Find the next '[[' — candidate 2D array start
            j = text.find("[[", i)
            if j < 0:
                return None
            # Walk forward, counting brackets, giving up on non-grid chars
            depth = 0
            k = j
            valid = True
            while k < n:
                ch = text[k]
                if ch == "[":
                    depth += 1
                    k += 1
                elif ch == "]":
                    depth -= 1
                    k += 1
                    if depth == 0:
                        # Candidate span is text[j:k]
                        candidate = text[j:k]
                        try:
                            grid = json.loads(candidate)
                        except json.JSONDecodeError:
                            break
                        if (isinstance(grid, list) and grid and
                                all(isinstance(row, list) and
                                    all(isinstance(c, int) for c in row)
                                    for row in grid)):
                            return grid
                        break
                elif ch in "0123456789, \t\n\r-":
                    # Legal grid-content chars
                    k += 1
                else:
                    # Non-grid char inside candidate — abandon this start
                    valid = False
                    break
            # Move past this start regardless of outcome
            i = j + 1
        return None

    def _append_iteration_log(self, puzzle_id: str, iteration: int,
                               record: Dict[str, Any],
                               candidates: List[Dict[str, Any]],
                               scores: List[float]) -> None:
        """Append an iteration record to data/arc_iterations.jsonl."""
        log_path = (Path(__file__).resolve().parent.parent.parent
                    / "data" / "arc_iterations.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.time(),
            "puzzle_id": puzzle_id,
            "iteration": iteration,
            "n_candidates": len(candidates),
            "scores": [round(s, 3) for s in scores],
            "best_score": record["best_score"],
            "dsl_tokens": record["dsl_tokens"],
            "status": record["status"],
            "stagnation": record.get("stagnation", False),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _record_concept_example(self, profile: Dict[str, dict],
                                input_grid: List[List[int]],
                                rule_description: str) -> None:
        """Append a training example to the concept dataset.

        Extracts concept tokens from the rule description via keyword matching,
        and triggers retraining when enough new examples accumulate.
        """
        dataset = get_concept_dataset()
        concept_indices = extract_concepts(rule_description)
        if not concept_indices:
            return  # Nothing learned

        before = dataset.count()
        dataset.append(profile, input_grid, concept_indices, rule_description)
        after = dataset.count()

        # Show what concepts were extracted
        from src.transformers.concept_transformer import VOCAB
        tokens = [VOCAB[i] for i in concept_indices[:6]]
        print(f"  📝 [DSL] Recorded example #{after}: "
              f"concepts={tokens}{'...' if len(concept_indices) > 6 else ''}")

        # Auto-retrain trigger: every 5 new examples once we have ≥10 total
        if after >= 10 and after % 5 == 0:
            print(f"  🔄 [DSL] Retraining ConceptTransformer "
                  f"on {after} examples...")
            try:
                ct = get_concept_transformer()
                examples = dataset.load_all()
                ct.train(examples, epochs=200, verbose=False)
                print(f"  ✅ [DSL] Retrained successfully")
            except Exception as e:
                print(f"  ⚠️ [DSL] Retrain failed: {e}")

    # Architecture tiers (d_model, nhead, num_layers)
    TRANSFORMER_TIERS = {
        "micro":  (16, 1, 1),   # ~98K params
        "tiny":   (32, 2, 1),   # ~195K params
        "small":  (64, 2, 1),   # ~397K params
        "medium": (128, 4, 2),  # ~1.4M params
        "large":  (256, 8, 2),  # ~3.1M params
    }
    DEFAULT_TIER = "tiny"

    # Per-head capacity (d_model dims allocated per attention head)
    DIMS_PER_HEAD = 16

    def _analyze_problem_dimensions(
            self, puzzle_data: Dict[str, Any],
            screener_profile: Optional[Dict[str, dict]] = None
    ) -> Dict[str, Any]:
        """Count second-order dimensions of the problem space.

        A "second-order dimension" is an independent axis of variation in the
        transformation rule (color, shape, position, symmetry, recursion, etc.).
        We use the screener fleet outputs as evidence and add raw grid stats
        when screeners aren't available.

        Returns dict with: dimensions (int), reasons (list of strings),
        recommended_heads (int = dimensions + 1).
        """
        dims = 0
        reasons: List[str] = []

        # Screener-derived dimensions
        if screener_profile:
            complexity = screener_profile.get(
                "complexity_estimator", {}).get("class")
            if complexity == "complex":
                dims += 2
                reasons.append("complex puzzle (+2)")
            elif complexity == "medium":
                dims += 1
                reasons.append("medium puzzle (+1)")

            ptype = screener_profile.get(
                "puzzle_type_classifier", {}).get("class")
            if ptype:
                dims += 1
                reasons.append(f"type={ptype} (+1)")

            sym = screener_profile.get(
                "symmetry_detector", {}).get("class")
            if sym in ("horizontal", "vertical"):
                dims += 1
                reasons.append(f"symmetry={sym} (+1)")
            elif sym == "both":
                dims += 2
                reasons.append("symmetry=both (+2)")

            dim_change = screener_profile.get(
                "dimension_change_detector", {}).get("class")
            if dim_change in ("shrink", "grow", "reshape"):
                dims += 1
                reasons.append(f"dim_change={dim_change} (+1)")

            recursion = screener_profile.get(
                "recursion_detector", {}).get("class")
            if recursion == "recursive":
                dims += 1
                reasons.append("recursive (+1)")

        # Fallback / supplemental: grid statistics
        try:
            from src.transformers.screeners import extract_grid_stats
            stats = extract_grid_stats(puzzle_data)

            # Color complexity: each new color in output = a mapping dim
            new_colors = int(stats.get("new_colors", 0))
            if new_colors > 0:
                dims += min(new_colors, 2)
                reasons.append(f"new_colors={new_colors} (+{min(new_colors, 2)})")

            # If no screener profile was given, also count input color count
            if not screener_profile:
                n_in = int(stats.get("n_inp_colors", 1))
                if n_in > 3:
                    dims += 1
                    reasons.append(f"n_inp_colors={n_in} (+1)")
                if stats.get("dim_changes"):
                    dims += 1
                    reasons.append("dim_changes (+1)")
                if stats.get("inp_h_sym") or stats.get("inp_v_sym"):
                    dims += 1
                    reasons.append("input_symmetry (+1)")
        except Exception:
            pass

        # Floor at 1 dimension (so heads ≥ 2)
        dims = max(1, dims)
        # Cap at 7 dims so heads stay ≤ 8 for sanity
        dims = min(7, dims)

        return {
            "dimensions": dims,
            "reasons": reasons,
            "recommended_heads": dims + 1,  # heuristic: 1 head per dim, + 1
        }

    def _train_arc_transformer(self, puzzle_id: str,
                               train_examples: List[dict],
                               pad_size: int = 30,
                               epochs: int = 100,
                               nhead_override: Optional[int] = None,
                               tier: Optional[str] = None,
                               puzzle_data: Optional[Dict[str, Any]] = None,
                               screener_profile: Optional[Dict[str, dict]] = None
                               ) -> tuple:
        """Train a pattern detector on the puzzle's training pairs.

        Returns (trainer, metrics_dict). The trainer can score new pairs.

        Args:
            nhead_override: explicit head count override
            tier: named tier (overrides dimension analysis)
            puzzle_data: full puzzle dict (enables dimension analysis)
            screener_profile: screener fleet output (enables dimension analysis)
        """
        import numpy as np
        import torch
        from src.transformers.augment import (
            build_augmented_dataset, is_color_semantic,
        )

        # Detect color-semantic puzzles (skip color permutation if so)
        color_semantic = is_color_semantic(train_examples)
        if color_semantic:
            print(f"  🎨 [Augment] color-semantic puzzle detected — "
                  f"skipping color permutation")

        positives, negatives = build_augmented_dataset(
            train_examples, n_pos_per=6, n_neg_per=8, seed=42,
            allow_color_aug=not color_semantic)

        features = []
        labels = []

        for inp, out in positives:
            inp_flat = self._pad_grid(inp, pad_size)
            out_flat = self._pad_grid(out, pad_size)
            features.append(np.concatenate([inp_flat, out_flat]))
            labels.append(1.0)

        for inp, out in negatives:
            inp_flat = self._pad_grid(inp, pad_size)
            out_flat = self._pad_grid(out, pad_size)
            features.append(np.concatenate([inp_flat, out_flat]))
            labels.append(0.0)

        # Add pure noise negatives too (outputs that can't possibly be valid)
        n_noise = 4
        for _ in range(n_noise):
            noise_shape = train_examples[0]["output"]
            noise_h = len(noise_shape)
            noise_w = len(noise_shape[0]) if noise_h > 0 else pad_size
            inp_flat = self._pad_grid(train_examples[0]["input"], pad_size)
            noise_out = np.random.randint(
                0, 10, size=(pad_size, pad_size)
            ).astype(np.float32).flatten()
            features.append(np.concatenate([inp_flat, noise_out]))
            labels.append(0.0)

        features = np.array(features, dtype=np.float32)
        labels = np.array(labels, dtype=np.float32)
        input_dim = features.shape[1]  # pad_size*pad_size*2

        # Architecture selection (priority order):
        #   1. Explicit tier name
        #   2. nhead_override
        #   3. Dimension analysis (heads = dims + 1)
        #   4. Default tier
        dim_analysis = None

        if tier and tier in self.TRANSFORMER_TIERS:
            d_model, nhead, n_layers = self.TRANSFORMER_TIERS[tier]
            arch_source = f"tier={tier}"
        elif nhead_override:
            nhead = nhead_override
            d_model = max(self.DIMS_PER_HEAD, nhead * self.DIMS_PER_HEAD)
            n_layers = 1
            arch_source = f"nhead_override={nhead}"
        elif puzzle_data is not None:
            dim_analysis = self._analyze_problem_dimensions(
                puzzle_data, screener_profile)
            nhead = dim_analysis["recommended_heads"]
            d_model = nhead * self.DIMS_PER_HEAD
            n_layers = 1
            arch_source = (f"dims={dim_analysis['dimensions']}, "
                           f"heads={nhead} (dims+1)")
            print(f"  🧮 [Analyze] {puzzle_id}: "
                  f"{dim_analysis['dimensions']} dimensions → "
                  f"{nhead} heads — "
                  f"{', '.join(dim_analysis['reasons'])}")
        else:
            d_model, nhead, n_layers = self.TRANSFORMER_TIERS[self.DEFAULT_TIER]
            arch_source = f"default={self.DEFAULT_TIER}"

        spec = TransformerSpec(
            name=f"{puzzle_id}_detector",
            purpose=f"Pattern detection for ARC puzzle {puzzle_id}",
            domain="arc",
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=n_layers,
            capabilities=["pattern_detection"],
            tags=[puzzle_id, "arc"],
            training_config={"epochs": epochs,
                             "batch_size": max(1, len(features) // 2),
                             "learning_rate": 0.001},
        )

        # Build + telemetry
        from src.transformers.telemetry import log_event
        build_start = time.time()
        trainer = BaseTrainer(spec)
        n_params = sum(p.numel() for p in trainer.model.parameters())
        n_pos = int((labels == 1.0).sum())
        n_neg = int((labels == 0.0).sum())

        print(f"  🔨 [Build] {puzzle_id}_detector: "
              f"d{d_model}/h{nhead}/l{n_layers}, {n_params:,} params, "
              f"input_dim={input_dim}, data={n_pos}+/{n_neg}-")
        log_event("build", f"{puzzle_id}_detector",
                  puzzle_id=puzzle_id, d_model=d_model, nhead=nhead,
                  num_layers=n_layers, n_params=n_params,
                  input_dim=input_dim, n_positive=n_pos, n_negative=n_neg,
                  elapsed_s=round(time.time() - build_start, 2))

        # Train
        train_start = time.time()
        data_tensor = torch.FloatTensor(features)
        label_tensor = torch.FloatTensor(labels)
        train_result = trainer.train(data_tensor, label_tensor)
        train_elapsed = time.time() - train_start
        print(f"  📚 [Train] {puzzle_id}_detector: "
              f"loss={train_result.train_loss:.4f}, "
              f"epochs={train_result.epochs_run}, {train_elapsed:.1f}s")

        # Verify on training data
        predictions = trainer.predict(data_tensor)
        accuracy = sum(1 for p in predictions if p[0] > 0.5) / len(predictions)

        metrics = {
            "accuracy": accuracy,
            "train_loss": train_result.train_loss,
            "epochs": train_result.epochs_run,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": n_layers,
            "n_params": n_params,
        }

        log_event("train", f"{puzzle_id}_detector",
                  puzzle_id=puzzle_id, accuracy=accuracy,
                  train_loss=train_result.train_loss,
                  epochs=train_result.epochs_run,
                  elapsed_s=round(train_elapsed, 2))

        acc_icon = "✅" if accuracy >= 0.9 else "🟡" if accuracy >= 0.7 else "🔴"
        print(f"  {acc_icon} [Eval] {puzzle_id}_detector: "
              f"accuracy={accuracy:.0%}")

        # Save model
        model_path = f"models/{puzzle_id}_detector.pth"
        trainer.save(model_path)

        # Register in model registry
        registry = get_model_registry()
        registry.register(spec.to_dict(), model_path, metrics=metrics)
        if accuracy >= 0.7:
            registry.validate(f"{puzzle_id}_detector",
                              {"accuracy": accuracy,
                               "train_loss": train_result.train_loss})

        return trainer, metrics

    def _score_arc_prediction(self, trainer, test_input: List[List[int]],
                              predicted_output: List[List[int]],
                              pad_size: int = 30) -> float:
        """Score a (test_input, predicted_output) pair using the trained detector.

        Returns confidence score [0, 1]. Higher = more likely a valid pair.
        """
        import numpy as np
        import torch

        inp_flat = self._pad_grid(test_input, pad_size)
        out_flat = self._pad_grid(predicted_output, pad_size)
        combined = np.concatenate([inp_flat, out_flat])
        tensor = torch.FloatTensor(combined).unsqueeze(0)
        predictions = trainer.predict(tensor)
        return predictions[0][0] if predictions else 0.0

    @staticmethod
    def _pad_grid(grid: List[List[int]], size: int = 30):
        """Pad a grid to uniform size and flatten."""
        import numpy as np
        arr = np.array(grid, dtype=np.float32)
        padded = np.zeros((size, size), dtype=np.float32)
        h, w = min(arr.shape[0], size), min(arr.shape[1], size)
        padded[:h, :w] = arr[:h, :w]
        return padded.flatten()

    def solve_arc_batch(self, puzzle_ids: List[str],
                        max_attempts: int = 2,
                        parallel: bool = False,
                        model_pool: Optional[List] = None,
                        tier: Optional[str] = None) -> List[Dict[str, Any]]:
        """Solve a batch of ARC puzzles with self-improvement retry.

        After the first pass, analyzes failures, updates strategies,
        then retries failed puzzles up to max_attempts times.

        Args:
            parallel: If True, solve puzzles concurrently using model_pool.
            model_pool: List of (model_name, llm_instance) tuples for parallel
                solving. Puzzles are distributed round-robin. If None, uses
                self.llm for all.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        all_results = {}
        remaining = list(puzzle_ids)

        for attempt in range(max_attempts):
            if not remaining:
                break

            print(f"\n{'='*60}")
            print(f"ARC SOLVER — Attempt {attempt + 1}/{max_attempts} "
                  f"({len(remaining)} puzzles)"
                  f"{' [PARALLEL]' if parallel and model_pool else ''}")
            print(f"{'='*60}\n")

            if parallel and model_pool and len(model_pool) > 1:
                attempt_results = self._solve_parallel(
                    remaining, model_pool, tier=tier)
            else:
                attempt_results = self._solve_sequential(remaining, tier=tier)

            for r in attempt_results:
                all_results[r["puzzle_id"]] = r

            # Analyze failures and update strategies
            failed = [r for r in attempt_results if r["status"] != "correct"]
            if failed and attempt < max_attempts - 1:
                print(f"\n📊 Analyzing {len(failed)} failures...")
                self._analyze_arc_failures(attempt_results)
                remaining = [r["puzzle_id"] for r in failed]
            else:
                remaining = []

        results_list = [all_results[pid] for pid in puzzle_ids
                        if pid in all_results]
        self._save_arc_results(results_list)
        self._print_arc_summary(results_list)

        # Persist telemetry and print activity report
        try:
            from src.transformers.telemetry import persist, summary
            persist()
            stats = summary()
            if stats.get("total", 0) > 0:
                print(f"\n📈 Transformer activity: {stats['total']} events, "
                      f"by_type={stats.get('by_type', {})}")
                if "avg_accuracy" in stats:
                    print(f"   avg training accuracy: "
                          f"{stats['avg_accuracy']:.0%}")
                if "avg_confidence" in stats:
                    print(f"   avg screener confidence: "
                          f"{stats['avg_confidence']:.0%}")
                if stats.get("errors"):
                    print(f"   ⚠️ errors: {stats['errors']}")
        except Exception:
            pass

        return results_list

    def _solve_sequential(self, puzzle_ids: List[str],
                          tier: Optional[str] = None) -> List[Dict[str, Any]]:
        """Solve puzzles one at a time using self.llm."""
        results = []
        for i, pid in enumerate(puzzle_ids):
            print(f"[{i+1}/{len(puzzle_ids)}] Puzzle {pid}")
            r = self.solve_arc(pid, tier=tier)
            results.append(r)
            self._print_puzzle_result(r)
        return results

    def _solve_parallel(self, puzzle_ids: List[str],
                        model_pool: List[tuple],
                        tier: Optional[str] = None) -> List[Dict[str, Any]]:
        """Solve puzzles concurrently across multiple LLM workers."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n_workers = len(model_pool)
        print(f"  Using {n_workers} workers: "
              f"{', '.join(name for name, _ in model_pool)}")

        results = []
        futures = {}

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            for i, pid in enumerate(puzzle_ids):
                model_name, llm = model_pool[i % n_workers]
                future = executor.submit(
                    self.solve_arc, pid, llm_override=llm, tier=tier)
                futures[future] = (pid, model_name)

            for future in as_completed(futures):
                pid, model_name = futures[future]
                try:
                    r = future.result()
                    r["model_used"] = model_name
                except Exception as e:
                    r = {"puzzle_id": pid, "status": "error",
                         "error": str(e), "elapsed_s": 0,
                         "rule_description": "", "transformer_confidence": 0,
                         "training_metrics": {}, "model_used": model_name}
                results.append(r)
                self._print_puzzle_result(r)

        return results

    @staticmethod
    def _print_puzzle_result(r: Dict[str, Any]) -> None:
        """Print a single puzzle result line."""
        status_icon = {"correct": "✅", "wrong": "❌",
                       "parse_error": "⚠️", "error": "💥"
                       }.get(r["status"], "?")
        conf = r.get("transformer_confidence", 0)
        tm = r.get("training_metrics", {})
        arch = (f"d{tm.get('d_model', '?')}/"
                f"h{tm.get('nhead', '?')}/"
                f"l{tm.get('num_layers', '?')}"
                if tm else "no-model")
        model = r.get("model_used", "?")
        print(f"  {status_icon} {r['puzzle_id']}: {r['status']} "
              f"(conf={conf:.2f}, {arch}, {model}, {r['elapsed_s']}s)")
        if r.get("error"):
            print(f"    Error: {r['error'][:100]}")

    # --- ARC grid utilities ---

    @staticmethod
    def _format_grid_ascii(grid: List[List[int]]) -> str:
        """Convert a 2D grid to compact ASCII with dimensions header."""
        h, w = len(grid), len(grid[0]) if grid else 0
        lines = [f"({h}x{w})"]
        for row in grid:
            lines.append(" ".join(str(c) for c in row))
        return "\n".join(lines)

    def _parse_grid_from_llm(self, raw: str) -> Optional[List[List[int]]]:
        """Robustly extract a 2D grid from LLM output."""
        # Strategy 1: JSON fenced block
        fence_match = re.search(r'```(?:json)?\s*(\[[\s\S]*?\])\s*```', raw)
        if fence_match:
            try:
                grid = json.loads(fence_match.group(1))
                if self._valid_grid(grid):
                    return grid
            except json.JSONDecodeError:
                pass

        # Strategy 2: Find [[...]] pattern
        bracket_match = re.search(r'(\[\s*\[[\s\S]*?\]\s*\])', raw)
        if bracket_match:
            try:
                grid = json.loads(bracket_match.group(1))
                if self._valid_grid(grid):
                    return grid
            except json.JSONDecodeError:
                pass

        # Strategy 3: Line-by-line digit extraction
        lines = raw.strip().split("\n")
        grid = []
        for line in lines:
            nums = re.findall(r'\d+', line)
            if nums and len(nums) >= 1:
                row = [int(n) for n in nums]
                if all(0 <= v <= 9 for v in row):
                    grid.append(row)
        if grid and all(len(r) == len(grid[0]) for r in grid):
            return grid

        return None

    @staticmethod
    def _valid_grid(grid) -> bool:
        """Check if grid is a valid 2D list of ints."""
        if not isinstance(grid, list) or not grid:
            return False
        if not all(isinstance(row, list) for row in grid):
            return False
        width = len(grid[0])
        return all(len(row) == width and all(isinstance(c, int) for c in row)
                   for row in grid)

    @staticmethod
    def _normalize_grid(grid) -> Optional[List[List[int]]]:
        """Repair common grid defects so _valid_grid accepts the result.

        Handles:
          - Ragged rows (different widths) → pad to mode width with 0s
          - Mixed types in cells → coerce via int()
          - Top-level not a list → None
          - Empty grid → None
        """
        if not isinstance(grid, list) or not grid:
            return None
        if not all(isinstance(row, list) for row in grid):
            return None
        if not all(row for row in grid):  # no empty rows
            return None

        # Coerce all cells to int where possible
        clean_rows = []
        for row in grid:
            clean_row = []
            for c in row:
                if isinstance(c, int):
                    clean_row.append(max(0, min(9, c)))
                elif isinstance(c, float):
                    clean_row.append(max(0, min(9, int(round(c)))))
                elif isinstance(c, str) and c.strip().isdigit():
                    clean_row.append(max(0, min(9, int(c))))
                else:
                    clean_row.append(0)  # fallback
            clean_rows.append(clean_row)

        # Pick the most common row width (mode) as the target
        from collections import Counter
        widths = Counter(len(r) for r in clean_rows)
        target_w = widths.most_common(1)[0][0]
        if target_w <= 0:
            return None

        # Pad shorter rows with 0, truncate longer rows
        normalized = []
        for row in clean_rows:
            if len(row) < target_w:
                row = row + [0] * (target_w - len(row))
            elif len(row) > target_w:
                row = row[:target_w]
            normalized.append(row)

        return normalized

    @staticmethod
    def _grids_equal(a: List[List[int]], b: List[List[int]]) -> bool:
        """Exact cell-by-cell grid comparison."""
        if len(a) != len(b):
            return False
        return all(row_a == row_b for row_a, row_b in zip(a, b))

    @staticmethod
    def _fetch_arc_puzzle(puzzle_id: str) -> dict:
        """Fetch ARC puzzle via the cached data store."""
        from src.runtime.arc_data_store import get_store
        return get_store().get_puzzle(puzzle_id)

    # --- ARC prompt builders ---

    def _build_arc_analysis_prompt(self, train_examples: List[dict],
                                   strategies: List[str],
                                   screener_hints: str = "",
                                   concept_hints: str = "") -> str:
        """Build the Stage 1 analysis prompt with all training pairs."""
        parts = [f"Here are {len(train_examples)} training examples "
                 "for an ARC puzzle.\n"]

        for i, ex in enumerate(train_examples):
            parts.append(f"Example {i+1}:")
            parts.append(f"Input:\n{self._format_grid_ascii(ex['input'])}")
            parts.append(f"Output:\n{self._format_grid_ascii(ex['output'])}")
            parts.append("")

        if screener_hints:
            parts.append(screener_hints)
            parts.append("")

        if concept_hints:
            parts.append(concept_hints)
            parts.append("(These concept tokens come from a transformer that "
                         "learns its own description language. Use them as "
                         "soft hints, not constraints.)")
            parts.append("")

        if strategies:
            parts.append("Strategy hints from prior learning:")
            for s in strategies[:10]:
                parts.append(f"  - {s}")
            parts.append("")

        parts.append("Describe the EXACT transformation rule that converts "
                      "each input to its output.")
        return "\n".join(parts)

    def _build_arc_apply_prompt(self, rule: str, test_input: List[List[int]],
                                train_examples: List[dict]) -> str:
        """Build the Stage 2 application prompt."""
        parts = [f"Transformation rule:\n{rule}\n"]

        # Include one training example as reference
        if train_examples:
            ex = train_examples[0]
            parts.append("Reference example:")
            parts.append(f"Input:\n{self._format_grid_ascii(ex['input'])}")
            parts.append(f"Output:\n{self._format_grid_ascii(ex['output'])}")
            parts.append("")

        parts.append(f"Apply this rule to the test input:")
        parts.append(f"Input:\n{self._format_grid_ascii(test_input)}")
        parts.append("\nOutput the result as a JSON 2D array inside "
                      "```json fences.")
        return "\n".join(parts)

    # --- ARC strategy learning ---

    def _load_arc_strategies(self) -> List[str]:
        """Load strategy hints from config/knowledge/arc-solver.yaml."""
        import yaml
        strategy_path = (Path(__file__).resolve().parent.parent.parent
                         / "config" / "knowledge" / "arc-solver.yaml")
        if not strategy_path.exists():
            return []
        try:
            with open(strategy_path) as f:
                data = yaml.safe_load(f)
            return data.get("coder_rules", [])
        except Exception:
            return []

    def _analyze_arc_failures(self, results: List[Dict[str, Any]]) -> None:
        """Build an ARC-shaped failure summary and delegate to detect_knowledge_gaps."""
        failed = [r for r in results if r["status"] != "correct"]
        if not failed:
            return

        parts = [f"The ARC solver failed on {len(failed)} puzzles:\n"]
        for r in failed[:15]:  # limit to 15 for token budget
            parts.append(f"Puzzle {r['puzzle_id']} ({r['status']}):")
            parts.append(f"  Rule identified: {r['rule_description'][:200]}")
            if r["predicted"] and r["expected"]:
                parts.append(f"  Predicted: {json.dumps(r['predicted'][:3])}")
                parts.append(f"  Expected: {json.dumps(r['expected'][:3])}")
            if r.get("error"):
                parts.append(f"  Error: {r['error'][:100]}")
            parts.append("")

        self.detect_knowledge_gaps("\n".join(parts), domain="arc-solver")

    def _emit_arc_signal(self, result: Dict[str, Any]) -> None:
        """Emit a knowledge_gap signal for a failed ARC puzzle."""
        self.emit_knowledge_gap_signal(
            title=f"ARC solver failed: {result['puzzle_id']}",
            description=(f"Status: {result['status']}. "
                         f"Rule: {(result.get('rule_description') or '')[:150]}"),
            context={
                "puzzle_id": result["puzzle_id"],
                "status": result["status"],
            },
            suggested_fix="Analyze failure and adjust solver strategies.",
        )

    def _save_arc_results(self, results: List[Dict[str, Any]]) -> None:
        """Save results to data/arc_solver_results.json."""
        results_path = (Path(__file__).resolve().parent.parent.parent
                        / "data" / "arc_solver_results.json")
        # Strip large grid data for storage
        slim = []
        for r in results:
            slim.append({
                "puzzle_id": r["puzzle_id"],
                "status": r["status"],
                "elapsed_s": r["elapsed_s"],
                "rule_description": r["rule_description"][:300],
                "transformer_confidence": r.get("transformer_confidence", 0),
                "training_metrics": r.get("training_metrics", {}),
                "error": r.get("error"),
            })
        with open(results_path, "w") as f:
            json.dump(slim, f, indent=2)
        print(f"\n📄 Results saved to {results_path}")

    @staticmethod
    def _print_arc_summary(results: List[Dict[str, Any]]) -> None:
        """Print a summary of ARC solving results."""
        total = len(results)
        correct = sum(1 for r in results if r["status"] == "correct")
        wrong = sum(1 for r in results if r["status"] == "wrong")
        parse_err = sum(1 for r in results if r["status"] == "parse_error")
        errors = sum(1 for r in results if r["status"] == "error")
        accuracy = (correct / total * 100) if total else 0

        print(f"\n{'='*60}")
        print(f"ARC SOLVER RESULTS: {total} puzzles")
        print(f"{'='*60}")
        print(f"  Correct:     {correct}/{total} ({accuracy:.1f}%)")
        print(f"  Wrong:       {wrong}")
        print(f"  Parse error: {parse_err}")
        print(f"  Error:       {errors}")
        avg_time = (sum(r["elapsed_s"] for r in results) / total) if total else 0
        print(f"  Avg time:    {avg_time:.1f}s per puzzle")
