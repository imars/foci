# src/transformers/validators.py
"""Graded validators for ARC candidate outputs.

Four validators with different inductive biases. Each exposes a common
interface so they can be benchmarked head-to-head by the comparison harness.

    validator.score(predicted, train_examples, test_input) -> float in [0, 1]

1. StructuralScorer      — (re-exports structural_scorer.structural_score)
                            shape/histogram/density/colors/components similarity
                            training-free, graded, fast

2. SelfConsistencyScorer — does the test transformation match training pairs?
                            Computes input→output feature deltas and checks
                            whether (test_input → predicted) has consistent deltas
                            training-free, graded, fast

3. CellLikelihoodScorer  — tiny per-cell model: P(output_cell | input, row, col)
                            Trained once per puzzle on ~27 cell examples
                            graded, needs ~1s training per puzzle

4. EnsembleDetectorScorer — ensemble of N binary pattern detectors with
                            different seeds and negative-sample subsets
                            Mean prediction is more stable than single model
                            ~5s training per puzzle, variance gives uncertainty
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.transformers.structural_scorer import structural_score
from src.transformers.augment import build_augmented_dataset


# ---------------------------------------------------------------------------
# Shared base class
# ---------------------------------------------------------------------------

class BaseValidator:
    """Common interface."""
    name = "base"

    def fit(self, train_examples: List[dict], test_input: List[List[int]]) -> None:
        """Optional training step (called once per puzzle)."""
        pass

    def score(self, predicted: List[List[int]],
              train_examples: List[dict],
              test_input: List[List[int]]) -> float:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Structural (wrapper)
# ---------------------------------------------------------------------------

class StructuralValidator(BaseValidator):
    name = "structural"

    def score(self, predicted, train_examples, test_input):
        return structural_score(predicted, train_examples, test_input)


# ---------------------------------------------------------------------------
# 2. Self-consistency — does the I/O transformation match training?
# ---------------------------------------------------------------------------

def _extract_io_features(inp: List[List[int]],
                          out: List[List[int]]) -> Dict[str, float]:
    """Characterize a single (input, output) transformation."""
    inp_arr = np.array(inp, dtype=np.int64)
    out_arr = np.array(out, dtype=np.int64)
    inp_h, inp_w = inp_arr.shape if inp_arr.ndim == 2 else (0, 0)
    out_h, out_w = out_arr.shape if out_arr.ndim == 2 else (0, 0)

    inp_colors = set(inp_arr.flatten().tolist()) if inp_arr.size else set()
    out_colors = set(out_arr.flatten().tolist()) if out_arr.size else set()

    inp_density = (
        float(np.count_nonzero(inp_arr)) / max(inp_arr.size, 1)
        if inp_arr.size else 0.0
    )
    out_density = (
        float(np.count_nonzero(out_arr)) / max(out_arr.size, 1)
        if out_arr.size else 0.0
    )

    return {
        "h_ratio": out_h / max(inp_h, 1),
        "w_ratio": out_w / max(inp_w, 1),
        "area_ratio": (out_h * out_w) / max(inp_h * inp_w, 1),
        "colors_added": float(len(out_colors - inp_colors)),
        "colors_removed": float(len(inp_colors - out_colors)),
        "colors_preserved": float(len(inp_colors & out_colors)),
        "density_delta": out_density - inp_density,
        "out_density": out_density,
        "n_inp_colors": float(len(inp_colors)),
        "n_out_colors": float(len(out_colors)),
    }


# Tolerance per feature (how much difference counts as "identical")
FEATURE_TOLERANCE = {
    "h_ratio": 0.1,
    "w_ratio": 0.1,
    "area_ratio": 0.2,
    "colors_added": 1.0,
    "colors_removed": 1.0,
    "colors_preserved": 1.0,
    "density_delta": 0.15,
    "out_density": 0.2,
    "n_inp_colors": 1.0,
    "n_out_colors": 1.0,
}


def _row_histograms(grid: List[List[int]]) -> np.ndarray:
    """Return (n_rows, 10) normalized row color histograms."""
    arr = np.array(grid, dtype=np.int64)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((0, 10), dtype=np.float32)
    h, w = arr.shape
    hist = np.zeros((h, 10), dtype=np.float32)
    for r in range(h):
        for c in arr[r]:
            if 0 <= c <= 9:
                hist[r, c] += 1
        if w > 0:
            hist[r] /= w
    return hist


def _col_histograms(grid: List[List[int]]) -> np.ndarray:
    """Return (n_cols, 10) normalized column color histograms."""
    arr = np.array(grid, dtype=np.int64)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((0, 10), dtype=np.float32)
    return _row_histograms(arr.T.tolist())


def _border_histogram(grid: List[List[int]]) -> np.ndarray:
    """10-dim histogram of the border (perimeter) cells only."""
    arr = np.array(grid, dtype=np.int64)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros(10, dtype=np.float32)
    h, w = arr.shape
    border_cells = []
    if h >= 1 and w >= 1:
        border_cells.extend(arr[0].tolist())   # top
        if h > 1:
            border_cells.extend(arr[-1].tolist())  # bottom
        if h > 2:
            border_cells.extend(arr[1:-1, 0].tolist())   # left
            if w > 1:
                border_cells.extend(arr[1:-1, -1].tolist())  # right
    hist = np.zeros(10, dtype=np.float32)
    for c in border_cells:
        if 0 <= c <= 9:
            hist[c] += 1
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def _bigram_histogram(grid: List[List[int]]) -> np.ndarray:
    """100-dim histogram of horizontal and vertical color bigrams."""
    arr = np.array(grid, dtype=np.int64)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros(100, dtype=np.float32)
    h, w = arr.shape
    hist = np.zeros(100, dtype=np.float32)
    for r in range(h):
        for c in range(w - 1):
            a, b = arr[r, c], arr[r, c + 1]
            if 0 <= a <= 9 and 0 <= b <= 9:
                hist[a * 10 + b] += 1
    for r in range(h - 1):
        for c in range(w):
            a, b = arr[r, c], arr[r + 1, c]
            if 0 <= a <= 9 and 0 <= b <= 9:
                hist[a * 10 + b] += 1
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0 if (na < 1e-9 and nb < 1e-9) else 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _histogram_set_similarity(pred_hists: np.ndarray,
                                avg_train_hists: np.ndarray) -> float:
    """Average cosine similarity between a set of histograms and a reference set.

    For row/column histograms: align on the shorter dimension and average
    the per-row (per-col) cosine similarities.
    """
    if pred_hists.size == 0 or avg_train_hists.size == 0:
        return 0.5
    n = min(pred_hists.shape[0], avg_train_hists.shape[0])
    if n == 0:
        return 0.5
    sims = [_cosine(pred_hists[i], avg_train_hists[i]) for i in range(n)]
    return float(np.mean(sims))


def _hist_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise histogram delta, padded to match shape."""
    if a.shape == b.shape:
        return a - b
    # Align on first dim
    n = min(a.shape[0], b.shape[0]) if a.ndim > 1 else 0
    if n > 0:
        return a[:n] - b[:n]
    return np.zeros_like(a if a.size else b)


def _change_count(inp: List[List[int]], out: List[List[int]]) -> float:
    """Count cells that differ between aligned input and output.

    When shapes differ, compare at the min shape intersection.
    Returns raw count (not normalized).
    """
    inp_arr = np.array(inp, dtype=np.int64) if inp else np.zeros((0, 0))
    out_arr = np.array(out, dtype=np.int64) if out else np.zeros((0, 0))
    if inp_arr.size == 0 or out_arr.size == 0:
        return 0.0
    h = min(inp_arr.shape[0], out_arr.shape[0])
    w = min(inp_arr.shape[1], out_arr.shape[1])
    if h == 0 or w == 0:
        return 0.0
    return float(np.sum(inp_arr[:h, :w] != out_arr[:h, :w]))


def _non_zero_ratio(grid: List[List[int]]) -> float:
    arr = np.array(grid, dtype=np.int64) if grid else np.zeros((0, 0))
    return float(np.count_nonzero(arr)) / max(arr.size, 1)


def score_change_ratio(predicted: List[List[int]],
                        train_examples: List[dict],
                        test_input: List[List[int]]) -> float:
    """Delta feature: does the (test→pred) change FRACTION match training?

    Normalizes by grid area so big grids don't dominate. Compares the
    fraction of cells that differ between input and output.

    Hard-penalizes predictions that don't change the input at all when
    training pairs always do — this is the common "LLM returns test_input"
    failure mode.
    """
    def ratio(inp, out):
        inp_arr = np.array(inp, dtype=np.int64) if inp else np.zeros((0, 0))
        out_arr = np.array(out, dtype=np.int64) if out else np.zeros((0, 0))
        if inp_arr.size == 0 or out_arr.size == 0:
            return 0.0
        h = min(inp_arr.shape[0], out_arr.shape[0])
        w = min(inp_arr.shape[1], out_arr.shape[1])
        if h == 0 or w == 0:
            return 0.0
        return float(np.sum(inp_arr[:h, :w] != out_arr[:h, :w])) / max(h * w, 1)

    train_ratios = [ratio(e["input"], e["output"]) for e in train_examples]
    if not train_ratios:
        return 0.5
    avg = float(np.mean(train_ratios))
    pred_ratio = ratio(test_input, predicted)

    # Hard penalty for "no deviation" when training clearly deviates.
    # The common LLM failure mode is returning test_input unchanged or
    # nearly so. Training pairs with ≥5% cell change rule this out.
    if pred_ratio < 0.01 and avg >= 0.05:
        return 0.0

    return max(0.0, 1.0 - abs(pred_ratio - avg))


def score_non_zero_delta(predicted: List[List[int]],
                          train_examples: List[dict],
                          test_input: List[List[int]]) -> float:
    """Delta feature: does (test→pred) non-zero fill change match training?

    Training pairs have a specific pattern of how non-zero cell count
    changes from input to output. Check if the prediction follows it.
    """
    def delta(inp, out):
        return _non_zero_ratio(out) - _non_zero_ratio(inp)

    train_deltas = [delta(e["input"], e["output"]) for e in train_examples]
    if not train_deltas:
        return 0.5
    avg = float(np.mean(train_deltas))
    pred_delta = delta(test_input, predicted)
    return max(0.0, 1.0 - abs(pred_delta - avg))


def score_position_map(predicted: List[List[int]],
                        train_examples: List[dict],
                        test_input: List[List[int]]) -> float:
    """Per-position mapping: for each (r, c), look at what training pairs
    did to the cell — if the mapping (input_val → output_val) is consistent
    across training, check whether the prediction applies that same
    mapping to the test input's value at (r, c).

    Rewards predictions that follow position-specific rules the training
    establishes, regardless of absolute color identity.
    """
    if not predicted or not predicted[0] or not test_input:
        return 0.5

    # Align on minimum shape
    min_h = min((len(e["input"]) for e in train_examples), default=0)
    min_h = min(min_h, len(test_input), len(predicted))
    min_w_train = min(
        (len(e["input"][0]) if e["input"] else 0 for e in train_examples),
        default=0,
    )
    min_w = min(
        min_w_train,
        len(test_input[0]) if test_input else 0,
        len(predicted[0]) if predicted[0] else 0,
    )
    if min_h == 0 or min_w == 0:
        return 0.5

    # Build per-position mapping table from training pairs.
    # For each (r, c), mapping[(r,c)] = {input_val: Counter of output_vals}
    from collections import Counter, defaultdict
    position_maps: Dict[Tuple[int, int], Dict[int, Counter]] = defaultdict(
        lambda: defaultdict(Counter))

    for ex in train_examples:
        inp = np.array(ex["input"], dtype=np.int64)
        out = np.array(ex["output"], dtype=np.int64)
        h = min(inp.shape[0], out.shape[0], min_h)
        w = min(inp.shape[1], out.shape[1], min_w)
        for r in range(h):
            for c in range(w):
                position_maps[(r, c)][int(inp[r, c])][int(out[r, c])] += 1

    # Score: for each position in the test grid, find the most-common
    # output given test_input[r,c] at that position; check if prediction
    # matches.
    matching = 0
    informative = 0
    for r in range(min_h):
        for c in range(min_w):
            inp_val = test_input[r][c]
            pos_map = position_maps.get((r, c))
            if not pos_map or inp_val not in pos_map:
                continue  # no data for this position+input
            expected_counter = pos_map[inp_val]
            if not expected_counter:
                continue
            informative += 1
            expected_val = expected_counter.most_common(1)[0][0]
            if predicted[r][c] == expected_val:
                matching += 1

    if informative == 0:
        return 0.5
    return matching / informative


def score_change_locus(predicted: List[List[int]],
                        train_examples: List[dict],
                        test_input: List[List[int]]) -> float:
    """Delta feature: where do changes happen?

    For each training pair, build a binary mask of which cells change
    (input[r,c] != output[r,c]). Average the masks to get a "change
    frequency map". Then score the prediction by how well its change
    mask aligns with the average.
    """
    if not predicted or not predicted[0] or not test_input:
        return 0.5

    # Build training change masks, aligned on the min shape across
    # BOTH inputs AND outputs of every training example — otherwise
    # examples with mismatched in/out shapes produce differently-sized
    # masks and np.mean blows up with "inhomogeneous shape".
    try:
        min_h = min(
            min(len(e["input"]), len(e["output"]))
            for e in train_examples
            if e.get("input") and e.get("output")
        )
        min_w = min(
            min(len(e["input"][0]) if e["input"] else 0,
                len(e["output"][0]) if e["output"] else 0)
            for e in train_examples
            if e.get("input") and e.get("output")
        )
    except ValueError:
        return 0.5
    if min_h == 0 or min_w == 0:
        return 0.5

    train_masks = []
    for ex in train_examples:
        inp = np.array(ex["input"], dtype=np.int64)
        out = np.array(ex["output"], dtype=np.int64)
        h = min(inp.shape[0], out.shape[0], min_h)
        w = min(inp.shape[1], out.shape[1], min_w)
        if h == 0 or w == 0:
            continue
        mask = (inp[:h, :w] != out[:h, :w]).astype(np.float32)
        # Defensive: enforce the target (min_h, min_w) so every mask
        # in train_masks is guaranteed to share one shape.
        if mask.shape != (min_h, min_w):
            mask = mask[:min_h, :min_w]
        train_masks.append(mask)

    if not train_masks:
        return 0.5
    # Filter any residual mismatches (shouldn't happen, but be paranoid).
    target_shape = train_masks[0].shape
    train_masks = [m for m in train_masks if m.shape == target_shape]
    if not train_masks:
        return 0.5

    # Average training change mask (same shape, shrunk to min)
    avg_mask = np.mean(train_masks, axis=0)

    # Prediction change mask, aligned on same dims
    test_arr = np.array(test_input, dtype=np.int64)
    pred_arr = np.array(predicted, dtype=np.int64)
    ph = min(test_arr.shape[0], pred_arr.shape[0], min_h)
    pw = min(test_arr.shape[1], pred_arr.shape[1], min_w)
    if ph == 0 or pw == 0:
        return 0.5
    pred_mask = (test_arr[:ph, :pw] != pred_arr[:ph, :pw]).astype(np.float32)

    # Align both to (ph, pw) — avg_mask might be bigger
    avg_cropped = avg_mask[:ph, :pw]
    if avg_cropped.shape != pred_mask.shape:
        return 0.5

    # Cosine similarity between the masks
    return _cosine(pred_mask.flatten(), avg_cropped.flatten())


def cell_level_score(predicted: List[List[int]],
                      train_examples: List[dict],
                      test_input: List[List[int]]) -> Dict[str, float]:
    """Cell-level DELTA features + new sensitivity features.

    Combines 4 delta features (transformation match) with 3 new
    sensitivity features that help distinguish local optima from
    correct answers.

    Returns 7 sub-scores in [0, 1]:
      row_delta:      row-histogram delta similarity
      col_delta:      column-histogram delta similarity
      border_delta:   border-histogram delta similarity
      bigram_delta:   bigram-histogram delta similarity
      change_ratio:   fraction of changed cells matches training pattern
      non_zero_delta: delta in non-background fill matches training
      change_locus:   where changes happen matches training change mask
    """
    if not predicted or not predicted[0] or not train_examples:
        return {"row_delta": 0.5, "col_delta": 0.5,
                "border_delta": 0.5, "bigram_delta": 0.5}

    # 1. Row histogram delta — one vector per (inp → out) transformation
    #    Flatten to (n_rows * 10) for a fixed comparison target
    def grid_vec(grid, fn, target_len):
        hists = fn(grid)
        flat = hists.flatten()
        if flat.size < target_len:
            flat = np.concatenate([flat, np.zeros(target_len - flat.size)])
        elif flat.size > target_len:
            flat = flat[:target_len]
        return flat

    # Per-feature delta = out_vec - inp_vec
    def transformation_delta(inp_grid, out_grid, fn, target_len):
        inp_vec = grid_vec(inp_grid, fn, target_len)
        out_vec = grid_vec(out_grid, fn, target_len)
        return out_vec - inp_vec

    def compare_deltas(name, fn, target_len):
        train_deltas = [
            transformation_delta(e["input"], e["output"], fn, target_len)
            for e in train_examples
        ]
        test_delta = transformation_delta(
            test_input, predicted, fn, target_len)
        avg_train_delta = np.mean(train_deltas, axis=0)
        return _cosine(test_delta, avg_train_delta)

    # Row deltas — fix to 30 rows × 10 colors = 300 dim
    row_score = compare_deltas("row", _row_histograms, 300)
    col_score = compare_deltas("col", _col_histograms, 300)

    # Border delta — fixed 10 dim
    def _border_fn(g):
        return _border_histogram(g).reshape(1, -1)
    border_score = compare_deltas("border", _border_fn, 10)

    # Bigram delta — fixed 100 dim
    def _bigram_fn(g):
        return _bigram_histogram(g).reshape(1, -1)
    bigram_score = compare_deltas("bigram", _bigram_fn, 100)

    # Delta-based sensitivity features (transformation-aware)
    change_score = score_change_ratio(
        predicted, train_examples, test_input)
    nonzero_score = score_non_zero_delta(
        predicted, train_examples, test_input)
    locus_score = score_change_locus(
        predicted, train_examples, test_input)
    # Per-position mapping from training pairs
    posmap_score = score_position_map(
        predicted, train_examples, test_input)

    return {
        "row_delta": row_score,
        "col_delta": col_score,
        "border_delta": border_score,
        "bigram_delta": bigram_score,
        "change_ratio": change_score,
        "non_zero_delta": nonzero_score,
        "change_locus": locus_score,
        "position_map": posmap_score,
    }


# ---------------------------------------------------------------------------
# Dynamic weight profiles — choose validator weighting by puzzle type
# ---------------------------------------------------------------------------

# Rule-based profiles. Key = screener puzzle_type class, value = weights
# that control how aggregate vs cell-level features combine AND how
# individual cell sub-features are weighted within the cell bundle.
DEFAULT_PROFILE = {
    "agg_weight": 0.7,
    "cell_weight": 0.3,
    "cell_sub_weights": None,  # None = equal weighting
}

WEIGHT_PROFILES: Dict[str, Dict[str, Any]] = {
    # color_map puzzles: rule is about color transformations at specific
    # positions. Cell-level position_map and change_locus dominate.
    "color_map": {
        "agg_weight": 0.4,
        "cell_weight": 0.6,
        "cell_sub_weights": {
            "position_map": 0.30,
            "change_locus": 0.20,
            "change_ratio": 0.15,
            "row_delta": 0.10,
            "col_delta": 0.10,
            "bigram_delta": 0.05,
            "non_zero_delta": 0.05,
            "border_delta": 0.05,
        },
    },
    # spatial puzzles: rotation, reflection, translation. Row/col deltas
    # matter more than exact position match.
    "spatial": {
        "agg_weight": 0.5,
        "cell_weight": 0.5,
        "cell_sub_weights": {
            "row_delta": 0.20,
            "col_delta": 0.20,
            "bigram_delta": 0.15,
            "change_locus": 0.15,
            "change_ratio": 0.10,
            "position_map": 0.10,
            "border_delta": 0.05,
            "non_zero_delta": 0.05,
        },
    },
    # extraction puzzles: output is a sub-region. Shape and density
    # matter most; cell-level is less reliable on different shapes.
    "extraction": {
        "agg_weight": 0.8,
        "cell_weight": 0.2,
        "cell_sub_weights": None,
    },
    # pattern_fill: filling gaps with a pattern. Non-zero density and
    # position mapping are key.
    "pattern_fill": {
        "agg_weight": 0.4,
        "cell_weight": 0.6,
        "cell_sub_weights": {
            "position_map": 0.25,
            "non_zero_delta": 0.20,
            "change_locus": 0.15,
            "change_ratio": 0.10,
            "row_delta": 0.10,
            "col_delta": 0.10,
            "bigram_delta": 0.05,
            "border_delta": 0.05,
        },
    },
    # object_manip: broad catch-all, slightly cell-heavy
    "object_manip": {
        "agg_weight": 0.5,
        "cell_weight": 0.5,
        "cell_sub_weights": None,
    },
}


# ---------------------------------------------------------------------------
# Feedback-driven weight learning
# ---------------------------------------------------------------------------

WEIGHTS_PATH = Path("data/validator_weights.json")


def load_learned_weights() -> Dict[str, Dict[str, float]]:
    """Load feedback-learned weights, grouped by puzzle type."""
    if not WEIGHTS_PATH.exists():
        return {}
    try:
        with open(WEIGHTS_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def save_learned_weights(weights: Dict[str, Dict[str, float]]) -> None:
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(WEIGHTS_PATH, "w") as f:
        json.dump(weights, f, indent=2)


def record_solve_outcome(puzzle_type: str,
                          correct: bool,
                          best_breakdown: Dict[str, float]) -> None:
    """Append a solve outcome to the feedback log so future runs can
    learn which features correlate with correctness.

    Stores running counts of (correct, incorrect) observations per
    (puzzle_type, feature_name) and the mean score on correct vs
    incorrect predictions.
    """
    data = load_learned_weights()
    ptype_data = data.setdefault(puzzle_type, {
        "n_correct": 0,
        "n_wrong": 0,
        "feature_stats": {},  # feature → {correct_sum, correct_n, wrong_sum, wrong_n}
    })

    if correct:
        ptype_data["n_correct"] += 1
    else:
        ptype_data["n_wrong"] += 1

    stats = ptype_data["feature_stats"]
    for feature, score in best_breakdown.items():
        if not isinstance(score, (int, float)):
            continue
        fstat = stats.setdefault(feature, {
            "correct_sum": 0.0, "correct_n": 0,
            "wrong_sum": 0.0, "wrong_n": 0,
        })
        if correct:
            fstat["correct_sum"] += score
            fstat["correct_n"] += 1
        else:
            fstat["wrong_sum"] += score
            fstat["wrong_n"] += 1

    save_learned_weights(data)


def get_profile(puzzle_type: Optional[str] = None,
                feedback_enabled: bool = True) -> Dict[str, Any]:
    """Return weight profile for the puzzle type.

    Priority:
      1. Feedback-learned weights (if ≥ 5 observations for this type)
      2. Rule-based WEIGHT_PROFILES lookup
      3. DEFAULT_PROFILE
    """
    if puzzle_type is None:
        return DEFAULT_PROFILE

    # Try feedback-learned
    if feedback_enabled:
        learned = load_learned_weights().get(puzzle_type)
        if learned and (learned.get("n_correct", 0) +
                        learned.get("n_wrong", 0)) >= 5:
            derived = _derive_weights_from_feedback(learned)
            if derived:
                return derived

    # Rule-based
    return WEIGHT_PROFILES.get(puzzle_type, DEFAULT_PROFILE)


def _derive_weights_from_feedback(learned: Dict[str, Any]
                                    ) -> Optional[Dict[str, Any]]:
    """Compute feature weights from correct-vs-wrong score separation.

    A feature whose mean on correct predictions is much higher than its
    mean on wrong predictions is a good discriminator and should be
    weighted higher.
    """
    stats = learned.get("feature_stats", {})
    if not stats:
        return None

    separations = {}
    for feature, s in stats.items():
        cn = s.get("correct_n", 0)
        wn = s.get("wrong_n", 0)
        if cn == 0 or wn == 0:
            continue
        c_mean = s.get("correct_sum", 0.0) / cn
        w_mean = s.get("wrong_sum", 0.0) / wn
        separations[feature] = max(0.0, c_mean - w_mean)

    if not separations:
        return None

    # Only derive cell_sub_weights; keep agg_weight/cell_weight from
    # rule-based DEFAULT_PROFILE
    cell_features = [f for f in separations if not f.startswith("agg")]
    total = sum(separations[f] for f in cell_features)
    if total <= 0:
        return None

    sub_weights = {f: separations[f] / total for f in cell_features}
    return {
        "agg_weight": DEFAULT_PROFILE["agg_weight"],
        "cell_weight": DEFAULT_PROFILE["cell_weight"],
        "cell_sub_weights": sub_weights,
        "_source": "feedback",
    }


class SelfConsistencyValidator(BaseValidator):
    """Self-consistency scorer — delta features + dynamic weighting.

    Composite weights are selected via get_profile() which looks at:
      1. Feedback-learned weights (when ≥5 solves on this puzzle type)
      2. Rule-based profile for the puzzle type
      3. Default 70/30 weighting
    """
    name = "self_consistency"

    AGG_WEIGHT = 0.7    # default, overridden by profile
    CELL_WEIGHT = 0.3

    def __init__(self, puzzle_type: Optional[str] = None,
                 profile: Optional[Dict[str, Any]] = None):
        """Initialize with an optional puzzle type for profile selection.

        If profile is explicit, it overrides puzzle_type lookup.
        """
        if profile is not None:
            self.profile = profile
        elif puzzle_type is not None:
            self.profile = get_profile(puzzle_type)
        else:
            self.profile = DEFAULT_PROFILE

    def score(self, predicted, train_examples, test_input):
        if not predicted or not predicted[0]:
            return 0.0

        # Aggregate (transformation) features
        train_feats = [
            _extract_io_features(e["input"], e["output"])
            for e in train_examples
        ]
        test_feats = _extract_io_features(test_input, predicted)

        avg_train = {
            k: float(np.mean([tf[k] for tf in train_feats]))
            for k in test_feats
        }

        agg_subs = []
        for key, val in test_feats.items():
            diff = abs(val - avg_train[key])
            tol = FEATURE_TOLERANCE.get(key, 1.0)
            s = max(0.0, 1.0 - diff / (tol + 1e-6))
            agg_subs.append(min(s, 1.0))
        agg_score = float(np.mean(agg_subs)) if agg_subs else 0.0

        # Cell-level DELTA features with optional per-sub weighting
        cell_subs = cell_level_score(predicted, train_examples, test_input)
        sub_weights = self.profile.get("cell_sub_weights")
        if sub_weights:
            total_w = sum(sub_weights.get(k, 0) for k in cell_subs)
            if total_w > 0:
                cell_score = sum(
                    sub_weights.get(k, 0) * cell_subs[k]
                    for k in cell_subs
                ) / total_w
            else:
                cell_score = float(np.mean(list(cell_subs.values())))
        else:
            cell_score = float(np.mean(list(cell_subs.values())))

        agg_w = self.profile.get("agg_weight", self.AGG_WEIGHT)
        cell_w = self.profile.get("cell_weight", self.CELL_WEIGHT)
        combined = agg_w * agg_score + cell_w * cell_score
        return float(combined)

    def score_with_breakdown(self, predicted, train_examples,
                              test_input) -> Tuple[float, Dict[str, float]]:
        """Return (total, breakdown) for debugging / telemetry."""
        if not predicted or not predicted[0]:
            return 0.0, {}

        train_feats = [
            _extract_io_features(e["input"], e["output"])
            for e in train_examples
        ]
        test_feats = _extract_io_features(test_input, predicted)
        avg_train = {
            k: float(np.mean([tf[k] for tf in train_feats]))
            for k in test_feats
        }
        agg_breakdown = {}
        for key, val in test_feats.items():
            diff = abs(val - avg_train[key])
            tol = FEATURE_TOLERANCE.get(key, 1.0)
            agg_breakdown[key] = round(
                max(0.0, min(1.0, 1.0 - diff / (tol + 1e-6))), 3)
        agg_score = float(np.mean(list(agg_breakdown.values())))

        cell_breakdown = cell_level_score(
            predicted, train_examples, test_input)
        cell_breakdown = {k: round(v, 3) for k, v in cell_breakdown.items()}

        sub_weights = self.profile.get("cell_sub_weights")
        if sub_weights:
            total_w = sum(sub_weights.get(k, 0) for k in cell_breakdown)
            if total_w > 0:
                cell_score = sum(
                    sub_weights.get(k, 0) * cell_breakdown[k]
                    for k in cell_breakdown
                ) / total_w
            else:
                cell_score = float(np.mean(list(cell_breakdown.values())))
        else:
            cell_score = float(np.mean(list(cell_breakdown.values())))

        agg_w = self.profile.get("agg_weight", self.AGG_WEIGHT)
        cell_w = self.profile.get("cell_weight", self.CELL_WEIGHT)
        combined = agg_w * agg_score + cell_w * cell_score

        breakdown = {
            "agg": round(agg_score, 3),
            "cell": round(cell_score, 3),
            **{f"agg.{k}": v for k, v in agg_breakdown.items()},
            **{f"cell.{k}": v for k, v in cell_breakdown.items()},
        }
        return float(combined), breakdown


# ---------------------------------------------------------------------------
# 3. Per-cell likelihood model
# ---------------------------------------------------------------------------

PAD_SIZE_CL = 30


def _pad_grid_flat(grid, size=PAD_SIZE_CL):
    arr = np.array(grid, dtype=np.float32)
    padded = np.zeros((size, size), dtype=np.float32)
    h, w = min(arr.shape[0], size), min(arr.shape[1], size)
    padded[:h, :w] = arr[:h, :w]
    return padded.flatten()


class CellLikelihoodValidator(BaseValidator):
    """Trains an MLP to predict each output cell given input + position.

    Uses pure PyTorch without going through BaseTrainer.

    Args:
        hidden: hidden layer size (default 32 = tiny)
        n_layers: number of hidden layers (default 1)
        epochs: training epochs (default 80)
    """
    name = "cell_likelihood"

    def __init__(self, hidden: int = 32, n_layers: int = 1,
                 epochs: int = 80):
        self._model = None
        self._device = None
        self.hidden = hidden
        self.n_layers = n_layers
        self.epochs = epochs

    def fit(self, train_examples, test_input):
        import torch
        import torch.nn as nn

        self._device = torch.device("cpu")
        features = []
        labels = []
        for ex in train_examples:
            inp_flat = _pad_grid_flat(ex["input"])
            out = np.array(ex["output"], dtype=np.int64)
            h, w = out.shape
            for r in range(h):
                for c in range(w):
                    pos = np.array([r / PAD_SIZE_CL,
                                    c / PAD_SIZE_CL], dtype=np.float32)
                    features.append(np.concatenate([inp_flat, pos]))
                    labels.append(int(out[r, c]))
        if not features:
            return
        X = torch.FloatTensor(np.stack(features)).to(self._device)
        y = torch.LongTensor(labels).to(self._device)

        input_dim = X.shape[1]
        # Build configurable MLP stack
        layers = [nn.Linear(input_dim, self.hidden), nn.ReLU()]
        for _ in range(self.n_layers - 1):
            layers += [nn.Linear(self.hidden, self.hidden), nn.ReLU()]
        layers += [nn.Linear(self.hidden, 10)]
        self._model = nn.Sequential(*layers).to(self._device)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=5e-3)
        criterion = nn.CrossEntropyLoss()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self._model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    def score(self, predicted, train_examples, test_input):
        import torch
        import torch.nn.functional as F

        if self._model is None:
            self.fit(train_examples, test_input)
        if self._model is None or not predicted or not predicted[0]:
            return 0.0

        inp_flat = _pad_grid_flat(test_input)
        pred_arr = np.array(predicted, dtype=np.int64)
        h, w = pred_arr.shape
        if h == 0 or w == 0:
            return 0.0

        features = []
        targets = []
        for r in range(h):
            for c in range(w):
                pos = np.array([r / PAD_SIZE_CL,
                                c / PAD_SIZE_CL], dtype=np.float32)
                features.append(np.concatenate([inp_flat, pos]))
                targets.append(int(pred_arr[r, c]))

        X = torch.FloatTensor(np.stack(features)).to(self._device)
        y = torch.LongTensor(targets).to(self._device)

        self._model.eval()
        with torch.no_grad():
            logits = self._model(X)
            # Top-1 accuracy: fraction of cells where the model's argmax
            # matches the candidate's cell value. More robust than log-prob
            # (which collapses on novel colors) and naturally in [0, 1].
            preds = logits.argmax(dim=-1)
            correct = (preds == y).float().mean().item()
        return float(correct)


# ---------------------------------------------------------------------------
# 4. Ensemble of binary detectors
# ---------------------------------------------------------------------------

class EnsembleDetectorValidator(BaseValidator):
    """Trains N binary pattern detectors with different seeds.

    Mean of their predictions is the score; variance measures uncertainty.
    Reuses build_augmented_dataset (with safe color-semantic gating).

    Args:
        n_models: ensemble size (default 5)
        d_model: transformer hidden dim (default 32 = tiny)
        nhead: attention heads
        num_layers: transformer layers
        epochs: training epochs per model
    """
    name = "ensemble"

    def __init__(self, n_models: int = 5, pad_size: int = 30,
                 d_model: int = 32, nhead: int = 2, num_layers: int = 1,
                 epochs: int = 60):
        self.n_models = n_models
        self.pad_size = pad_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.epochs = epochs
        self._trainers = []

    def _pad(self, grid):
        arr = np.array(grid, dtype=np.float32)
        padded = np.zeros((self.pad_size, self.pad_size), dtype=np.float32)
        h, w = min(arr.shape[0], self.pad_size), min(arr.shape[1], self.pad_size)
        padded[:h, :w] = arr[:h, :w]
        return padded.flatten()

    def fit(self, train_examples, test_input):
        import torch
        from src.transformers.base import TransformerSpec, BaseTrainer

        self._trainers = []
        positives, negatives = build_augmented_dataset(
            train_examples, n_pos_per=6, n_neg_per=8, seed=42)

        features = []
        labels = []
        for inp, out in positives:
            features.append(np.concatenate([self._pad(inp), self._pad(out)]))
            labels.append(1.0)
        for inp, out in negatives:
            features.append(np.concatenate([self._pad(inp), self._pad(out)]))
            labels.append(0.0)

        X = np.array(features, dtype=np.float32)
        y = np.array(labels, dtype=np.float32)

        for i in range(self.n_models):
            np.random.seed(i * 17 + 3)
            # Shuffle per model for mini-batch diversity
            perm = np.random.permutation(len(X))
            X_i = X[perm]
            y_i = y[perm]

            spec = TransformerSpec(
                name=f"ensemble_{i}",
                purpose="pattern detection",
                domain="arc",
                input_dim=X_i.shape[1],
                d_model=self.d_model, nhead=self.nhead,
                num_layers=self.num_layers,
                training_config={"epochs": self.epochs, "batch_size": 8,
                                 "learning_rate": 0.001},
            )
            trainer = BaseTrainer(spec)
            trainer.train(torch.FloatTensor(X_i),
                          torch.FloatTensor(y_i))
            self._trainers.append(trainer)

    def score(self, predicted, train_examples, test_input):
        import torch

        if not self._trainers:
            self.fit(train_examples, test_input)
        if not predicted or not predicted[0]:
            return 0.0

        combined = np.concatenate(
            [self._pad(test_input), self._pad(predicted)])
        tensor = torch.FloatTensor(combined).unsqueeze(0)

        preds = []
        for trainer in self._trainers:
            out = trainer.predict(tensor)
            if out:
                preds.append(float(out[0][0]))
        if not preds:
            return 0.0
        return float(np.mean(preds))

    def uncertainty(self, predicted, train_examples, test_input) -> float:
        """Variance across ensemble members (higher = more uncertain)."""
        import torch
        if not self._trainers:
            self.fit(train_examples, test_input)
        if not predicted:
            return 1.0
        combined = np.concatenate(
            [self._pad(test_input), self._pad(predicted)])
        tensor = torch.FloatTensor(combined).unsqueeze(0)
        preds = []
        for trainer in self._trainers:
            out = trainer.predict(tensor)
            if out:
                preds.append(float(out[0][0]))
        return float(np.std(preds)) if preds else 1.0


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

VALIDATOR_CLASSES = {
    "structural": StructuralValidator,
    "self_consistency": SelfConsistencyValidator,
    "cell_likelihood": CellLikelihoodValidator,
    "ensemble": EnsembleDetectorValidator,
}


def get_validator(name: str) -> BaseValidator:
    if name not in VALIDATOR_CLASSES:
        raise ValueError(f"Unknown validator: {name}")
    return VALIDATOR_CLASSES[name]()
