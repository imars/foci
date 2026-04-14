# src/transformers/structural_scorer.py
"""Structural similarity scorer — training-free, graded validator for ARC.

Replaces (or complements) the per-puzzle binary detector with a continuous
0-1 score based on how structurally similar a predicted output is to the
puzzle's training outputs. No ML training needed.

The iterative solver uses this to hill-climb: the LLM gets a smooth
gradient instead of a saturated binary signal.

Features compared:
  1. Shape match (dimensions respecting the inferred shape rule)
  2. Color histogram (cosine similarity to training output distribution)
  3. Density (non-background fraction)
  4. Distinct color count
  5. Connected component count (via simple flood-fill)

Each sub-score is in [0, 1]; the final score is a weighted mean.
"""
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Shape rule inference
# ---------------------------------------------------------------------------

def infer_output_shape(train_examples: List[dict],
                       test_input: List[List[int]]
                       ) -> Optional[Tuple[int, int]]:
    """Infer the expected output shape from the training pattern.

    Returns None if the rule is unclear (no penalty in that case).
    """
    inp_shapes = [(len(e["input"]), len(e["input"][0])) for e in train_examples]
    out_shapes = [(len(e["output"]), len(e["output"][0])) for e in train_examples]
    test_h, test_w = len(test_input), len(test_input[0])

    # Rule 1: output == input (same size)
    if all(i == o for i, o in zip(inp_shapes, out_shapes)):
        return (test_h, test_w)

    # Rule 2: fixed output size regardless of input
    if len(set(out_shapes)) == 1:
        return out_shapes[0]

    # Rule 3: proportional scaling
    ratios = []
    for (ih, iw), (oh, ow) in zip(inp_shapes, out_shapes):
        if ih > 0 and iw > 0:
            ratios.append((oh / ih, ow / iw))
    if ratios and all(abs(r[0] - ratios[0][0]) < 1e-6 and
                      abs(r[1] - ratios[0][1]) < 1e-6 for r in ratios):
        rh, rw = ratios[0]
        return (max(1, int(round(test_h * rh))),
                max(1, int(round(test_w * rw))))

    return None


# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------

def color_histogram(grid: List[List[int]]) -> np.ndarray:
    """10-dim normalized color distribution (colors 0-9)."""
    hist = np.zeros(10, dtype=np.float32)
    for row in grid:
        for c in row:
            if 0 <= c <= 9:
                hist[c] += 1
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def density(grid: List[List[int]]) -> float:
    """Fraction of non-zero (non-background) cells."""
    total = 0
    nonzero = 0
    for row in grid:
        for c in row:
            total += 1
            if c != 0:
                nonzero += 1
    return nonzero / max(total, 1)


def n_distinct_colors(grid: List[List[int]]) -> int:
    colors = set()
    for row in grid:
        colors.update(row)
    return len(colors)


def connected_components(grid: List[List[int]]) -> int:
    """Count non-background connected components (4-connectivity)."""
    if not grid:
        return 0
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    visited = [[False] * w for _ in range(h)]
    count = 0
    for r in range(h):
        for c in range(w):
            if grid[r][c] == 0 or visited[r][c]:
                continue
            # BFS flood-fill
            count += 1
            target_color = grid[r][c]
            stack = [(r, c)]
            while stack:
                cr, cc = stack.pop()
                if (cr < 0 or cr >= h or cc < 0 or cc >= w or
                        visited[cr][cc] or grid[cr][cc] != target_color):
                    continue
                visited[cr][cc] = True
                stack.extend([(cr + 1, cc), (cr - 1, cc),
                              (cr, cc + 1), (cr, cc - 1)])
    return count


# ---------------------------------------------------------------------------
# Sub-scorers (all return [0, 1])
# ---------------------------------------------------------------------------

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 1.0 if (na < 1e-9 and nb < 1e-9) else 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def score_shape(predicted: List[List[int]],
                train_examples: List[dict],
                test_input: List[List[int]]) -> float:
    """How well does the predicted output shape fit the inferred shape rule?"""
    if not predicted or not predicted[0]:
        return 0.0
    pred_h, pred_w = len(predicted), len(predicted[0])

    expected = infer_output_shape(train_examples, test_input)
    if expected is None:
        # Unknown rule: give partial credit for any plausible shape
        return 0.5

    exp_h, exp_w = expected
    h_diff = abs(pred_h - exp_h)
    w_diff = abs(pred_w - exp_w)
    h_score = max(0.0, 1.0 - h_diff / max(exp_h, 1))
    w_score = max(0.0, 1.0 - w_diff / max(exp_w, 1))
    return (h_score + w_score) / 2


def score_histogram(predicted: List[List[int]],
                    train_examples: List[dict]) -> float:
    """Cosine similarity of predicted color histogram to average training."""
    pred_hist = color_histogram(predicted)
    train_hists = [color_histogram(e["output"]) for e in train_examples]
    if not train_hists:
        return 0.5
    avg = np.mean(train_hists, axis=0)
    return _cosine(pred_hist, avg)


def score_density(predicted: List[List[int]],
                  train_examples: List[dict]) -> float:
    """How close is predicted density to training outputs?"""
    pred_d = density(predicted)
    train_d = [density(e["output"]) for e in train_examples]
    if not train_d:
        return 0.5
    avg_d = float(np.mean(train_d))
    return max(0.0, 1.0 - abs(pred_d - avg_d))


def score_color_count(predicted: List[List[int]],
                      train_examples: List[dict]) -> float:
    """How close is the count of distinct colors?"""
    pred_n = n_distinct_colors(predicted)
    train_n = [n_distinct_colors(e["output"]) for e in train_examples]
    if not train_n:
        return 0.5
    avg_n = float(np.mean(train_n))
    diff = abs(pred_n - avg_n)
    return max(0.0, 1.0 - diff / 10.0)


def score_components(predicted: List[List[int]],
                     train_examples: List[dict]) -> float:
    """How close is the connected-component count?"""
    pred_c = connected_components(predicted)
    train_c = [connected_components(e["output"]) for e in train_examples]
    if not train_c:
        return 0.5
    avg_c = float(np.mean(train_c))
    denom = max(pred_c, avg_c, 1.0)
    return max(0.0, 1.0 - abs(pred_c - avg_c) / denom)


# ---------------------------------------------------------------------------
# Composite scorer
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "shape": 0.30,
    "histogram": 0.25,
    "density": 0.15,
    "color_count": 0.15,
    "components": 0.15,
}


def structural_score(predicted: List[List[int]],
                     train_examples: List[dict],
                     test_input: List[List[int]],
                     weights: Optional[Dict[str, float]] = None,
                     return_breakdown: bool = False):
    """Composite 0-1 similarity score.

    If return_breakdown=True, returns (total, {sub: score}) tuple.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    if not predicted or not predicted[0]:
        if return_breakdown:
            return 0.0, {}
        return 0.0

    subs = {
        "shape": score_shape(predicted, train_examples, test_input),
        "histogram": score_histogram(predicted, train_examples),
        "density": score_density(predicted, train_examples),
        "color_count": score_color_count(predicted, train_examples),
        "components": score_components(predicted, train_examples),
    }

    total_w = sum(weights.get(k, 0) for k in subs)
    if total_w == 0:
        total = float(np.mean(list(subs.values())))
    else:
        total = sum(weights.get(k, 0) * subs[k] for k in subs) / total_w

    total = float(np.clip(total, 0.0, 1.0))

    if return_breakdown:
        return total, {k: round(v, 3) for k, v in subs.items()}
    return total
