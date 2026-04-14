# src/transformers/augment.py
"""Synthetic data augmentation for per-puzzle ARC pattern detectors.

The base per-puzzle detector has only 3-6 training examples, which produces
weak discrimination. This module synthesizes additional positive and negative
examples so the detector can distinguish good LLM proposals from bad ones.

Two augmentation strategies:

POSITIVE augmentations (preserve the puzzle's rule):
  - Color permutation: remap colors consistently across input AND output.
    Since ARC puzzles treat colors as abstract labels, this always produces
    a valid pair that obeys the same underlying rule.
  - Geometric (optional, guarded): rotation/reflection when the pattern
    is plausibly symmetric. We skip by default because many puzzles are
    not rotation-invariant.

NEGATIVE augmentations (look plausible but violate the rule):
  - Mismatched pairs: input_i paired with output_j where i≠j
  - Cell-level noise: corrupt 10-20% of output cells
  - Row/column shuffle: permute rows or columns of the output
  - Color swap: swap two colors in output only (not input)
  - Background fill: replace output with all-zeros grid of same shape
  - Foreign output: take the output from a random unrelated grid
  - Size perturbation: crop or pad the output slightly

The augmenter is deterministic when given a seed, so training runs are
reproducible.
"""
import numpy as np
import random
from typing import Dict, List, Optional, Tuple


def _permute_colors(grid: List[List[int]], perm: Dict[int, int]) -> List[List[int]]:
    """Apply a color permutation to a grid."""
    return [[perm.get(c, c) for c in row] for row in grid]


def _collect_colors(pairs: List[Tuple[list, list]]) -> List[int]:
    """Collect all distinct colors used across a set of pairs."""
    colors = set()
    for inp, out in pairs:
        for row in inp:
            colors.update(row)
        for row in out:
            colors.update(row)
    return sorted(colors)


def is_color_semantic(train_examples: List[dict]) -> bool:
    """Heuristic: does the puzzle treat colors as semantic (identity-bearing)?

    Returns True if we should NOT permute colors because they carry meaning.

    Signals that a puzzle is color-semantic:
      - Output introduces colors not present in input (color-creation rule)
      - Output drops colors present in input (selection by color)
      - Most outputs use a DIFFERENT dominant color than the input
      - Very few distinct colors (1-2) — permutation space is tiny

    When uncertain, we bias toward "semantic" (unsafe) to avoid false invariance.
    """
    total_created = 0
    total_dropped = 0
    for ex in train_examples:
        inp_colors = set()
        for row in ex["input"]:
            inp_colors.update(row)
        out_colors = set()
        for row in ex["output"]:
            out_colors.update(row)
        # Strip background (0) for comparison
        inp_nonbg = inp_colors - {0}
        out_nonbg = out_colors - {0}
        total_created += len(out_nonbg - inp_nonbg)
        total_dropped += len(inp_nonbg - out_nonbg)

    # Any example creates or drops colors → semantic
    if total_created > 0 or total_dropped > 0:
        return True

    # Too few colors → not enough permutation diversity, skip augmentation
    all_colors = set()
    for ex in train_examples:
        for row in ex["input"]:
            all_colors.update(row)
        for row in ex["output"]:
            all_colors.update(row)
    if len(all_colors - {0}) < 3:
        return True

    return False


def augment_positive(inp: List[List[int]], out: List[List[int]],
                      n: int, rng: random.Random) -> List[Tuple[list, list]]:
    """Generate n positive variants via color permutation.

    Each variant remaps colors consistently across input and output.
    Background (0) is preserved by default because it usually represents
    "empty space" in ARC.

    ⚠️  ONLY safe for puzzles where colors are structural (not semantic).
    Gate with is_color_semantic() before calling.
    """
    variants = []
    inp_colors = set()
    for row in inp:
        inp_colors.update(row)
    out_colors = set()
    for row in out:
        out_colors.update(row)
    all_colors = sorted(inp_colors | out_colors)

    # If only one or two colors, variants are limited
    if len(all_colors) < 2:
        return variants

    target_pool = list(range(10))  # ARC uses colors 0-9
    for _ in range(n):
        # Build a random permutation preserving 0 (background)
        non_bg = [c for c in all_colors if c != 0]
        shuffled = non_bg[:]
        rng.shuffle(shuffled)

        # Pick target colors from unused pool if possible for diversity
        available_targets = [c for c in target_pool if c != 0]
        rng.shuffle(available_targets)

        perm = {0: 0}
        for src, tgt in zip(non_bg, available_targets):
            perm[src] = tgt

        new_inp = _permute_colors(inp, perm)
        new_out = _permute_colors(out, perm)

        # Skip no-op permutations
        if new_inp == inp and new_out == out:
            continue
        variants.append((new_inp, new_out))

    return variants


def augment_negative(inp: List[List[int]], out: List[List[int]],
                      n: int, rng: random.Random,
                      other_outputs: List[List[List[int]]] = None
                      ) -> List[Tuple[list, list]]:
    """Generate n negative variants by corrupting the output.

    Strategies interleaved: cell noise, row/col shuffle, color swap,
    background fill, foreign output, size perturbation.
    """
    variants = []
    out_arr = np.array(out, dtype=np.int64)
    h, w = out_arr.shape

    strategies = ["noise", "row_shuffle", "col_shuffle", "color_swap",
                  "bg_fill", "foreign", "small_crop"]

    attempts = 0
    while len(variants) < n and attempts < n * 4:
        attempts += 1
        strat = rng.choice(strategies)

        if strat == "noise":
            # Corrupt 15% of cells with random colors
            corrupt = out_arr.copy()
            n_cells = max(1, int(h * w * 0.15))
            for _ in range(n_cells):
                r, c = rng.randrange(h), rng.randrange(w)
                new_val = rng.randint(0, 9)
                if new_val == corrupt[r, c]:
                    new_val = (new_val + 1) % 10
                corrupt[r, c] = new_val
            variants.append((inp, corrupt.tolist()))

        elif strat == "row_shuffle" and h >= 2:
            perm = list(range(h))
            rng.shuffle(perm)
            if perm == list(range(h)):
                perm[0], perm[1] = perm[1], perm[0]
            shuffled = out_arr[perm].tolist()
            if shuffled != out:
                variants.append((inp, shuffled))

        elif strat == "col_shuffle" and w >= 2:
            perm = list(range(w))
            rng.shuffle(perm)
            if perm == list(range(w)):
                perm[0], perm[1] = perm[1], perm[0]
            shuffled = out_arr[:, perm].tolist()
            if shuffled != out:
                variants.append((inp, shuffled))

        elif strat == "color_swap":
            # Swap two random colors in the OUTPUT only
            out_colors = list(set(out_arr.flatten().tolist()))
            if len(out_colors) >= 2:
                a, b = rng.sample(out_colors, 2)
                swapped = out_arr.copy()
                mask_a = swapped == a
                mask_b = swapped == b
                swapped[mask_a] = b
                swapped[mask_b] = a
                variants.append((inp, swapped.tolist()))

        elif strat == "bg_fill":
            # Output entirely filled with background (0)
            filled = np.zeros_like(out_arr).tolist()
            if filled != out:
                variants.append((inp, filled))

        elif strat == "foreign" and other_outputs:
            # Use another puzzle's output
            foreign = rng.choice(other_outputs)
            if foreign != out:
                variants.append((inp, foreign))

        elif strat == "small_crop" and h >= 3 and w >= 3:
            # Crop one row and one column off
            cropped = out_arr[:-1, :-1].tolist()
            variants.append((inp, cropped))

    return variants[:n]


def build_augmented_dataset(train_examples: List[dict],
                             n_pos_per: int = 6,
                             n_neg_per: int = 8,
                             seed: int = 42,
                             allow_color_aug: Optional[bool] = None,
                             ) -> Tuple[List[Tuple[list, list]],
                                         List[Tuple[list, list]]]:
    """Build a fully augmented positive/negative dataset for one puzzle.

    Color permutation is applied only when the puzzle appears to be
    structural (colors-as-labels), not semantic (colors-as-meaning).
    Pass allow_color_aug explicitly to override the heuristic.

    Returns (positives, negatives) lists of (input_grid, output_grid) pairs.
    """
    rng = random.Random(seed)

    pairs = [(ex["input"], ex["output"]) for ex in train_examples]

    # Gate: don't color-permute when colors carry meaning
    if allow_color_aug is None:
        allow_color_aug = not is_color_semantic(train_examples)

    # POSITIVES
    positives: List[Tuple[list, list]] = []
    for inp, out in pairs:
        positives.append((inp, out))

    if allow_color_aug:
        for inp, out in pairs:
            positives.extend(augment_positive(inp, out, n=n_pos_per, rng=rng))
    else:
        # Color-semantic puzzles: drastically reduce negative count
        # to keep class balance reasonable (target ~2:1 ratio max)
        n_neg_per = max(1, n_neg_per // 3)

    # NEGATIVES
    negatives: List[Tuple[list, list]] = []

    # Mismatch: every (input_i, output_j) where i != j — but cap to
    # keep class balance under control
    n = len(pairs)
    max_mismatch = max(1, len(positives) // 2)  # at most half positives
    mismatch_pairs = []
    for i, (inp_i, _) in enumerate(pairs):
        for j, (_, out_j) in enumerate(pairs):
            if i != j:
                mismatch_pairs.append((inp_i, out_j))
    rng.shuffle(mismatch_pairs)
    negatives.extend(mismatch_pairs[:max_mismatch])

    # Corrupted outputs — also capped
    other_outputs = [out for _, out in pairs]
    for inp, out in pairs:
        negatives.extend(augment_negative(
            inp, out, n=n_neg_per, rng=rng,
            other_outputs=[o for o in other_outputs if o != out],
        ))

    # Final balance check: negatives at most 2x positives
    max_neg = max(len(positives) * 2, len(positives) + 2)
    if len(negatives) > max_neg:
        rng.shuffle(negatives)
        negatives = negatives[:max_neg]

    return positives, negatives
