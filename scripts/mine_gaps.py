#!/usr/bin/env python3
"""Gap miner — deterministic categorization of wrong puzzles by whether
the current DSL can express their transformation.

Consumes a solve_iter batch result, runs every single-op rule executor
and the depth-2 composition search against each wrong puzzle, and
labels the failure. The output separates:

  detection_bug     a single-op detector returns training_match=True
                     — Phase 0 should have caught it; a dispatch bug
                     or a race between detectors. Fix detection, not
                     primitives.
  composition_hit   depth-2 composition finds a training-matching program
                     — a richer composition search (deeper, different
                     first-ops, or caching) would unlock this puzzle.
                     No new primitive needed.
  primitive_gap     no depth-1 or depth-2 program matches the training
                     pairs — the DSL lacks a primitive that can express
                     this rule. **This is the clean input signal for a
                     primitive-proposer (extender agent).**
  mechanical_anomaly primitive_gap with structural features that suggest
                     a different primitive class (shape change, new
                     colors in output, large size ratio).

For each primitive_gap puzzle, the report includes the training pairs,
mechanical features, and the LLM's rule_description — everything an
extender agent needs to propose a new primitive candidate.

Usage:
    python scripts/mine_gaps.py \\
        --batch data/solve_iter_batch_results_sweep100-seed42.json \\
        --store data/arc_store.db \\
        --output /tmp/gap_report.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path


# ---- detectors we enumerate for depth-1 check ----------------------
# All share the (test_input, train_examples) -> Optional[candidate] shape.
DETECTOR_METHODS = [
    "_solve_geometric_puzzle",
    "_solve_color_map_puzzle",
    "_solve_crop_puzzle",
    "_solve_gravity_puzzle",
    "_solve_marker_crop_puzzle",
    "_solve_object_level_puzzle",
    "_solve_split_merge_puzzle",
    "_solve_periodic_fill_puzzle",
    "_solve_tiling_puzzle",
    "_solve_block_corner_ray_puzzle",
    "_solve_seed_ray_fill_puzzle",
]


def load_puzzle(store_path: Path, puzzle_id: str) -> dict | None:
    conn = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT data FROM puzzles WHERE puzzle_id = ?", (puzzle_id,)
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return json.loads(row[0])


def mechanical_features(train_pairs: list) -> dict:
    """Structural fingerprint of (input, output) pairs."""
    import numpy as np
    any_shape_change = False
    ratios = []
    new_colors_max = 0
    for p in train_pairs:
        inp = np.array(p["input"], dtype=np.int64)
        out = np.array(p["output"], dtype=np.int64)
        if inp.shape != out.shape:
            any_shape_change = True
        ratios.append(out.size / max(inp.size, 1))
        in_colors = set(int(v) for v in np.unique(inp))
        out_colors = set(int(v) for v in np.unique(out))
        new_colors_max = max(new_colors_max, len(out_colors - in_colors))
    return {
        "any_shape_change": any_shape_change,
        "avg_size_ratio": round(sum(ratios) / max(len(ratios), 1), 2),
        "max_new_colors": new_colors_max,
    }


def try_depth1(learner, puzzle: dict) -> dict | None:
    """Return (method, candidate) for the first single-op detector that
    reports training_match=True, or None."""
    test_in = puzzle["test"][0]["input"]
    train = puzzle["train"]
    for method in DETECTOR_METHODS:
        fn = getattr(learner, method, None)
        if fn is None:
            continue
        try:
            cand = fn(test_in, train)
        except Exception as e:
            # A detector raising is not a "hit" — note and move on.
            continue
        if cand and cand.get("_training_match"):
            return {"method": method,
                     "program": cand.get("_program"),
                     "source": cand.get("_source")}
    return None


def try_depth2(learner, puzzle: dict) -> dict | None:
    """Return composition-search hit if one exists."""
    test_in = puzzle["test"][0]["input"]
    train = puzzle["train"]
    try:
        cand = learner._solve_composition_puzzle(test_in, train)
    except Exception:
        return None
    if cand and cand.get("_training_match"):
        return {"method": "_solve_composition_puzzle",
                "program": cand.get("_program"),
                "variant": cand.get("_variant"),
                "first_op": cand.get("_first_op"),
                "last_op": cand.get("_last_op"),
                "inner_source": cand.get("_inner_source")}
    return None


def categorize(depth1, depth2, mech: dict) -> str:
    if depth1:
        return "detection_bug"
    if depth2:
        return "composition_hit"
    if mech["any_shape_change"] or mech["max_new_colors"] >= 1 \
            or mech["avg_size_ratio"] <= 0.5 \
            or mech["avg_size_ratio"] >= 2.0:
        return "mechanical_anomaly"
    return "primitive_gap"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--batch",
        default="/Users/ian/dev/projects/agents/foci/data/"
                 "solve_iter_batch_results_sweep100-seed42.json")
    ap.add_argument(
        "--store",
        default="/Users/ian/dev/projects/agents/foci/data/arc_store.db")
    ap.add_argument(
        "--output", default="/tmp/gap_report.json",
        help="Per-puzzle gap report as JSON")
    ap.add_argument(
        "--only", type=int, default=0,
        help="Limit to first N wrong puzzles (for quick runs)")
    ap.add_argument(
        "--skip-composition", action="store_true",
        help="Skip depth-2 composition search (faster but loses the "
             "composition_hit bucket)")
    args = ap.parse_args()

    # Lazy import — LearnerAgent is heavy and the gap miner can work
    # via a stub that bypasses __init__ side effects.
    from src.agents.learner import LearnerAgent

    class _StubLearner(LearnerAgent):
        def __init__(self):
            pass

    learner = _StubLearner()

    batch = json.loads(Path(args.batch).read_text())
    wrong = [r for r in batch["results"] if r.get("status") == "wrong"]
    if args.only:
        wrong = wrong[:args.only]

    print(f"=== Gap miner: {len(wrong)} wrong puzzles from "
          f"{Path(args.batch).name} ===")

    per_puzzle: dict[str, dict] = {}
    start = time.time()
    for i, r in enumerate(wrong, 1):
        pid = r["puzzle_id"]
        puzzle = load_puzzle(Path(args.store), pid)
        if puzzle is None:
            per_puzzle[pid] = {
                "category": "error_load_puzzle",
                "rule_description": r.get("rule_description", "")[:500],
            }
            continue

        d1 = try_depth1(learner, puzzle)
        d2 = None if args.skip_composition else try_depth2(learner, puzzle)
        mech = mechanical_features(puzzle["train"])
        cat = categorize(d1, d2, mech)

        per_puzzle[pid] = {
            "category": cat,
            "mechanical": mech,
            "depth1_hit": d1,
            "depth2_hit": d2,
            "rule_description": (r.get("rule_description") or "")[:500],
            "train_pairs": puzzle["train"],  # retain for extender input
        }

        # Progress indicator — every 10 puzzles or so
        if i % 5 == 0 or i == len(wrong):
            elapsed = time.time() - start
            print(f"  [{i}/{len(wrong)}] {elapsed:.0f}s elapsed, "
                  f"last: {pid} → {cat}")

    # Summary
    counts = Counter(v["category"] for v in per_puzzle.values())
    print("\n=== Category counts ===")
    for cat in ("detection_bug", "composition_hit",
                  "mechanical_anomaly", "primitive_gap",
                  "error_load_puzzle"):
        print(f"  {cat:<22} {counts.get(cat, 0):>3}")

    print("\n=== primitive_gap puzzles (candidates for extender) ===")
    for pid, v in per_puzzle.items():
        if v["category"] != "primitive_gap":
            continue
        desc = v["rule_description"][:100]
        m = v["mechanical"]
        print(f"  {pid}  ratio={m['avg_size_ratio']} "
              f"new_colors={m['max_new_colors']}  {desc}")

    # Dump full report
    out = {
        "batch_source": args.batch,
        "wrong_total": len(wrong),
        "counts": dict(counts),
        "puzzles": per_puzzle,
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
