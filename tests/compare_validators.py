#!/usr/bin/env python3
"""Benchmark harness — compare the 4 validators on labeled (pos/neg) pairs.

For each puzzle we construct:
  positives: leave-one-out — treat a training pair as 'test', use
             the true output as a candidate. Label = 1.
  negatives: for the same leave-one-out test input, generate wrong
             outputs via corruption, shuffling, and foreign outputs.
             Label = 0.

Then we score every (candidate, label) pair with all 4 validators and
aggregate:
  - mean_pos:    average score on positive candidates
  - mean_neg:    average score on negative candidates
  - separation:  mean_pos - mean_neg  (the core hill-climbing metric)
  - auc:         area under ROC curve using the validator's scores
  - cost_s:      wall-clock to fit + score this puzzle's candidates

Results are written to data/validator_comparison.json for analysis and
printed as a ranked table.

Usage:
    python tests/compare_validators.py [--puzzles 20] [--n-neg 6]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.transformers.validators import VALIDATOR_CLASSES, get_validator
from src.transformers.augment import augment_negative
from src.runtime.arc_data_store import get_store


def build_cases(puzzle_data: dict, rng: random.Random, n_neg: int = 6):
    """Generate labeled test cases from a puzzle's training pairs.

    Returns a list of (test_input, candidate_output, label, loo_train_examples).
    """
    train = puzzle_data["train"]
    if len(train) < 2:
        return []

    cases = []
    for loo_idx in range(len(train)):
        # Leave one out
        test_input = train[loo_idx]["input"]
        true_output = train[loo_idx]["output"]
        context_examples = [t for i, t in enumerate(train) if i != loo_idx]
        other_outputs = [e["output"] for e in context_examples]

        # Positive
        cases.append((test_input, true_output, 1, context_examples))

        # Negatives via augmentation
        negs = augment_negative(
            test_input, true_output, n=n_neg, rng=rng,
            other_outputs=other_outputs,
        )
        # Also add each context output as a foreign negative
        for foreign in other_outputs:
            cases.append((test_input, foreign, 0, context_examples))

        for _, neg_out in negs:
            cases.append((test_input, neg_out, 0, context_examples))

    return cases


def auc_from_scores(scores: list, labels: list) -> float:
    """Compute ROC AUC by counting concordant pairs."""
    pos_scores = [s for s, l in zip(scores, labels) if l == 1]
    neg_scores = [s for s, l in zip(scores, labels) if l == 0]
    if not pos_scores or not neg_scores:
        return 0.5
    concordant = 0
    ties = 0
    total = 0
    for p in pos_scores:
        for n in neg_scores:
            total += 1
            if p > n:
                concordant += 1
            elif p == n:
                ties += 1
    if total == 0:
        return 0.5
    return (concordant + 0.5 * ties) / total


def evaluate_puzzle(puzzle_id: str, puzzle_data: dict,
                     rng: random.Random, n_neg: int = 6) -> dict:
    """Score one puzzle with all validators. Returns per-validator stats."""
    cases = build_cases(puzzle_data, rng, n_neg=n_neg)
    if not cases:
        return {}

    # Group cases by the leave-one-out context so we fit once per context
    by_context = {}
    for tst_in, cand_out, lbl, ctx in cases:
        key = id(ctx)  # same list object
        by_context.setdefault(key, (ctx, tst_in, []))
        by_context[key][2].append((cand_out, lbl))

    results = {}
    for vname in VALIDATOR_CLASSES:
        scores_all = []
        labels_all = []
        t_start = time.time()
        for key, (ctx, tst_in, case_list) in by_context.items():
            v = get_validator(vname)
            try:
                v.fit(ctx, tst_in)
            except Exception:
                pass
            for cand_out, lbl in case_list:
                try:
                    s = v.score(cand_out, ctx, tst_in)
                except Exception:
                    s = 0.0
                scores_all.append(s)
                labels_all.append(lbl)
        elapsed = time.time() - t_start

        pos = [s for s, l in zip(scores_all, labels_all) if l == 1]
        neg = [s for s, l in zip(scores_all, labels_all) if l == 0]
        mean_pos = float(np.mean(pos)) if pos else 0.0
        mean_neg = float(np.mean(neg)) if neg else 0.0
        std_pos = float(np.std(pos)) if pos else 0.0
        std_neg = float(np.std(neg)) if neg else 0.0
        auc = auc_from_scores(scores_all, labels_all)

        results[vname] = {
            "mean_pos": round(mean_pos, 3),
            "mean_neg": round(mean_neg, 3),
            "separation": round(mean_pos - mean_neg, 3),
            "std_pos": round(std_pos, 3),
            "std_neg": round(std_neg, 3),
            "auc": round(auc, 3),
            "n_pos": len(pos),
            "n_neg": len(neg),
            "cost_s": round(elapsed, 2),
        }

    return results


def aggregate(per_puzzle_results: list) -> dict:
    """Average per-puzzle metrics per validator."""
    agg = {}
    for vname in VALIDATOR_CLASSES:
        seps = []
        aucs = []
        mean_pos = []
        mean_neg = []
        costs = []
        for pr in per_puzzle_results:
            if vname not in pr:
                continue
            seps.append(pr[vname]["separation"])
            aucs.append(pr[vname]["auc"])
            mean_pos.append(pr[vname]["mean_pos"])
            mean_neg.append(pr[vname]["mean_neg"])
            costs.append(pr[vname]["cost_s"])
        if not seps:
            continue
        agg[vname] = {
            "mean_separation": round(float(np.mean(seps)), 3),
            "mean_auc": round(float(np.mean(aucs)), 3),
            "mean_pos": round(float(np.mean(mean_pos)), 3),
            "mean_neg": round(float(np.mean(mean_neg)), 3),
            "total_cost_s": round(float(np.sum(costs)), 1),
        }
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--puzzles", type=int, default=20)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--n-neg", dest="n_neg", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    ids_file = Path("data/arc_training_ids.json")
    if not ids_file.exists():
        print("Run ./tools/arc/arc.py setup first.")
        return 1
    with open(ids_file) as f:
        all_ids = json.load(f)

    puzzle_ids = all_ids[args.start:args.start + args.puzzles]
    print(f"=== Validator comparison on {len(puzzle_ids)} puzzles ===\n")

    store = get_store()
    per_puzzle = []

    for i, pid in enumerate(puzzle_ids):
        try:
            pdata = store.get_puzzle(pid)
        except Exception as e:
            print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: fetch failed ({e})")
            continue

        results = evaluate_puzzle(pid, pdata, rng, n_neg=args.n_neg)
        if results:
            per_puzzle.append({"puzzle_id": pid, **results})
            # Compact row
            row = "  ".join(
                f"{v}={results[v]['separation']:+.2f}"
                for v in VALIDATOR_CLASSES if v in results
            )
            print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: {row}")

    # Aggregate
    agg = aggregate(per_puzzle)

    print(f"\n{'='*72}")
    print("AGGREGATE RESULTS  (higher separation & AUC = better)")
    print(f"{'='*72}")
    print(f"{'validator':<20} {'sep':>7} {'auc':>7} "
          f"{'mean_pos':>9} {'mean_neg':>9} {'cost':>8}")
    print("─" * 72)

    # Sort by separation
    ranked = sorted(agg.items(),
                    key=lambda kv: kv[1]["mean_separation"],
                    reverse=True)
    for name, stats in ranked:
        print(f"{name:<20} "
              f"{stats['mean_separation']:>+7.3f} "
              f"{stats['mean_auc']:>7.3f} "
              f"{stats['mean_pos']:>9.3f} "
              f"{stats['mean_neg']:>9.3f} "
              f"{stats['total_cost_s']:>7.1f}s")

    # Save
    out_path = Path("data/validator_comparison.json")
    with open(out_path, "w") as f:
        json.dump({
            "timestamp": time.time(),
            "n_puzzles": len(per_puzzle),
            "aggregate": agg,
            "per_puzzle": per_puzzle,
        }, f, indent=2)
    print(f"\nResults saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
