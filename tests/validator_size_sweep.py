#!/usr/bin/env python3
"""Sweep learned validators (ensemble, cell_likelihood) across sizes.

Does more capacity rescue the weak validators, or is the architecture
itself the ceiling? Tests tiny / small / medium / large configs and
reports separation + AUC at each scale.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.transformers.validators import (
    CellLikelihoodValidator, EnsembleDetectorValidator,
    SelfConsistencyValidator,  # reference point
)
from src.runtime.arc_data_store import get_store
from tests.compare_validators import build_cases, auc_from_scores


ENSEMBLE_SIZES = [
    ("tiny",   dict(d_model=32,  nhead=2, num_layers=1, epochs=60)),
    ("small",  dict(d_model=64,  nhead=4, num_layers=1, epochs=80)),
    ("medium", dict(d_model=128, nhead=4, num_layers=2, epochs=100)),
]

CELL_SIZES = [
    ("tiny",   dict(hidden=32,  n_layers=1, epochs=80)),
    ("small",  dict(hidden=64,  n_layers=2, epochs=100)),
    ("medium", dict(hidden=128, n_layers=3, epochs=150)),
]


def evaluate_validator(validator_factory, puzzle_data, rng, n_neg=6):
    cases = build_cases(puzzle_data, rng, n_neg=n_neg)
    if not cases:
        return None

    by_context = {}
    for tst_in, cand_out, lbl, ctx in cases:
        key = id(ctx)
        by_context.setdefault(key, (ctx, tst_in, []))
        by_context[key][2].append((cand_out, lbl))

    scores_all = []
    labels_all = []
    t_start = time.time()
    for key, (ctx, tst_in, case_list) in by_context.items():
        v = validator_factory()
        try:
            v.fit(ctx, tst_in)
        except Exception as e:
            continue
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
    if not pos or not neg:
        return None
    return {
        "mean_pos": float(np.mean(pos)),
        "mean_neg": float(np.mean(neg)),
        "separation": float(np.mean(pos) - np.mean(neg)),
        "auc": auc_from_scores(scores_all, labels_all),
        "cost_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--puzzles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ids_file = Path("data/arc_training_ids.json")
    with open(ids_file) as f:
        all_ids = json.load(f)
    puzzle_ids = all_ids[:args.puzzles]

    print(f"=== Validator size sweep on {len(puzzle_ids)} puzzles ===\n")

    store = get_store()

    configs = []
    for label, kwargs in ENSEMBLE_SIZES:
        configs.append(("ensemble", label, kwargs,
                        lambda k=kwargs: EnsembleDetectorValidator(**k)))
    for label, kwargs in CELL_SIZES:
        configs.append(("cell_likelihood", label, kwargs,
                        lambda k=kwargs: CellLikelihoodValidator(**k)))
    configs.append(("self_consistency", "baseline", {},
                    lambda: SelfConsistencyValidator()))

    # Aggregate over puzzles
    results = {}
    for i, pid in enumerate(puzzle_ids):
        try:
            pdata = store.get_puzzle(pid)
        except Exception as e:
            continue

        print(f"\n[{i+1}/{len(puzzle_ids)}] {pid}")
        for validator_name, size_label, cfg, factory in configs:
            key = f"{validator_name}/{size_label}"
            res = evaluate_validator(factory, pdata, rng)
            if res is None:
                continue
            results.setdefault(key, []).append(res)
            print(f"  {key:<30} sep={res['separation']:+.3f} "
                  f"auc={res['auc']:.3f}")

    # Aggregate
    print(f"\n{'='*80}")
    print("AGGREGATE (ranked by separation)")
    print(f"{'='*80}")
    print(f"{'validator/size':<32} {'sep':>8} {'auc':>7} "
          f"{'mean_pos':>9} {'mean_neg':>9} {'cost':>8}")
    print("─" * 80)

    agg = []
    for key, runs in results.items():
        if not runs:
            continue
        agg.append((key, {
            "separation": float(np.mean([r["separation"] for r in runs])),
            "auc":        float(np.mean([r["auc"] for r in runs])),
            "mean_pos":   float(np.mean([r["mean_pos"] for r in runs])),
            "mean_neg":   float(np.mean([r["mean_neg"] for r in runs])),
            "cost_s":     float(np.sum([r["cost_s"] for r in runs])),
        }))

    agg.sort(key=lambda x: x[1]["separation"], reverse=True)

    for key, stats in agg:
        print(f"{key:<32} "
              f"{stats['separation']:>+8.3f} "
              f"{stats['auc']:>7.3f} "
              f"{stats['mean_pos']:>9.3f} "
              f"{stats['mean_neg']:>9.3f} "
              f"{stats['cost_s']:>7.1f}s")

    out_path = Path("data/validator_size_sweep.json")
    with open(out_path, "w") as f:
        json.dump({
            "timestamp": time.time(),
            "n_puzzles": len(puzzle_ids),
            "results": {k: v for k, v in agg},
        }, f, indent=2)
    print(f"\nSaved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
