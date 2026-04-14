#!/usr/bin/env python3
"""Train ARC screening transformers on the full training dataset.

Fetches puzzle data from GitHub, generates heuristic labels, and trains
all four screeners: complexity_estimator, puzzle_type_classifier,
symmetry_detector, dimension_change_detector.

Usage:
    python tests/train_screeners.py [--puzzles 100] [--start 0]
"""
import json
import sys
import argparse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARC_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"


def fetch_puzzle(puzzle_id: str) -> dict:
    """Fetch ARC puzzle JSON from GitHub."""
    url = f"{ARC_BASE}/{puzzle_id}.json"
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode())


def main():
    parser = argparse.ArgumentParser(description="Train ARC Screeners")
    parser.add_argument("--puzzles", type=int, default=100,
                        help="Number of puzzles to use for training")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    # Load puzzle IDs
    ids_file = Path("data/arc_training_ids.json")
    if not ids_file.exists():
        print("Run tests/run_arc_solver.py first to cache puzzle IDs")
        return 1

    with open(ids_file) as f:
        all_ids = json.load(f)

    if args.all:
        puzzle_ids = all_ids
    else:
        puzzle_ids = all_ids[args.start:args.start + args.puzzles]

    print(f"=== Training ARC Screeners on {len(puzzle_ids)} puzzles ===\n")

    # Fetch all puzzle data
    print("Fetching puzzles from GitHub...")
    puzzles = []
    failed = 0
    for i, pid in enumerate(puzzle_ids):
        if (i + 1) % 20 == 0:
            print(f"  Fetched {i + 1}/{len(puzzle_ids)}...")
        try:
            data = fetch_puzzle(pid)
            data["_id"] = pid  # tag for reference
            puzzles.append(data)
        except Exception as e:
            print(f"  ⚠️ Failed to fetch {pid}: {e}")
            failed += 1

    print(f"Fetched {len(puzzles)} puzzles ({failed} failed)\n")

    if len(puzzles) < 10:
        print("Too few puzzles to train screeners. Need at least 10.")
        return 1

    # Show label distributions before training
    from src.transformers.screeners import (
        label_complexity, label_puzzle_type, label_symmetry,
        label_dim_change, SCREENER_CONFIGS)
    from collections import Counter

    print("Label distributions:")
    for name, cfg in SCREENER_CONFIGS.items():
        labeler = cfg["labeler"]
        labels = [labeler(p) for p in puzzles]
        dist = Counter(labels)
        class_names = cfg.get("class_names", [])
        dist_str = ", ".join(
            f"{class_names[k] if k < len(class_names) else k}: {v}"
            for k, v in sorted(dist.items()))
        print(f"  {name}: {dist_str}")
    print()

    # Train all screeners
    from src.transformers.screeners import ScreenerFleet
    fleet = ScreenerFleet()
    results = fleet.train_all(puzzles, verbose=True)

    # Summary
    print(f"\n{'='*60}")
    print("SCREENER TRAINING SUMMARY")
    print(f"{'='*60}")
    for name, metrics in results.items():
        print(f"  {name}: accuracy={metrics['accuracy']:.1%}, "
              f"loss={metrics['train_loss']:.4f}, "
              f"puzzles={metrics['n_puzzles']}")

    # Train the solver transformer (uses screener outputs + input → output grid)
    from src.transformers.screeners import SolverTransformer
    solver = SolverTransformer()
    solver_metrics = solver.train(puzzles, fleet, epochs=300, verbose=True)
    results["arc_solver_transformer"] = solver_metrics

    # Quick test: screen a puzzle
    print(f"\n--- Quick screen test on first puzzle ---")
    profile = fleet.screen(puzzles[0])
    for name, info in profile.items():
        print(f"  {name}: {info['class']} ({info['confidence']:.0%})")

    hints = fleet.format_hints(puzzles[0])
    print(f"\nLLM hints:\n{hints}")

    heads = fleet.recommend_heads(puzzles[0])
    print(f"\nRecommended solver heads: {heads}")

    # Test solver transformer prediction
    if solver.is_loaded:
        test_input = puzzles[0]["train"][0]["input"]
        expected = puzzles[0]["train"][0]["output"]
        predicted = solver.predict(profile, test_input)
        if predicted:
            print(f"\nSolver prediction: {len(predicted)}x{len(predicted[0])} grid")
            print(f"Expected:          {len(expected)}x{len(expected[0])} grid")
            match = predicted == expected
            print(f"Match: {'✅' if match else '❌'}")

    # Save screener training results
    results_path = Path("data/screener_training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
