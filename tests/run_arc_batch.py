#!/usr/bin/env python3
"""ARC Transformer Batch Runner — trains transformers for 20 ARC puzzles.

Tests the full transformer infrastructure:
  TransformerSpec → BaseTrainer → train → save → ModelRegistry → analyst verification

Usage:
    python tests/run_arc_batch.py [--puzzles 20] [--epochs 100]
"""
import json
import sys
import time
import urllib.request
import argparse
import numpy as np
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transformers.base import TransformerSpec, BaseTrainer
from src.transformers.registry import get_model_registry

PAD_SIZE = 30  # Pad all grids to 30x30
ARC_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"


def fetch_puzzle(puzzle_id: str) -> dict:
    """Fetch ARC puzzle JSON from GitHub."""
    url = f"{ARC_BASE}/{puzzle_id}.json"
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode())


def pad_grid(grid, size=PAD_SIZE) -> np.ndarray:
    """Pad a grid to uniform size, flatten."""
    arr = np.array(grid, dtype=np.float32)
    padded = np.zeros((size, size), dtype=np.float32)
    h, w = min(arr.shape[0], size), min(arr.shape[1], size)
    padded[:h, :w] = arr[:h, :w]
    return padded.flatten()


def prepare_data(puzzle_data: dict):
    """Prepare training data: pad, flatten, concatenate input+output."""
    features, labels = [], []
    for ex in puzzle_data['train']:
        inp_flat = pad_grid(ex['input'])
        out_flat = pad_grid(ex['output'])
        combined = np.concatenate([inp_flat, out_flat])
        features.append(combined)
        labels.append(1.0)  # All training examples are positive for this puzzle's pattern
    return np.array(features), np.array(labels)


def train_puzzle(puzzle_id: str, epochs: int = 100, verbose: bool = True) -> dict:
    """Train a transformer for a single ARC puzzle. Returns result dict."""
    import torch

    start = time.time()
    result = {
        "puzzle_id": puzzle_id,
        "status": "pending",
        "accuracy": 0.0,
        "train_loss": 0.0,
        "epochs": 0,
        "model_path": "",
        "error": "",
    }

    try:
        # Fetch puzzle
        puzzle_data = fetch_puzzle(puzzle_id)
        n_train = len(puzzle_data['train'])
        n_test = len(puzzle_data['test'])

        # Show dimensions
        for i, ex in enumerate(puzzle_data['train']):
            inp, out = ex['input'], ex['output']
            if verbose:
                print(f"    Train {i+1}: {len(inp)}x{len(inp[0])} → {len(out)}x{len(out[0])}")

        # Prepare data
        features, labels = prepare_data(puzzle_data)
        input_dim = features.shape[1]  # 30*30*2 = 1800

        # Design spec — novel configuration for each puzzle
        # Vary architecture based on puzzle characteristics
        avg_grid_size = np.mean([len(ex['input']) * len(ex['input'][0])
                                 for ex in puzzle_data['train']])
        # Smaller puzzles → smaller model, larger → bigger
        if avg_grid_size < 50:
            d_model, nhead, num_layers = 64, 2, 1
        elif avg_grid_size < 200:
            d_model, nhead, num_layers = 128, 4, 2
        else:
            d_model, nhead, num_layers = 256, 8, 2

        spec = TransformerSpec(
            name=f"{puzzle_id}_detector",
            purpose=f"Pattern detection for ARC puzzle {puzzle_id}",
            domain="arc",
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            capabilities=["pattern_detection"],
            tags=[puzzle_id, "arc"],
            training_config={"epochs": epochs, "batch_size": max(1, n_train // 2),
                             "learning_rate": 0.001},
        )

        errors = spec.validate()
        if errors:
            result["status"] = "spec_error"
            result["error"] = str(errors)
            return result

        if verbose:
            print(f"    Spec: d_model={d_model}, nhead={nhead}, layers={num_layers}")

        # Train
        trainer = BaseTrainer(spec)
        data_tensor = torch.FloatTensor(features)
        label_tensor = torch.FloatTensor(labels)

        train_result = trainer.train(data_tensor, label_tensor)

        # Predict
        predictions = trainer.predict(data_tensor)
        correct = sum(1 for p in predictions if p[0] > 0.5)
        accuracy = correct / len(predictions) if predictions else 0.0

        # Save model
        model_path = f"models/{puzzle_id}_detector.pth"
        trainer.save(model_path)

        # Register in model registry
        registry = get_model_registry()
        registry.register(
            spec.to_dict(),
            model_path,
            metrics={
                "accuracy": accuracy,
                "train_loss": train_result.train_loss,
                "training_examples": n_train,
                "epochs": train_result.epochs_run,
            },
        )

        # Auto-validate if accuracy >= 0.7
        if accuracy >= 0.7:
            registry.validate(f"{puzzle_id}_detector",
                              {"accuracy": accuracy, "train_loss": train_result.train_loss})

        elapsed = time.time() - start
        result.update({
            "status": "success",
            "accuracy": accuracy,
            "train_loss": train_result.train_loss,
            "epochs": train_result.epochs_run,
            "model_path": model_path,
            "n_train": n_train,
            "n_test": n_test,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "elapsed_s": round(elapsed, 1),
        })

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser(description="ARC Transformer Batch Runner")
    parser.add_argument("--puzzles", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    # Load puzzle IDs
    puzzles_file = Path("data/arc_test_puzzles.json")
    if puzzles_file.exists():
        with open(puzzles_file) as f:
            all_puzzles = json.load(f)
    else:
        print("No puzzle file found.")
        sys.exit(1)

    puzzles = all_puzzles[args.start:args.start + args.puzzles]
    print(f"=== ARC Transformer Batch: {len(puzzles)} puzzles, {args.epochs} epochs ===\n")

    results = []
    total_start = time.time()

    for i, pid in enumerate(puzzles):
        print(f"[{i+1}/{len(puzzles)}] Puzzle {pid}")
        r = train_puzzle(pid, epochs=args.epochs)
        results.append(r)

        status = "✅" if r["status"] == "success" else "❌"
        print(f"  {status} accuracy={r['accuracy']:.3f} loss={r['train_loss']:.4f} "
              f"time={r.get('elapsed_s', '?')}s "
              f"arch=d{r.get('d_model','?')}/h{r.get('nhead','?')}/l{r.get('num_layers','?')}")
        if r.get("error"):
            print(f"  Error: {r['error'][:100]}")
        print()

    total_elapsed = time.time() - total_start

    # Summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {len(puzzles)} puzzles in {total_elapsed:.0f}s")
    print(f"{'='*60}")

    succeeded = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] != "success")
    accuracies = [r["accuracy"] for r in results if r["status"] == "success"]

    print(f"  Success: {succeeded}/{len(results)}")
    if accuracies:
        print(f"  Avg accuracy: {np.mean(accuracies):.3f}")
        print(f"  Min accuracy: {min(accuracies):.3f}")
        print(f"  Max accuracy: {max(accuracies):.3f}")

    print(f"\nPer-puzzle:")
    for r in results:
        status = "✅" if r["status"] == "success" else "❌"
        print(f"  {status} {r['puzzle_id']}: acc={r['accuracy']:.3f} "
              f"arch=d{r.get('d_model','?')}/h{r.get('nhead','?')}/l{r.get('num_layers','?')} "
              f"({r.get('elapsed_s', '?')}s)")

    # Check model registry
    registry = get_model_registry()
    all_models = registry.list_models()
    promoted = registry.list_models(status="promoted")
    validated = registry.list_models(status="validated")
    drafts = registry.list_models(status="draft")
    print(f"\nModel Registry: {len(all_models)} total "
          f"({len(promoted)} promoted, {len(validated)} validated, {len(drafts)} draft)")

    # Save results
    results_file = Path("data/arc_batch_results.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
