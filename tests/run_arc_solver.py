#!/usr/bin/env python3
"""ARC Solver Batch Runner — uses Learner + Analyst to solve ARC puzzles.

Solves ARC-AGI-1 puzzles using 2-stage LLM reasoning:
  Stage 1: Analyze training examples → describe transformation rule
  Stage 2: Apply rule to test input → predict output grid

Self-improvement loop:
  Solve → Analyst reports → Learner analyzes failures → updates strategies → retry

Usage:
    python tests/run_arc_solver.py [--puzzles 20] [--start 0] [--attempts 2]
    python tests/run_arc_solver.py --all
"""
import json
import sys
import argparse
import urllib.request
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARC_IDS_FILE = Path("data/arc_training_ids.json")
ARC_IDS_URL = "https://api.github.com/repos/fchollet/ARC-AGI/contents/data/training"


def fetch_all_training_ids() -> list:
    """Fetch all ARC-AGI-1 training puzzle IDs from GitHub, cache locally."""
    if ARC_IDS_FILE.exists():
        with open(ARC_IDS_FILE) as f:
            ids = json.load(f)
        print(f"Loaded {len(ids)} puzzle IDs from cache")
        return ids

    print("Fetching puzzle IDs from GitHub API...")
    req = urllib.request.Request(ARC_IDS_URL)
    req.add_header("Accept", "application/vnd.github.v3+json")
    req.add_header("User-Agent", "foci-arc-solver")

    with urllib.request.urlopen(req, timeout=30) as resp:
        contents = json.loads(resp.read().decode())

    ids = sorted([
        item["name"].replace(".json", "")
        for item in contents
        if item["name"].endswith(".json")
    ])

    ARC_IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ARC_IDS_FILE, "w") as f:
        json.dump(ids, f, indent=2)
    print(f"Cached {len(ids)} puzzle IDs to {ARC_IDS_FILE}")
    return ids


def main():
    parser = argparse.ArgumentParser(description="ARC Solver Batch Runner")
    parser.add_argument("--puzzles", type=int, default=20,
                        help="Number of puzzles to solve")
    parser.add_argument("--start", type=int, default=0,
                        help="Offset into puzzle ID list")
    parser.add_argument("--all", action="store_true",
                        help="Run all training puzzles")
    parser.add_argument("--attempts", type=int, default=2,
                        help="Max retry attempts with self-improvement")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated puzzle IDs to solve")
    parser.add_argument("--parallel", action="store_true",
                        help="Solve puzzles in parallel using multiple models")
    args = parser.parse_args()

    # Get puzzle IDs
    if args.ids:
        puzzle_ids = [x.strip() for x in args.ids.split(",")]
    else:
        # Try local test puzzles first, then fetch all
        test_puzzles_file = Path("data/arc_test_puzzles.json")
        if not args.all and test_puzzles_file.exists():
            with open(test_puzzles_file) as f:
                all_ids = json.load(f)
            print(f"Using {len(all_ids)} puzzle IDs from test set")
        else:
            all_ids = fetch_all_training_ids()

        if args.all:
            puzzle_ids = all_ids
        else:
            puzzle_ids = all_ids[args.start:args.start + args.puzzles]

    print(f"\n=== ARC Solver: {len(puzzle_ids)} puzzles, "
          f"{args.attempts} max attempts ===\n")

    # Initialize Learner + Analyst
    from src.runtime.llm_provider import LLMProvider, get_llm
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.learner import LearnerAgent
    from src.agents.analyst import AnalystAgent

    # Build model pool
    provider = LLMProvider()
    signal_bus = get_signal_bus()
    model_pool = None

    try:
        from langchain_ollama import ChatOllama

        # Primary: DeepSeek V3.1 cloud
        deepseek = ChatOllama(
            model="deepseek-v3.1:671b-cloud",
            base_url="http://localhost:11434",
            temperature=0.3, timeout=600, num_predict=16384,
        )
        llm = deepseek

        if args.parallel:
            # Build pool: DeepSeek + local models as parallel workers
            pool_models = [("deepseek-v3.1:671b-cloud", deepseek)]
            for model_name in ["qwen3:4b", "llama3.2:latest"]:
                try:
                    local_llm = ChatOllama(
                        model=model_name,
                        base_url="http://localhost:11434",
                        temperature=0.3, timeout=300, num_predict=8192,
                    )
                    pool_models.append((model_name, local_llm))
                except Exception:
                    pass
            model_pool = pool_models
            print(f"Parallel mode: {len(model_pool)} workers — "
                  f"{', '.join(n for n, _ in model_pool)}")
        else:
            print("Using DeepSeek V3.1 (671B cloud) via Ollama")
    except Exception as e:
        print(f"Ollama unavailable ({e}), falling back to default LLM")
        llm = get_llm(remote=True)

    learner = LearnerAgent(llm=llm, signal_bus=signal_bus)
    analyst = AnalystAgent(signal_bus=signal_bus, llm=llm)

    # Solve
    results = learner.solve_arc_batch(
        puzzle_ids, max_attempts=args.attempts,
        parallel=args.parallel, model_pool=model_pool)

    # Analyst report
    print("\n" + "="*60)
    print("ANALYST REPORT")
    print("="*60)
    print(analyst.analyze(scope="arc_results"))
    print()
    print(analyst.analyze(scope="transformer_activity"))

    # Exit code based on results
    correct = sum(1 for r in results if r["status"] == "correct")
    return 0 if correct > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
