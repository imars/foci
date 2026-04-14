#!/usr/bin/env python3
"""arc.py — Unified CLI for the Loki ARC-AGI solver.

A one-stop script for the full transformer pipeline:

  Screener fleet  →  Solver transformer  →  Per-puzzle detector  →  LLM reasoning
                                            ↑                        ↑
                            (pattern validator)           (DeepSeek V3.1 default)

COMMANDS:

  arc.py setup              Train screener fleet + solver transformer (once)
  arc.py solve <id|index>   Solve a puzzle by ID, numeric index, or 'last'
  arc.py random             Solve one randomly-picked puzzle
  arc.py batch              Solve N puzzles from the curated test set
  arc.py all                Solve all 400 training puzzles (long!)
  arc.py list               Browse cached puzzles with indices
  arc.py last               Show the last run details
  arc.py replay             Re-run the last command verbatim
  arc.py status             Show current results + fleet health
  arc.py tiers              List available transformer tiers
  arc.py concepts           Show DSL vocabulary + dataset stats
  arc.py train-concepts     Retrain ConceptTransformer on accumulated data
  arc.py help               This help

EXAMPLES:

  # First-time setup (trains screeners on 100 puzzles, ~2 minutes)
  ./arc.py setup

  # Solve a specific puzzle
  ./arc.py solve 99fa7670

  # Solve by numeric index from the cached list
  ./arc.py solve 42
  ./arc.py solve last           # re-solve last puzzle

  # Browse available puzzles
  ./arc.py list                 # show first 40
  ./arc.py list --start 100 --count 50

  # Pick a random puzzle and solve
  ./arc.py random

  # Solve 5 curated puzzles with 2 retry attempts
  ./arc.py batch --puzzles 5 --attempts 2

  # Re-run whatever you did last
  ./arc.py last                 # show details
  ./arc.py replay               # actually re-run

  # Use a smaller transformer tier
  ./arc.py solve 99fa7670 --tier micro

  # Parallel solving with local model pool
  ./arc.py batch --puzzles 10 --parallel

  # Check last run results and fleet health
  ./arc.py status

TIERS (transformer architecture sizes):

  micro   d16/h1/l1    ~98K params   fastest, smallest
  tiny    d32/h2/l1    ~195K params  default
  small   d64/h2/l1    ~397K params
  medium  d128/h4/l2   ~1.4M params
  large   d256/h8/l2   ~3.1M params

OUTPUTS:

  data/arc_solver_results.json       per-puzzle results
  data/transformer_activity.json     telemetry log
  config/knowledge/arc-solver.yaml   learner-grown strategies
  models/*.pth                       trained models

REQUIREMENTS:

  - Ollama running locally (http://localhost:11434)
  - deepseek-v3.1:671b-cloud available: `ollama pull deepseek-v3.1:671b-cloud`
  - Python deps: torch, numpy, langchain_ollama, pyyaml
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

USAGE = __doc__

LAST_RUN_FILE = ROOT / "data/arc_last_run.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_all_ids():
    """Load the cached 400 ARC training puzzle IDs."""
    ids_file = ROOT / "data/arc_training_ids.json"
    if not ids_file.exists():
        return None
    with open(ids_file) as f:
        return json.load(f)


def _resolve_puzzle(token: str):
    """Resolve a token to a puzzle ID.

    Token can be:
      - 8-char hex puzzle ID (e.g. 99fa7670) — returned as-is
      - integer index into the cached training set
      - "last" — first puzzle from last run
    """
    token = token.strip()
    if token == "last":
        last = _load_last_run()
        if last and last.get("ids"):
            return last["ids"][0]
        return None

    # Numeric index
    if token.isdigit():
        idx = int(token)
        all_ids = _load_all_ids()
        if all_ids and 0 <= idx < len(all_ids):
            return all_ids[idx]
        return None

    # Treat as direct ID (8 hex chars typical, but don't enforce)
    return token


def _save_last_run(command: str, ids, **kwargs):
    """Persist the last run state for replay."""
    import time as _t
    state = {
        "command": command,
        "ids": list(ids) if ids else [],
        "timestamp": _t.time(),
        **kwargs,
    }
    LAST_RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LAST_RUN_FILE, "w") as f:
        json.dump(state, f, indent=2)


def _load_last_run():
    """Load the last run state, or None."""
    if not LAST_RUN_FILE.exists():
        return None
    try:
        with open(LAST_RUN_FILE) as f:
            return json.load(f)
    except Exception:
        return None


def cmd_help(args):
    print(USAGE)
    return 0


def cmd_tiers(args):
    from src.agents.learner import LearnerAgent
    print("Available transformer tiers:\n")
    print(f"  {'tier':<8} {'d_model':<8} {'heads':<6} {'layers':<7} "
          f"{'~params':<10}")
    print(f"  {'-'*8} {'-'*8} {'-'*6} {'-'*7} {'-'*10}")

    for name, (d, h, l) in LearnerAgent.TRANSFORMER_TIERS.items():
        # Rough estimate using input_dim=1800
        from src.transformers.base import TransformerSpec, BaseTrainer
        spec = TransformerSpec(name='t', purpose='t', domain='arc',
                               input_dim=1800, d_model=d, nhead=h,
                               num_layers=l)
        trainer = BaseTrainer(spec)
        n_params = sum(p.numel() for p in trainer.model.parameters())
        default_mark = " (default)" if name == LearnerAgent.DEFAULT_TIER else ""
        print(f"  {name:<8} d{d:<7} {h:<6} {l:<7} "
              f"{n_params:>9,}{default_mark}")
    return 0


def cmd_setup(args):
    """Train the screener fleet + solver transformer."""
    print("=== Setting up ARC solver ===\n")

    # Check Ollama is reachable
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags",
                                     timeout=3) as resp:
            tags = json.loads(resp.read().decode())
            has_deepseek = any("deepseek-v3.1:671b-cloud" in m.get("name", "")
                               for m in tags.get("models", []))
            if not has_deepseek:
                print("⚠️  deepseek-v3.1:671b-cloud not found in Ollama.")
                print("    Run: ollama pull deepseek-v3.1:671b-cloud")
    except Exception as e:
        print(f"⚠️  Cannot reach Ollama at localhost:11434: {e}")
        print("    Start Ollama with: ollama serve")
        return 1

    # Ensure puzzle IDs are cached
    ids_file = ROOT / "data/arc_training_ids.json"
    if not ids_file.exists():
        print("Fetching ARC-AGI-1 puzzle IDs from GitHub...")
        ids_file.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://api.github.com/repos/fchollet/ARC-AGI/"
               "contents/data/training")
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github.v3+json")
        req.add_header("User-Agent", "foci-arc-solver")
        with urllib.request.urlopen(req, timeout=30) as resp:
            contents = json.loads(resp.read().decode())
        ids = sorted([item["name"].replace(".json", "")
                      for item in contents if item["name"].endswith(".json")])
        with open(ids_file, "w") as f:
            json.dump(ids, f, indent=2)
        print(f"  Cached {len(ids)} puzzle IDs to {ids_file}")

    # Run the screener training
    import subprocess
    result = subprocess.run(
        [sys.executable, "-u", "tests/train_screeners.py",
         "--puzzles", str(args.puzzles)],
        cwd=str(ROOT),
    )
    return result.returncode


def cmd_solve(args):
    """Solve a single puzzle by ID, index, or 'last'."""
    pid = _resolve_puzzle(args.id)
    if pid is None:
        print(f"❌ Could not resolve puzzle: {args.id!r}")
        print("   Try an 8-char ID, a numeric index (0-399), or 'last'.")
        return 1
    print(f"🎯 Solving puzzle: {pid}\n")
    rc = _run_solver(ids=[pid], attempts=args.attempts,
                     tier=args.tier, parallel=False)
    _save_last_run("solve", [pid], attempts=args.attempts, tier=args.tier)
    return rc


def cmd_random(args):
    """Pick a random puzzle and solve."""
    all_ids = _load_all_ids()
    if all_ids is None:
        print("Run './arc.py setup' first to fetch puzzle IDs.")
        return 1
    random.seed(args.seed or None)
    pid = random.choice(all_ids)
    print(f"🎲 Random puzzle: {pid}\n")
    rc = _run_solver(ids=[pid], attempts=args.attempts,
                     tier=args.tier, parallel=False)
    _save_last_run("random", [pid], attempts=args.attempts, tier=args.tier)
    return rc


def cmd_batch(args):
    """Solve a batch of puzzles."""
    # Resolve batch puzzle IDs first so we can save them
    all_ids = _load_all_ids() or []
    test_file = ROOT / "data/arc_test_puzzles.json"
    if test_file.exists():
        with open(test_file) as f:
            base_ids = json.load(f)
    else:
        base_ids = all_ids
    batch_ids = base_ids[args.start:args.start + args.puzzles]
    rc = _run_solver(
        ids=batch_ids, attempts=args.attempts,
        tier=args.tier, parallel=args.parallel)
    _save_last_run("batch", batch_ids, start=args.start,
                   puzzles=args.puzzles, attempts=args.attempts,
                   tier=args.tier, parallel=args.parallel)
    return rc


def cmd_all(args):
    """Solve all 400 training puzzles."""
    all_ids = _load_all_ids() or []
    rc = _run_solver(
        ids=all_ids, attempts=args.attempts,
        tier=args.tier, parallel=args.parallel)
    _save_last_run("all", all_ids, attempts=args.attempts,
                   tier=args.tier, parallel=args.parallel)
    return rc


def cmd_list(args):
    """List puzzle IDs with their indices, paginated."""
    all_ids = _load_all_ids()
    if all_ids is None:
        print("Run './arc.py setup' first to fetch puzzle IDs.")
        return 1

    start = args.start
    count = args.count
    end = min(start + count, len(all_ids))

    print(f"=== ARC training puzzles ({start}-{end - 1} of "
          f"{len(all_ids)}) ===\n")

    # Pretty-print in 4 columns
    cols = 4
    for i in range(start, end, cols):
        row = []
        for j in range(cols):
            idx = i + j
            if idx >= end:
                break
            row.append(f"  [{idx:3d}] {all_ids[idx]}")
        print("".join(row))

    print(f"\nUse: ./arc.py solve <index>  or  ./arc.py solve <id>")
    print(f"Next page: ./arc.py list --start {end}")
    return 0


def cmd_last(args):
    """Show the last run."""
    last = _load_last_run()
    if not last:
        print("No previous run recorded.")
        return 1

    import time as _t
    age = _t.time() - last.get("timestamp", 0)
    age_str = _format_age(age)

    print(f"=== Last run ({age_str} ago) ===")
    print(f"  Command: {last.get('command', '?')}")
    print(f"  Puzzles: {len(last.get('ids', []))}")
    if last.get("ids"):
        ids = last["ids"]
        if len(ids) <= 10:
            print(f"  IDs:     {', '.join(ids)}")
        else:
            print(f"  IDs:     {', '.join(ids[:5])} ... "
                  f"({len(ids) - 5} more)")
    for k in ("tier", "attempts", "parallel", "start", "puzzles"):
        if k in last and last[k] is not None:
            print(f"  {k}: {last[k]}")
    print(f"\nReplay with: ./arc.py replay")
    return 0


def cmd_concepts(args):
    """Show DSL vocabulary and dataset stats."""
    from src.transformers.concept_transformer import (
        VOCAB, get_concept_dataset, get_concept_transformer,
    )

    dataset = get_concept_dataset()
    n_examples = dataset.count()

    ct = get_concept_transformer()
    loaded = ct.load() if not ct.is_loaded else True

    print("=== ConceptTransformer DSL ===\n")
    print(f"Vocabulary: {len(VOCAB)} tokens")
    print(f"Training examples: {n_examples}")
    print(f"Model loaded: {loaded}")

    # Group vocab by category for readability
    cats = [
        ("Operations (15)", VOCAB[:15]),
        ("Spatial properties (10)", VOCAB[15:25]),
        ("Object types (10)", VOCAB[25:35]),
        ("Colors (10)", VOCAB[35:45]),
        ("Size relations (5)", VOCAB[45:50]),
        ("Spatial relations (8)", VOCAB[50:58]),
        ("Quantity/structure (6)", VOCAB[58:64]),
    ]
    print("\nVocabulary by category:")
    for label, toks in cats:
        print(f"  {label}: {', '.join(toks)}")
    return 0


def cmd_train_concepts(args):
    """Retrain the ConceptTransformer on accumulated examples."""
    from src.transformers.concept_transformer import (
        get_concept_dataset, get_concept_transformer,
    )

    dataset = get_concept_dataset()
    n = dataset.count()
    if n < 5:
        print(f"Need at least 5 examples to train (have {n}).")
        print("Solve more puzzles successfully to accumulate training data.")
        return 1

    print(f"Loading {n} training examples...")
    examples = dataset.load_all()
    if not examples:
        print("Failed to load examples.")
        return 1

    ct = get_concept_transformer()
    metrics = ct.train(examples, epochs=args.epochs, verbose=True)

    print(f"\nDone. Model saved to models/concept_transformer.pth")
    print(f"  Final loss: {metrics.get('train_loss', 0):.4f}")
    print(f"  Examples:   {metrics.get('n_examples', 0)}")
    return 0


def cmd_replay(args):
    """Re-run the last command with the same arguments."""
    last = _load_last_run()
    if not last:
        print("No previous run to replay.")
        return 1

    ids = last.get("ids", [])
    if not ids:
        print("Last run has no puzzle IDs to replay.")
        return 1

    print(f"🔁 Replaying last run: {last.get('command')} "
          f"({len(ids)} puzzles)\n")

    return _run_solver(
        ids=ids,
        attempts=last.get("attempts", 1),
        tier=last.get("tier"),
        parallel=last.get("parallel", False),
    )


def _format_age(seconds: float) -> str:
    """Format a duration in human-readable form."""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds / 60)}m"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h"
    return f"{int(seconds / 86400)}d"


def cmd_status(args):
    """Show last run results + fleet health."""
    print("=" * 60)
    print("ARC SOLVER STATUS")
    print("=" * 60)

    # Last results
    results_file = ROOT / "data/arc_solver_results.json"
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        total = len(results)
        correct = sum(1 for r in results if r.get("status") == "correct")
        wrong = sum(1 for r in results if r.get("status") == "wrong")
        errors = sum(1 for r in results
                     if r.get("status") in ("error", "parse_error"))
        print(f"\n📊 Last run: {correct}/{total} "
              f"({correct / total * 100:.0f}%)" if total else "\nNo results yet")
        if total:
            print(f"   Wrong: {wrong}, Errors: {errors}")
            avg_t = sum(r.get("elapsed_s", 0) for r in results) / total
            print(f"   Avg time: {avg_t:.0f}s/puzzle")
    else:
        print("\n📊 No results yet. Run './arc.py solve <id>' first.")

    # Strategy rules count
    strategies = ROOT / "config/knowledge/arc-solver.yaml"
    if strategies.exists():
        import yaml
        with open(strategies) as f:
            data = yaml.safe_load(f)
        n_rules = len(data.get("coder_rules", []))
        print(f"\n📚 Strategy rules: {n_rules}")

    # Fleet health via Analyst
    try:
        from src.runtime.signal_bus import get_signal_bus
        from src.agents.analyst import AnalystAgent
        analyst = AnalystAgent(signal_bus=get_signal_bus())

        print()
        print(analyst.analyze(scope="screeners"))
        print()
        print(analyst.analyze(scope="transformer_activity"))
    except Exception as e:
        print(f"\n⚠️  Analyst unavailable: {e}")

    return 0


def _run_solver(ids=None, puzzles=5, start=0, attempts=1,
                tier=None, parallel=False, all_puzzles=False):
    """Shared solver invocation."""
    from src.runtime.llm_provider import LLMProvider, get_llm
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.learner import LearnerAgent
    from src.agents.analyst import AnalystAgent

    # Resolve puzzle IDs
    if ids is None:
        ids_file = ROOT / "data/arc_training_ids.json"
        test_file = ROOT / "data/arc_test_puzzles.json"
        if all_puzzles and ids_file.exists():
            with open(ids_file) as f:
                puzzle_ids = json.load(f)
        elif test_file.exists():
            with open(test_file) as f:
                all_ids = json.load(f)
            puzzle_ids = all_ids[start:start + puzzles]
        else:
            print("Run './arc.py setup' first to cache puzzle IDs.")
            return 1
    else:
        puzzle_ids = ids

    if not puzzle_ids:
        print("No puzzles to solve.")
        return 1

    print(f"=== Solver: {len(puzzle_ids)} puzzles, "
          f"tier={tier or 'tiny'}, attempts={attempts}"
          f"{', parallel' if parallel else ''} ===\n")

    # Build LLM
    signal_bus = get_signal_bus()
    model_pool = None

    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model="deepseek-v3.1:671b-cloud",
            base_url="http://localhost:11434",
            temperature=0.3, timeout=600, num_predict=16384,
        )
        print("Using DeepSeek V3.1 (671B cloud)")

        if parallel:
            model_pool = [("deepseek-v3.1:671b-cloud", llm)]
            for name in ["qwen3:4b", "llama3.2:latest"]:
                try:
                    model_pool.append((name, ChatOllama(
                        model=name,
                        base_url="http://localhost:11434",
                        temperature=0.3, timeout=300, num_predict=8192,
                    )))
                except Exception:
                    pass
            print(f"Parallel pool: {len(model_pool)} workers")
    except Exception as e:
        print(f"Ollama fallback: {e}")
        llm = get_llm(remote=True)

    # Solve
    learner = LearnerAgent(llm=llm, signal_bus=signal_bus)
    analyst = AnalystAgent(signal_bus=signal_bus, llm=llm)
    results = learner.solve_arc_batch(
        puzzle_ids, max_attempts=attempts,
        parallel=parallel, model_pool=model_pool, tier=tier)

    # Analyst report
    print("\n" + "=" * 60)
    print("ANALYST REPORT")
    print("=" * 60)
    print(analyst.analyze(scope="arc_results"))
    print()
    print(analyst.analyze(scope="transformer_activity"))

    correct = sum(1 for r in results if r["status"] == "correct")
    return 0 if correct > 0 else 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="arc.py",
        description="Loki ARC-AGI solver CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run './arc.py help' for detailed examples.",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    # setup
    p_setup = sub.add_parser("setup", help="Train screeners + solver transformer")
    p_setup.add_argument("--puzzles", type=int, default=100)
    p_setup.set_defaults(func=cmd_setup)

    # solve
    p_solve = sub.add_parser("solve", help="Solve a puzzle by ID")
    p_solve.add_argument("id", help="Puzzle ID (e.g. 99fa7670)")
    p_solve.add_argument("--attempts", type=int, default=1)
    p_solve.add_argument("--tier", choices=["micro", "tiny", "small",
                                             "medium", "large"], default=None)
    p_solve.set_defaults(func=cmd_solve)

    # random
    p_rand = sub.add_parser("random", help="Solve a random puzzle")
    p_rand.add_argument("--attempts", type=int, default=1)
    p_rand.add_argument("--seed", type=int, default=None)
    p_rand.add_argument("--tier", choices=["micro", "tiny", "small",
                                            "medium", "large"], default=None)
    p_rand.set_defaults(func=cmd_random)

    # batch
    p_batch = sub.add_parser("batch", help="Solve a batch of puzzles")
    p_batch.add_argument("--puzzles", type=int, default=5)
    p_batch.add_argument("--start", type=int, default=0)
    p_batch.add_argument("--attempts", type=int, default=2)
    p_batch.add_argument("--parallel", action="store_true")
    p_batch.add_argument("--tier", choices=["micro", "tiny", "small",
                                             "medium", "large"], default=None)
    p_batch.set_defaults(func=cmd_batch)

    # all
    p_all = sub.add_parser("all", help="Solve all 400 training puzzles")
    p_all.add_argument("--attempts", type=int, default=2)
    p_all.add_argument("--parallel", action="store_true")
    p_all.add_argument("--tier", choices=["micro", "tiny", "small",
                                           "medium", "large"], default=None)
    p_all.set_defaults(func=cmd_all)

    # status
    p_status = sub.add_parser("status", help="Show results + fleet health")
    p_status.set_defaults(func=cmd_status)

    # list
    p_list = sub.add_parser("list", help="List puzzles with indices")
    p_list.add_argument("--start", type=int, default=0)
    p_list.add_argument("--count", type=int, default=40)
    p_list.set_defaults(func=cmd_list)

    # last
    p_last = sub.add_parser("last", help="Show the last run")
    p_last.set_defaults(func=cmd_last)

    # replay
    p_replay = sub.add_parser("replay", help="Re-run the last command")
    p_replay.set_defaults(func=cmd_replay)

    # tiers
    p_tiers = sub.add_parser("tiers", help="List transformer tiers")
    p_tiers.set_defaults(func=cmd_tiers)

    # concepts
    p_concepts = sub.add_parser("concepts",
                                 help="Show DSL vocabulary + dataset stats")
    p_concepts.set_defaults(func=cmd_concepts)

    # train-concepts
    p_train = sub.add_parser("train-concepts",
                              help="Retrain ConceptTransformer on accumulated data")
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.set_defaults(func=cmd_train_concepts)

    # help
    p_help = sub.add_parser("help", help="Show detailed help")
    p_help.set_defaults(func=cmd_help)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "func", None):
        print(USAGE)
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
