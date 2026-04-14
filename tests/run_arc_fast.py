#!/usr/bin/env python3
"""ARC Fast Solver — transformer-first, local models, batches of 3.

Uses:
  1. Screener fleet (5 screeners) to profile each puzzle
  2. Solver transformer for direct grid prediction
  3. Local LLMs (parallel) for reasoning — NO cloud calls
  4. Analyst health monitoring between batches

Usage:
    python tests/run_arc_fast.py [--batches 3] [--batch-size 3] [--start 0]
    python tests/run_arc_fast.py --ids abc123,def456,ghi789
"""
import json
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def get_system_resources():
    """Get current system memory and CPU headroom."""
    import shutil, os, subprocess

    info = {"free_gb": 0.0, "total_gb": 0.0, "cpu_count": os.cpu_count() or 1,
            "load_avg": 0.0}

    # Memory via vm_stat on macOS
    try:
        result = subprocess.run(["vm_stat"], capture_output=True,
                                text=True, timeout=5)
        if result.returncode == 0:
            page_size = 16384
            free_pages = inactive_pages = active_pages = wired_pages = 0
            for line in result.stdout.split("\n"):
                if "page size" in line.lower():
                    try:
                        page_size = int(''.join(c for c in line if c.isdigit()))
                    except ValueError:
                        pass
                if "Pages free:" in line:
                    free_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages inactive:" in line:
                    inactive_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages active:" in line:
                    active_pages = int(line.split(":")[1].strip().rstrip("."))
                elif "Pages wired" in line:
                    wired_pages = int(line.split(":")[1].strip().rstrip("."))
            total = free_pages + active_pages + inactive_pages + wired_pages
            info["free_gb"] = (free_pages + inactive_pages) * page_size / (1024**3)
            info["total_gb"] = total * page_size / (1024**3)
    except Exception:
        pass

    # Load average
    try:
        info["load_avg"] = os.getloadavg()[0]
    except Exception:
        pass

    return info


# Approximate model memory footprint (GB) when loaded in Ollama
MODEL_MEMORY = {
    "qwen3:4b": 3.5,
    "llama3.2:latest": 2.5,
    "qwen3:1.7b": 1.8,
    "llama3.2:1b": 1.5,
    "qwen3:0.6b": 0.8,
    "qwen2:0.5b": 0.7,
    "deepseek-r1:1.5b": 1.5,
}


def build_local_pool(max_memory_gb: float = None):
    """Build a pool of local Ollama models within memory budget."""
    from langchain_ollama import ChatOllama

    # Check resources
    res = get_system_resources()
    print(f"  Resources: {res['free_gb']:.1f} GB free / "
          f"{res['total_gb']:.1f} GB total, "
          f"load={res['load_avg']:.2f}, "
          f"cores={res['cpu_count']}")

    # Budget: use 60% of free memory, max 8 GB
    if max_memory_gb is None:
        max_memory_gb = min(res["free_gb"] * 0.6, 8.0)
    print(f"  Memory budget: {max_memory_gb:.1f} GB")

    # Ranked candidates — biggest capable first
    candidates = [
        ("qwen3:4b", 300, 8192),
        ("llama3.2:latest", 300, 8192),
        ("qwen3:1.7b", 120, 4096),
        ("llama3.2:1b", 120, 4096),
    ]

    pool = []
    used_mem = 0.0
    for model, timeout, num_predict in candidates:
        mem = MODEL_MEMORY.get(model, 2.0)
        if used_mem + mem > max_memory_gb:
            print(f"  ⏭️  {model}: skipped (would exceed budget, "
                  f"{used_mem + mem:.1f} > {max_memory_gb:.1f})")
            continue
        try:
            llm = ChatOllama(
                model=model,
                base_url="http://localhost:11434",
                temperature=0.3,
                timeout=timeout,
                num_predict=num_predict,
            )
            pool.append((model, llm))
            used_mem += mem
            print(f"  ✅ {model} (+{mem:.1f} GB, "
                  f"total {used_mem:.1f} GB)")
        except Exception as e:
            print(f"  ❌ {model}: {e}")

    # Safety: cap workers to CPU count
    max_workers = max(1, res["cpu_count"] // 2)
    if len(pool) > max_workers:
        print(f"  Capping workers to {max_workers} (cpu_count/2)")
        pool = pool[:max_workers]

    return pool


def run_analyst_check(analyst, batch_num, batch_results):
    """Run Analyst health check between batches."""
    print(f"\n{'─'*50}")
    print(f"📊 ANALYST CHECK (after batch {batch_num})")
    print(f"{'─'*50}")

    # ARC results
    arc_report = analyst.analyze(scope="arc_results")
    print(arc_report)

    # Screener fleet
    screener_report = analyst.analyze(scope="screeners")
    print(screener_report)

    # System health (live resource check)
    res = get_system_resources()
    mem_pct = ((res["total_gb"] - res["free_gb"]) / res["total_gb"] * 100
               if res["total_gb"] else 0)
    load_pct = res["load_avg"] / res["cpu_count"] * 100
    mem_icon = "🟢" if mem_pct < 70 else "🟡" if mem_pct < 85 else "🔴"
    load_icon = "🟢" if load_pct < 70 else "🟡" if load_pct < 100 else "🔴"
    print(f"  {mem_icon} Memory: {mem_pct:.0f}% used "
          f"({res['free_gb']:.1f} GB free)")
    print(f"  {load_icon} Load:   {res['load_avg']:.2f} "
          f"({load_pct:.0f}% of {res['cpu_count']} cores)")

    if mem_pct > 85:
        print("  ⚠️  HIGH MEMORY PRESSURE — consider reducing pool size")
    if load_pct > 100:
        print("  ⚠️  CPU OVERLOADED — workers are competing")

    # Signals summary
    sig_report = analyst.analyze(scope="signals")
    for line in sig_report.split("\n"):
        if "total" in line.lower() or "severity" in line.lower():
            print(f"  {line.strip()}")

    # Batch-specific analysis
    correct = sum(1 for r in batch_results if r.get("status") == "correct")
    total = len(batch_results)
    if total > 0:
        print(f"\n  Batch {batch_num}: {correct}/{total} "
              f"({correct/total*100:.0f}%)")
        for r in batch_results:
            icon = {"correct": "✅", "wrong": "❌",
                    "parse_error": "⚠️", "error": "💥"}.get(r["status"], "?")
            model = r.get("model_used", "?")
            conf = r.get("transformer_confidence", 0)
            print(f"    {icon} {r['puzzle_id']}: {r['status']} "
                  f"(conf={conf:.2f}, {model}, {r['elapsed_s']}s)")

    print(f"{'─'*50}\n")


def main():
    parser = argparse.ArgumentParser(description="ARC Fast Solver")
    parser.add_argument("--batches", type=int, default=3,
                        help="Number of batches to run")
    parser.add_argument("--batch-size", type=int, default=3,
                        help="Puzzles per batch")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--ids", type=str, default=None)
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()

    # Get puzzle IDs
    if args.ids:
        all_ids = [x.strip() for x in args.ids.split(",")]
    else:
        ids_file = Path("data/arc_training_ids.json")
        if not ids_file.exists():
            print("No puzzle IDs cached. Run run_arc_solver.py first.")
            return 1
        with open(ids_file) as f:
            all_ids = json.load(f)
        all_ids = all_ids[args.start:]

    total_puzzles = min(len(all_ids), args.batches * args.batch_size)
    print(f"=== ARC Fast Solver ===")
    print(f"  {total_puzzles} puzzles in batches of {args.batch_size}")
    print(f"  {args.attempts} attempts per batch\n")

    # Build local model pool
    print("Building local model pool...")
    pool = build_local_pool()
    if not pool:
        print("No local models available!")
        return 1
    print(f"  Pool: {len(pool)} workers\n")

    # Initialize
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.learner import LearnerAgent
    from src.agents.analyst import AnalystAgent

    signal_bus = get_signal_bus()
    # Use first local model as default LLM
    primary_llm = pool[0][1]
    learner = LearnerAgent(llm=primary_llm, signal_bus=signal_bus)
    analyst = AnalystAgent(signal_bus=signal_bus, llm=primary_llm)

    # Pre-load screener fleet
    from src.transformers.screeners import get_screener_fleet
    fleet = get_screener_fleet()
    fleet.load_all()
    print(f"Screener fleet: {len(fleet.screener_names)} loaded")

    # Run batches
    all_results = []
    puzzle_offset = 0

    for batch_num in range(1, args.batches + 1):
        batch_ids = all_ids[puzzle_offset:puzzle_offset + args.batch_size]
        if not batch_ids:
            break
        puzzle_offset += args.batch_size

        print(f"\n{'='*50}")
        print(f"BATCH {batch_num}/{args.batches}: "
              f"{', '.join(batch_ids)}")
        print(f"{'='*50}")

        batch_results = learner.solve_arc_batch(
            batch_ids,
            max_attempts=args.attempts,
            parallel=True,
            model_pool=pool,
        )
        all_results.extend(batch_results)

        # Analyst health check between batches
        run_analyst_check(analyst, batch_num, batch_results)

    # Final summary
    total = len(all_results)
    correct = sum(1 for r in all_results if r["status"] == "correct")
    wrong = sum(1 for r in all_results if r["status"] == "wrong")
    errors = sum(1 for r in all_results if r["status"] in ("error", "parse_error"))

    print(f"\n{'='*50}")
    print(f"FINAL RESULTS: {correct}/{total} ({correct/total*100:.0f}%)")
    print(f"  Wrong: {wrong}, Errors: {errors}")
    print(f"{'='*50}")

    # Per-model breakdown
    by_model = {}
    for r in all_results:
        m = r.get("model_used", "?")
        by_model.setdefault(m, {"correct": 0, "total": 0})
        by_model[m]["total"] += 1
        if r["status"] == "correct":
            by_model[m]["correct"] += 1
    print("\nPer-model performance:")
    for model, stats in by_model.items():
        pct = stats["correct"] / stats["total"] * 100 if stats["total"] else 0
        print(f"  {model}: {stats['correct']}/{stats['total']} ({pct:.0f}%)")

    return 0 if correct > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
