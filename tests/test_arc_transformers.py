#!/usr/bin/env python3
"""ARC Transformer Test Harness — submits puzzles to Loki and monitors results.

Usage:
    python tests/test_arc_transformers.py [--batch-size 3] [--puzzles 5]

Submits ARC puzzles to Loki in root mode, each requesting the learner to
design and train a novel transformer configuration. Monitors via SSE events.
"""
import json
import sys
import time
import urllib.request
import argparse
from pathlib import Path

API_BASE = "http://localhost:7860"
ARC_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"


def api_post(endpoint: str, data: dict) -> dict:
    """POST JSON to Loki API."""
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{API_BASE}{endpoint}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def api_get(endpoint: str) -> dict:
    """GET from Loki API."""
    with urllib.request.urlopen(f"{API_BASE}{endpoint}", timeout=30) as resp:
        return json.loads(resp.read().decode())


def stream_events(task_id: str, timeout: int = 180) -> list:
    """Stream SSE events for a task. Returns list of event dicts."""
    url = f"{API_BASE}/api/tasks/{task_id}/events"
    events = []
    start = time.time()

    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buffer = ""
            while time.time() - start < timeout:
                chunk = resp.read(4096)
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", errors="replace")

                while "\n\n" in buffer:
                    event_str, buffer = buffer.split("\n\n", 1)
                    for line in event_str.split("\n"):
                        if line.startswith("data: "):
                            try:
                                event = json.loads(line[6:])
                                events.append(event)
                                if event.get("event_type") == "stream_end":
                                    return events
                            except json.JSONDecodeError:
                                pass
    except Exception as e:
        events.append({"event_type": "error", "content": str(e)})

    return events


def fetch_puzzle_info(puzzle_id: str) -> dict:
    """Fetch puzzle metadata from GitHub."""
    url = f"{ARC_BASE}/{puzzle_id}.json"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        train = data["train"]
        test = data["test"]
        # Compute grid dimensions
        train_dims = []
        for ex in train:
            inp = ex["input"]
            out = ex["output"]
            train_dims.append(f"{len(inp)}x{len(inp[0])}→{len(out)}x{len(out[0])}")
        return {
            "id": puzzle_id,
            "n_train": len(train),
            "n_test": len(test),
            "dims": train_dims,
            "max_input_size": max(len(ex["input"]) * len(ex["input"][0]) for ex in train),
            "max_output_size": max(len(ex["output"]) * len(ex["output"][0]) for ex in train),
        }
    except Exception as e:
        return {"id": puzzle_id, "error": str(e)}


def submit_puzzle(puzzle_id: str, info: dict) -> str:
    """Submit an ARC puzzle to Loki for transformer training. Returns task_id."""
    max_dim = max(info.get("max_input_size", 100), info.get("max_output_size", 100))
    dims_str = ", ".join(info.get("dims", []))

    prompt = (
        f"Write a Python script using PyTorch BaseTrainer to train a "
        f"transformer detector for ARC-AGI dataset ID {puzzle_id}. "
        f"This has {info.get('n_train', '?')} training examples ({dims_str}). "
        f"Python script requirements: "
        f"from src.transformers.base import TransformerSpec, BaseTrainer; "
        f"fetch JSON from https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training/{puzzle_id}.json; "
        f"pad arrays to 30x30, flatten, concatenate input+output → 1800-dim features; "
        f"TransformerSpec(name='{puzzle_id}_detector', purpose='pattern detection', "
        f"domain='arc', input_dim=1800, d_model=128, nhead=4, num_layers=2); "
        f"train with BaseTrainer for 100 epochs (all examples labeled 1.0); "
        f"save to models/{puzzle_id}_detector.pth; "
        f"print ACCURACY: and MODEL_SAVED: markers. "
        f"Output filename: {puzzle_id}_detector.py"
    )

    # Use !focus prefix to bypass Loki and force pipeline directly
    # Use unique session to avoid prior output contamination
    import hashlib
    session_id = f"arc-{puzzle_id}-{hashlib.md5(str(time.time()).encode()).hexdigest()[:6]}"
    result = api_post("/api/tasks", {
        "prompt": f"!focus {prompt}",
        "session_id": session_id,
    })
    return result.get("task_id", "unknown")


def run_batch(puzzle_ids: list, results: dict):
    """Submit and monitor a batch of puzzles."""
    # Fetch puzzle info
    print(f"\n{'='*60}")
    print(f"BATCH: {len(puzzle_ids)} puzzles")
    print(f"{'='*60}")

    tasks = {}
    for pid in puzzle_ids:
        info = fetch_puzzle_info(pid)
        if "error" in info:
            print(f"  SKIP {pid}: {info['error']}")
            results[pid] = {"status": "skipped", "error": info["error"]}
            continue

        print(f"  {pid}: {info['n_train']} train, dims={info['dims']}")
        task_id = submit_puzzle(pid, info)
        tasks[pid] = task_id
        print(f"    → task_id: {task_id}")
        time.sleep(1)  # Avoid overwhelming the server

    # Monitor each task
    for pid, task_id in tasks.items():
        print(f"\n--- Monitoring {pid} (task: {task_id}) ---")
        events = stream_events(task_id, timeout=600)

        success = False
        error_msg = ""
        agents_used = []
        model_saved = False

        for evt in events:
            etype = evt.get("event_type", "")
            agent = evt.get("agent", "")
            content = evt.get("content", "")

            if etype == "agent_start":
                agents_used.append(agent)
                print(f"  [{agent}] started")
            elif etype == "agent_message":
                # Check for success markers
                if "MODEL_SAVED" in content:
                    model_saved = True
                if "ACCURACY:" in content:
                    success = True
                # Check for failure markers
                if "VALIDATION FAILED" in content:
                    success = False
                    error_msg = content[:200]
                # Truncate long messages
                short = content[:120] + ("..." if len(content) > 120 else "")
                print(f"  [{agent}] {short}")
            elif etype == "output_written":
                if "validation" not in content:
                    print(f"  [output] File written: {content[:80]}")
            elif etype == "task_complete":
                meta = evt.get("metadata", {})
                # Only mark success if we saw ACCURACY marker
                if meta.get("success") and success:
                    pass  # keep success=True
                elif not success:
                    success = False
                print(f"  [complete] pipeline_success={meta.get('success', '?')}, "
                      f"model_trained={success}")
            elif etype == "error":
                error_msg = content
                print(f"  [ERROR] {content[:120]}")

        results[pid] = {
            "status": "success" if success else "failed",
            "task_id": task_id,
            "agents": agents_used,
            "model_saved": model_saved,
            "error": error_msg if not success else "",
        }

        status = "✅" if success else "❌"
        print(f"  {status} {pid}: {'success' if success else 'failed'}")


def main():
    parser = argparse.ArgumentParser(description="ARC Transformer Test Harness")
    parser.add_argument("--batch-size", type=int, default=3,
                        help="Puzzles per batch (default: 3)")
    parser.add_argument("--puzzles", type=int, default=20,
                        help="Total puzzles to test (default: 20)")
    parser.add_argument("--start", type=int, default=0,
                        help="Start index in puzzle list (default: 0)")
    args = parser.parse_args()

    # Load puzzle IDs
    puzzles_file = Path("data/arc_test_puzzles.json")
    if puzzles_file.exists():
        with open(puzzles_file) as f:
            all_puzzles = json.load(f)
    else:
        print("No puzzle file found. Run the selection script first.")
        sys.exit(1)

    puzzles = all_puzzles[args.start:args.start + args.puzzles]
    print(f"ARC Transformer Test — {len(puzzles)} puzzles, batch_size={args.batch_size}")

    # Verify server is running and in root mode
    try:
        proactivity = api_get("/api/settings/proactivity")
        print(f"Server proactivity: {proactivity.get('proactivity')}")
        if proactivity.get("proactivity", 0) < 3:
            print("Setting root mode (proactivity=3)...")
            api_post("/api/settings/proactivity", {"level": 3})
    except Exception as e:
        print(f"Server not reachable: {e}")
        sys.exit(1)

    # Run in batches
    results = {}
    for i in range(0, len(puzzles), args.batch_size):
        batch = puzzles[i:i + args.batch_size]
        run_batch(batch, results)

    # Final report
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")

    succeeded = sum(1 for r in results.values() if r["status"] == "success")
    failed = sum(1 for r in results.values() if r["status"] == "failed")
    skipped = sum(1 for r in results.values() if r["status"] == "skipped")

    print(f"  Total: {len(results)}")
    print(f"  Success: {succeeded}")
    print(f"  Failed: {failed}")
    print(f"  Skipped: {skipped}")
    print()

    for pid, r in results.items():
        status = {"success": "✅", "failed": "❌", "skipped": "⏭️"}.get(r["status"], "?")
        print(f"  {status} {pid}: {r['status']}")
        if r.get("error"):
            print(f"      Error: {r['error'][:80]}")
        if r.get("agents"):
            print(f"      Agents: {' → '.join(r['agents'])}")

    # Save results
    results_file = Path("data/arc_test_results.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
