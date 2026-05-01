"""Sanity-sweep extender proposals across the full 400-puzzle corpus.

Reads candidate full-match proposals from data/learner/extender_proposals.jsonl,
runs each one against every puzzle in data/arc_store.db, and reports:

  - source_solve: training_match=True && test_correct=True on the puzzle
    the proposal was originally generated for (must be true to land).
  - regression_risk: puzzles other than the source where training_match=True
    but test_correct=False — these would short-circuit Phase-0 with a wrong
    answer if the detector landed.
  - extra_solves: puzzles other than the source where training_match=True
    AND test_correct=True — bonus solves.

A proposal is LAND-ELIGIBLE iff:
  - source_solve is True
  - regression_risk is empty (no false-positive Phase-0 detections)

Usage:
  python scripts/sanity_sweep_proposals.py [--puzzle-id PID]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_candidates(log_path: Path) -> Dict[str, Dict[str, Any]]:
    """Most-recent code-bearing full-match record per puzzle."""
    from src.agents.learner_extender import read_proposal_outcomes
    by_pid: Dict[str, list] = defaultdict(list)
    for r in read_proposal_outcomes(
            log_path=str(log_path), outcome_class="full"):
        if r.get("name") == "my_op":
            continue
        if r.get("code"):
            by_pid[r["puzzle_id"]].append(r)
    out = {}
    for pid, recs in by_pid.items():
        # Prefer record with non-empty search_space if present, else
        # most-recent. Empty search_space → synthesize [{}] later so
        # the auto-detector tries a single no-params dispatch.
        with_ss = [r for r in recs if r.get("search_space")]
        chosen = (max(with_ss, key=lambda r: r["timestamp"])
                  if with_ss else max(recs, key=lambda r: r["timestamp"]))
        out[pid] = chosen
    return out


def _load_puzzles(db_path: Path) -> Dict[str, dict]:
    """Read every puzzle from the local cache. Returns {pid: data_dict}."""
    out: Dict[str, dict] = {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        for row in conn.execute("SELECT puzzle_id, data FROM puzzles"):
            out[row["puzzle_id"]] = json.loads(row["data"])
    finally:
        conn.close()
    return out


def _sweep_one(record: Dict[str, Any],
               puzzles: Dict[str, dict]) -> Dict[str, Any]:
    """Run one proposal across all puzzles. Returns a verdict dict."""
    from src.agents.learner_extender import _evaluate_code, _run_on_test

    code = record["code"]
    params = record.get("params_for_puzzle") or {}
    source_pid = record["puzzle_id"]

    fired_on: List[str] = []
    test_correct_on: List[str] = []
    regression_risk: List[str] = []

    for pid, data in sorted(puzzles.items()):
        train_pairs = data.get("train", [])
        test_cases = data.get("test", [])
        if not train_pairs or not test_cases:
            continue

        try:
            status, _err, matches, total, _fn, _per = _evaluate_code(
                code, params, train_pairs)
        except Exception:
            continue

        if status != "evaluated" or total == 0 or matches != total:
            continue

        fired_on.append(pid)

        # Held-out test verification.
        test_input = test_cases[0].get("input")
        test_expected = test_cases[0].get("output")
        if test_expected is None:
            continue
        try:
            ok = _run_on_test(code, params, test_input, test_expected)
        except Exception:
            ok = False

        if ok:
            test_correct_on.append(pid)
        elif pid != source_pid:
            regression_risk.append(pid)

    return {
        "source_pid": source_pid,
        "name": record["name"],
        "fired_on": fired_on,
        "test_correct_on": test_correct_on,
        "regression_risk": regression_risk,
        "source_solve": (source_pid in test_correct_on),
        "extra_solves": [p for p in test_correct_on if p != source_pid],
        "land_eligible": (
            source_pid in test_correct_on
            and not regression_risk
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="data/learner/extender_proposals.jsonl")
    parser.add_argument("--db", default="data/arc_store.db")
    parser.add_argument("--puzzle-id", default="",
                        help="Sweep just this candidate (for debugging)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))

    log_path = Path(args.log)
    db_path = Path(args.db)
    if not log_path.exists():
        print(f"missing log: {log_path}", file=sys.stderr)
        return 1
    if not db_path.exists():
        print(f"missing puzzle cache: {db_path}", file=sys.stderr)
        return 1

    candidates = _load_candidates(log_path)
    if args.puzzle_id:
        candidates = {k: v for k, v in candidates.items()
                      if k == args.puzzle_id}
        if not candidates:
            print(f"no candidate for puzzle_id={args.puzzle_id}",
                  file=sys.stderr)
            return 1

    print(f"=== Sanity-sweep: {len(candidates)} candidates × "
          f"corpus ===\n")

    puzzles = _load_puzzles(db_path)
    print(f"loaded {len(puzzles)} puzzles from {db_path}\n")

    verdicts = []
    for pid in sorted(candidates):
        rec = candidates[pid]
        print(f"---- sweeping {pid} / {rec['name']} ----")
        v = _sweep_one(rec, puzzles)
        verdicts.append(v)
        print(f"  fired_on:        {len(v['fired_on'])} puzzles")
        print(f"  test_correct_on: {len(v['test_correct_on'])} puzzles")
        print(f"  source_solve:    {v['source_solve']}")
        print(f"  extra_solves:    {v['extra_solves']}")
        print(f"  regression_risk: {v['regression_risk']}")
        print(f"  → land_eligible: {v['land_eligible']}\n")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    eligible = [v for v in verdicts if v["land_eligible"]]
    print(f"  {len(eligible)}/{len(verdicts)} candidates land-eligible:\n")
    for v in eligible:
        extra = f" (+{len(v['extra_solves'])} extra)" if v["extra_solves"] else ""
        print(f"  ✅ {v['source_pid']}  {v['name']}{extra}")
    rejected = [v for v in verdicts if not v["land_eligible"]]
    if rejected:
        print(f"\n  {len(rejected)} rejected:")
        for v in rejected:
            why = []
            if not v["source_solve"]:
                why.append("source_solve=False")
            if v["regression_risk"]:
                why.append(f"regression_risk on {v['regression_risk']}")
            print(f"  ❌ {v['source_pid']}  {v['name']}: {'; '.join(why)}")

    out_path = Path("data/learner/sanity_sweep_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verdicts, indent=2))
    print(f"\nVerdicts written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
