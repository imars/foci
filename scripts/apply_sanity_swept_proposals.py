"""Apply land-eligible extender proposals to dsl.py + arc_learner.py.

Reads the verdicts produced by sanity_sweep_proposals.py and, for each
land_eligible proposal, reconstructs a PrimitiveProposal from the
persistence log and runs apply_proposal + apply_detector.

If a proposal's record has empty search_space, we synthesize `[{}]` so
the auto-detector can dispatch the function with no params (matches
how _evaluate_code invoked the proposal during the sanity sweep).

Writes both edited files in-place. The caller commits.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def _build_proposal(rec: Dict[str, Any]):
    from src.agents.learner_extender import PrimitiveProposal
    search_space = rec.get("search_space") or [{}]
    p = PrimitiveProposal(
        puzzle_id=rec["puzzle_id"],
        name=rec.get("name", ""),
        rationale=rec.get("rationale", ""),
        params_for_puzzle=rec.get("params_for_puzzle") or {},
        search_space=search_space,
        code=rec["code"],
        status="evaluated",
        train_matches=rec.get("train_matches", 0),
        train_total=rec.get("train_total", 0),
    )
    return p


def _load_records(log_path: Path) -> Dict[str, Dict[str, Any]]:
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
        with_ss = [r for r in recs if r.get("search_space")]
        out[pid] = (max(with_ss, key=lambda r: r["timestamp"])
                    if with_ss else max(recs, key=lambda r: r["timestamp"]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verdicts",
                        default="data/learner/sanity_sweep_results.json")
    parser.add_argument("--log",
                        default="data/learner/extender_proposals.jsonl")
    parser.add_argument("--dsl-path", default="src/transformers/dsl.py")
    parser.add_argument("--learner-path",
                        default="src/agents/arc_learner.py")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip writing files; print what would happen.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))

    from src.agents.learner_extender import (
        apply_proposal, apply_detector,
    )

    verdicts: List[Dict[str, Any]] = json.loads(
        Path(args.verdicts).read_text())
    eligible = [v for v in verdicts if v["land_eligible"]]
    if not eligible:
        print("no land-eligible proposals to apply.")
        return 0

    records = _load_records(Path(args.log))
    landed: List[Dict[str, Any]] = []

    for v in eligible:
        pid = v["source_pid"]
        rec = records.get(pid)
        if not rec:
            print(f"⚠️  no record for {pid}; skipping")
            continue

        proposal = _build_proposal(rec)
        print(f"\n---- applying {pid} / {proposal.name} ----")

        # 1) apply_proposal — splice into dsl.py
        ar = apply_proposal(proposal, dsl_path=args.dsl_path)
        if not ar["applied"]:
            print(f"  ❌ apply_proposal failed: {ar['error']}")
            continue
        if not args.dry_run:
            Path(args.dsl_path).write_text(ar["new_content"])
        print(f"  ✅ dsl.py: registered _op_{ar['op_name']}")

        # 2) apply_detector — splice into arc_learner.py
        dr = apply_detector(proposal, learner_path=args.learner_path)
        if dr.get("applied"):
            if not args.dry_run:
                Path(args.learner_path).write_text(dr["new_content"])
            print(f"  ✅ arc_learner.py: registered "
                  f"{dr['detector_name']}")
        else:
            err = dr.get("error", "")
            print(f"  ⚠️  detector skipped: {err}")

        landed.append({
            "puzzle_id": pid,
            "name": proposal.name,
            "op_name": ar["op_name"],
            "detector_applied": dr.get("applied", False),
            "detector_name": dr.get("detector_name", ""),
            "extra_solves": v.get("extra_solves", []),
        })

    print(f"\n{'='*60}")
    print(f"LANDED: {len(landed)} proposals")
    print(f"{'='*60}")
    for L in landed:
        extra = (f" (+{len(L['extra_solves'])} extra)"
                 if L["extra_solves"] else "")
        det = "with detector" if L["detector_applied"] else "no detector"
        print(f"  ✅ {L['puzzle_id']}  _op_{L['op_name']}  ({det}){extra}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
