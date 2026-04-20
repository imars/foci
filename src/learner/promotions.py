# src/learner/promotions.py
"""Promotions — Milestone 2 of the self-improvement loop.

One-shot CLI tool that lands a miner-report candidate into the live
coder system prompt. Every promotion is a PR the human reviews; no
auto-promotion, no runtime service, no daemon.

Scope per docs/design/self_improvement_loop.md §8 M2:
  - coder negative examples only (§6 authority level (a))
  - human-reviewed always
  - measurement via the next natural L2 run (not a purpose-built harness)

Shape is deliberate even though we only have one candidate today. M3
adds the eval harness; M4+ adds skills and other categories. The
CANDIDATES registry is the seam those milestones hook into.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_PROMOTIONS_YAML = Path("src/agents/coder_promotions.yaml")
DEFAULT_PROVENANCE_DIR = Path("out/miner/promotions")


# ---------------------------------------------------------------------------
# Candidate taxonomy
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """A single promotable rule.

    Fields mirror the shape the miner emits in its report. When M3's
    harness lands, this is the struct it will score before promotion.
    """
    id: str
    kind: str                                   # e.g. "coder_negative_example"
    rule: str                                   # the text that lands in the coder prompt
    source_report: str                          # path to the miner report that proposed it
    source_sessions: List[str]                  # session_ids from the report
    miner_note: str = ""                        # one-line description for the record
    metric_id: Optional[str] = None             # id of the metric that measures this class
    observed_count: int = 0                     # sessions in which the class fired


# The registry IS the human-curated shortlist. Adding an entry is a code
# review (this file). Removing an entry is also a code review. That is
# the M2 gate by construction — no data path auto-promotes.
CANDIDATES: Dict[str, Candidate] = {
    "output-file-exists": Candidate(
        id="output-file-exists",
        kind="coder_negative_example",
        rule=(
            "If the task requires a named output file (e.g. display-tex.html), you "
            "MUST emit that exact filename. The tester cannot infer or rename files."
        ),
        source_report="out/miner/reports/2026-04-20-01-34.md",
        source_sessions=[
            "m0-m3-v2-2026-04-19",
            "m0-m3-v3-2026-04-19",
            "[unkn:2888b3c223b7]",
            "m3-1-verify-1776641857",
        ],
        miner_note=(
            "Coder generates code referencing an output file but fails to emit the file "
            "itself. Tester phrases as 'Output file X does not exist. Coder must create it.'"
        ),
        metric_id="output_file_exists",
        observed_count=4,
    ),
}


# ---------------------------------------------------------------------------
# YAML I/O — append-only on the invariants list
# ---------------------------------------------------------------------------

def load_promotions(path: Path = REPO_PROMOTIONS_YAML) -> Dict:
    """Read the coder_promotions.yaml file. Missing file is treated as empty."""
    if not path.exists():
        return {"invariants": []}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("invariants", [])
    return data


def save_promotions(data: Dict, path: Path = REPO_PROMOTIONS_YAML) -> None:
    """Write back with a preserved header comment so the file doesn't go
    'where did my heading go' after a round-trip.
    """
    header = (
        "# src/agents/coder_promotions.yaml\n"
        "#\n"
        "# Auto-managed by src/learner/promotions.py — do not hand-edit.\n"
        "# Milestone 2 of docs/design/self_improvement_loop.md.\n"
        "#\n"
        "# Each entry is an invariant promoted from a miner report. The resolver\n"
        "# in src/agents/coder.py appends them to the coder's system prompt as a\n"
        "# single \"Invariants (promoted)\" block. Entries accumulate; they are\n"
        "# removed only if a superseding miner observation invalidates them.\n\n"
    )
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, width=100)
    path.write_text(header + body, encoding="utf-8")


def render_invariants_block(invariants: List[Dict]) -> str:
    """Render the list as a prompt-ready markdown-ish block.

    Kept deliberately small — the coder prompt is already near its
    context-efficient sweet spot (see design §5, "Negative-example
    prompts bloat"). One line per rule, id-tagged for traceability.
    """
    if not invariants:
        return ""
    lines = [
        "Invariants (promoted from miner observations — do not remove without superseding evidence):",
        "",
    ]
    for entry in invariants:
        rid = entry.get("id", "?")
        rule = (entry.get("rule") or "").strip()
        rule_flat = " ".join(rule.split())
        lines.append(f"- [{rid}] {rule_flat}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------

@dataclass
class PromotionResult:
    candidate_id: str
    already_present: bool
    invariants_after: int
    provenance_path: Optional[Path] = None


def promote(
    candidate_id: str,
    *,
    promotions_path: Path = REPO_PROMOTIONS_YAML,
    provenance_dir: Path = DEFAULT_PROVENANCE_DIR,
    baseline_metric: Optional[Dict] = None,
    pr_link: Optional[str] = None,
    dry_run: bool = False,
) -> PromotionResult:
    """Append a candidate's rule to coder_promotions.yaml and write a
    provenance record.

    Idempotent on candidate id — re-running with the same id is a no-op
    on the YAML (but still refreshes the provenance record).
    """
    if candidate_id not in CANDIDATES:
        raise KeyError(f"unknown candidate: {candidate_id!r}. "
                       f"Known: {sorted(CANDIDATES)}")
    cand = CANDIDATES[candidate_id]

    data = load_promotions(promotions_path)
    existing_ids = {e.get("id") for e in data.get("invariants", [])}
    already = cand.id in existing_ids

    if not already:
        data["invariants"].append({
            "id": cand.id,
            "kind": cand.kind,
            "source_report": cand.source_report,
            "source_sessions": list(cand.source_sessions),
            "promoted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "observed_count": cand.observed_count,
            "rule": cand.rule,
        })
        if not dry_run:
            save_promotions(data, promotions_path)

    provenance_path: Optional[Path] = None
    if not dry_run:
        provenance_path = write_provenance_record(
            cand,
            provenance_dir=provenance_dir,
            baseline_metric=baseline_metric,
            pr_link=pr_link,
            already_present=already,
        )

    return PromotionResult(
        candidate_id=cand.id,
        already_present=already,
        invariants_after=len(data["invariants"]),
        provenance_path=provenance_path,
    )


def write_provenance_record(
    cand: Candidate,
    *,
    provenance_dir: Path,
    baseline_metric: Optional[Dict],
    pr_link: Optional[str],
    already_present: bool,
) -> Path:
    """Write a human-readable promotion record.

    The record is how we answer "was this rule effective?" once the
    harness exists (M3). Until then, the baseline number here is the
    only anchor for before/after measurement.
    """
    provenance_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S")
    path = provenance_dir / f"{ts}-{cand.id}.md"
    n = 1
    while path.exists():
        n += 1
        path = provenance_dir / f"{ts}-{cand.id}-{n}.md"

    lines: List[str] = []
    lines.append(f"# Promotion: {cand.id}")
    lines.append("")
    lines.append(f"- Candidate id: `{cand.id}`")
    lines.append(f"- Kind: `{cand.kind}`")
    lines.append(f"- Source report: `{cand.source_report}`")
    lines.append(f"- Source sessions: " + ", ".join(f"`{s}`" for s in cand.source_sessions))
    lines.append(f"- Observed in: {cand.observed_count} sessions")
    lines.append(f"- Promoted at: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`")
    lines.append(f"- Already present before this run: `{already_present}`")
    if pr_link:
        lines.append(f"- PR: {pr_link}")
    lines.append("")
    lines.append("## Rule landed")
    lines.append("")
    lines.append("> " + cand.rule)
    lines.append("")
    if cand.miner_note:
        lines.append("## Miner note")
        lines.append("")
        lines.append(cand.miner_note)
        lines.append("")
    if baseline_metric:
        lines.append("## Baseline metric (pre-promotion)")
        lines.append("")
        lines.append(f"- Metric id: `{cand.metric_id or '—'}`")
        for k, v in baseline_metric.items():
            lines.append(f"- `{k}`: `{v}`")
        lines.append("")
        lines.append(
            "Follow-up: after N natural L2 runs land in the observation log, "
            "re-run the metric query and report whether the rate dropped. "
            "No triggered benchmark in M2 — measurement is via future natural runs."
        )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m src.learner.promotions",
        description="Promote a miner candidate into the coder's system prompt (M2).",
    )
    p.add_argument("--candidate", required=False, default=None,
                   help=f"Candidate id. Known: {sorted(CANDIDATES)}")
    p.add_argument("--list", action="store_true",
                   help="List known candidates and exit.")
    p.add_argument("--pr-link", default=None, help="PR URL to record in the provenance file.")
    p.add_argument("--promotions-path", type=Path, default=REPO_PROMOTIONS_YAML)
    p.add_argument("--provenance-dir", type=Path, default=DEFAULT_PROVENANCE_DIR)
    p.add_argument("--baseline-window", default="7d",
                   help="Window for the baseline metric query (default 7d).")
    p.add_argument("--skip-baseline", action="store_true",
                   help="Skip the baseline metric query (useful in tests).")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute what would land without writing anything.")
    args = p.parse_args(argv)

    if args.list or not args.candidate:
        print("Known candidates:")
        for cid, c in CANDIDATES.items():
            print(f"  - {cid} ({c.kind}, {c.observed_count} sessions)")
            print(f"      source: {c.source_report}")
        return 0 if args.list else 2

    baseline: Optional[Dict] = None
    if not args.skip_baseline:
        cand = CANDIDATES[args.candidate]
        if cand.metric_id:
            try:
                baseline = _run_baseline_metric(cand.metric_id, args.baseline_window)
            except Exception as e:                                              # noqa: BLE001
                print(f"[promotions] baseline metric failed: {e}", file=sys.stderr)
                baseline = {"error": f"{type(e).__name__}: {e}"}

    result = promote(
        args.candidate,
        promotions_path=args.promotions_path,
        provenance_dir=args.provenance_dir,
        baseline_metric=baseline,
        pr_link=args.pr_link,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(f"[promotions] DRY RUN — candidate={result.candidate_id} "
              f"already_present={result.already_present}")
    else:
        print(f"[promotions] landed candidate={result.candidate_id} "
              f"already_present={result.already_present} "
              f"provenance={result.provenance_path}")
    return 0


def _run_baseline_metric(metric_id: str, window: str) -> Dict:
    """Dispatch to a metric module by id. Keeps the coupling one-way:
    promotions.py knows which metrics exist, metrics/* don't know about
    promotions.
    """
    if metric_id == "output_file_exists":
        from src.learner.metrics.output_file_exists import measure
        return measure(window=window)
    raise ValueError(f"unknown metric_id: {metric_id!r}")


if __name__ == "__main__":
    sys.exit(main())
