#!/usr/bin/env python3
"""LLM provider health-check CLI.

Quick reachability check across every configured remote provider, and
optionally a round-robin run of representative Loki-planner scenarios
against each healthy one.

Usage::

    # Fast probe only (default, ~1-2 s per provider, parallel):
    foci-venv/bin/python tools/llm_health.py

    # Full run: probe + per-provider planner scenarios (~10-30 s):
    foci-venv/bin/python tools/llm_health.py --full

    # JSON output for scripting / dashboards:
    foci-venv/bin/python tools/llm_health.py --full --json

Exit codes:
    0 — all configured providers (or, in --full mode, all healthy
        providers across all scenarios) are healthy
    1 — at least one failure
    2 — no providers configured (no API keys in env)

The same logic is exposed as the ``!health`` chat command in the
runtime — the script lets you run it from CI or a cron job without
spinning up the full server.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project root is importable when the script is run directly
# (`python tools/llm_health.py` from project root).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Probe configured LLM providers; optionally run Loki-planner "
            "scenarios round-robin against each healthy one."
        )
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "After probing, run the round-robin planner scenarios "
            "(chat / build / lookup / developer-shaped) against every "
            "healthy provider."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Emit JSON to stdout instead of human-readable tables. "
            "Combine with --full for the matrix in JSON form."
        ),
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help=(
            "Use plain ASCII tables instead of GitHub-flavoured "
            "markdown. Default is markdown (renders cleanly in terminal "
            "AND when copy-pasted into a PR or chat)."
        ),
    )
    parser.add_argument(
        "--proactivity",
        type=int, default=1,
        help="Proactivity level for scenario plan() calls (default: 1).",
    )
    args = parser.parse_args(argv)

    from src.runtime.llm_health import (
        probe_pool,
        render_matrix_table,
        render_probe_table,
        round_robin_scenarios,
        to_json,
    )

    probes = probe_pool()
    rr = None
    if args.full and any(p.ok for p in probes):
        # round_robin_scenarios re-pings internally to filter healthy,
        # so we don't have to pass the probe results in. This keeps
        # the script's two phases independently runnable.
        rr = round_robin_scenarios(proactivity=args.proactivity)

    fmt = "plain" if args.plain else "markdown"

    if args.json:
        json.dump(to_json(probes=probes, rr_result=rr), sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print("# LLM provider health\n")
        print(render_probe_table(probes, fmt=fmt))
        if rr is not None:
            print("\n## Round-robin planner scenarios\n")
            print(render_matrix_table(rr, fmt=fmt))

    if not probes:
        return 2
    if any(not p.ok for p in probes):
        return 1
    if rr is not None:
        for cell in rr["results"]:
            if not cell.ok:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
