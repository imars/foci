# src/learner/metrics/output_file_exists.py
"""Metric: 'Output file does not exist' regression rate.

Counts sessions in the observation log whose tester_verdict events
contain the signature emitted when the coder referenced an output file
it never wrote. This is the regression class Candidate 1 of miner
report 2026-04-20-01-34.md addresses.

Shape (per M2 of docs/design/self_improvement_loop.md §8): report a
single line — window, sessions_total, sessions_with_regression, rate.
No dashboard, no historical trend. M3 will absorb this into the harness.

Reuses miner log discovery so the metric sees the same cross-worktree
corpus the miner does.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, Optional

from src.learner.miner import (
    _candidate_roots,
    _find_log_files,
    _parse_window,
    load_events,
    sessionize,
)


# Case-insensitive. Matches both the canonical signature ("Output file X
# does not exist. Coder must create it.") and the minor paraphrase the
# tester sometimes emits under incremental mode.
SIGNATURE_RE = re.compile(
    r"output\s+file\s+.+\s+does\s+not\s+exist",
    re.IGNORECASE,
)


def event_matches(event: Dict) -> bool:
    """True if ``event`` is a tester_verdict whose error_sig shows the
    output-file-missing signature. Non-tester events return False."""
    if event.get("event_type") != "tester_verdict":
        return False
    sig = (event.get("payload") or {}).get("error_sig") or ""
    return bool(SIGNATURE_RE.search(sig))


def measure(
    *,
    window: str = "7d",
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable] = None,
) -> Dict:
    """Return {window, sessions_total, sessions_with_regression, regression_rate}.

    The rate is a fraction in [0.0, 1.0]. Caller formats it.
    """
    window_str, window_delta = _parse_window(window)
    if log_paths is None:
        roots = _candidate_roots()
    else:
        from pathlib import Path as _P
        roots = [_P(p) for p in log_paths]
    files = _find_log_files(roots)
    since = datetime.now(timezone.utc) - window_delta
    events = load_events(files, since=since, project_slug=project_filter)
    summaries = sessionize(events)

    # A session "has the regression" if at least one of its
    # tester_verdict events matches. We rebuild the grouping from events
    # (cheaper than walking summaries for this check).
    from collections import defaultdict
    from src.learner.miner import _session_key
    buckets = defaultdict(list)
    for e in events:
        buckets[_session_key(e)].append(e)

    sessions_total = len(summaries)
    sessions_with = 0
    for evs in buckets.values():
        if any(event_matches(e) for e in evs):
            sessions_with += 1

    rate = (sessions_with / sessions_total) if sessions_total else 0.0
    return {
        "window": window_str,
        "sessions_total": sessions_total,
        "sessions_with_regression": sessions_with,
        "regression_rate": round(rate, 4),
        "project_filter": project_filter,
        "log_files_scanned": [str(f) for f in files],
    }


def format_summary(result: Dict) -> str:
    return (
        f"window={result['window']} "
        f"sessions_total={result['sessions_total']} "
        f"sessions_with_regression={result['sessions_with_regression']} "
        f"regression_rate={result['regression_rate']:.4f}"
    )


def main(argv: Optional[list] = None) -> int:
    # Reuse the miner's env loader so OPENROUTER_API_KEY etc. aren't
    # needed but repo-root .env still gets picked up in dev.
    from src.learner.miner import _load_env_if_available
    _load_env_if_available()

    p = argparse.ArgumentParser(
        prog="python -m src.learner.metrics.output_file_exists",
        description="Baseline regression rate for the 'output file missing' class (M2).",
    )
    p.add_argument("--window", default="7d", help="Time window — e.g. 7d, 24h, 90m (default 7d).")
    p.add_argument("--project", default=None, help="Restrict to a project slug.")
    p.add_argument("--log-path", action="append", default=None,
                   help="Override log auto-discovery. Repeatable.")
    p.add_argument("--json", action="store_true",
                   help="Emit JSON instead of a single summary line.")
    args = p.parse_args(argv)

    result = measure(
        window=args.window,
        project_filter=args.project,
        log_paths=args.log_path,
    )
    if args.json:
        import json as _json
        print(_json.dumps(result, indent=2))
    else:
        print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
