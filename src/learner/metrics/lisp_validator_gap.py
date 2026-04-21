# src/learner/metrics/lisp_validator_gap.py
"""Metric: 'Tester rubber-stamps .lisp output' regression rate.

Counts sessions where a `.lisp` tester_verdict emitted the
"No validation rules for .lisp files" signature AND the pipeline
subsequently ended with ``success=True``. This is the regression class
addressed by P1 of miner pass 2 (`out/miner/reports/
2026-04-21-01-09-next-steps.md`): 9/10 such sessions accepted garbage.

Kept parallel to `output_file_exists.py` (the first M2 promotion) in
shape and discovery behaviour — same cross-worktree corpus, same
`_parse_window` semantics, same JSON vs summary output.

M3 will absorb this into the eval harness. Until then this script is
how the promotion's effect is measured by hand over natural L2 runs.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional

from src.learner.miner import (
    _candidate_roots,
    _find_log_files,
    _parse_window,
    _session_key,
    load_events,
    sessionize,
)


NO_RULES_RE = re.compile(
    r"no\s+validation\s+rules\s+for\s+\.(?:lisp|cl|el)",
    re.IGNORECASE,
)


def _is_lisp_no_rules_feedback(event: Dict) -> bool:
    if event.get("event_type") != "tester_verdict":
        return False
    sig = (event.get("payload") or {}).get("error_sig") or ""
    return bool(NO_RULES_RE.search(sig))


def _is_successful_build_outcome(event: Dict) -> bool:
    if event.get("event_type") != "build_outcome":
        return False
    return bool((event.get("payload") or {}).get("success"))


def _is_lisp_session(events) -> bool:
    """A session counts as a Lisp session if at least one of its
    tester_verdict events carried a .lisp/.cl/.el error_sig or a
    target_mode Lisp slug. We approximate with the 'no rules'
    feedback itself — sessions without it don't enter the denominator
    because the regression class is specifically about rubber-stamping
    *after* that feedback fired."""
    return any(_is_lisp_no_rules_feedback(e) for e in events)


def measure(
    *,
    window: str = "7d",
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable] = None,
) -> Dict:
    """Return {
        window, sessions_total, sessions_lisp_no_rules,
        sessions_rubber_stamped, regression_rate, project_filter,
        log_files_scanned
    }.

    ``sessions_total`` is the whole corpus in the window (parallel to
    output_file_exists). ``sessions_lisp_no_rules`` is the sharpened
    denominator — the count of sessions that actually hit the
    no-rules code path at least once. ``regression_rate`` divides
    ``sessions_rubber_stamped`` by that sharper denominator so the rate
    isn't diluted by non-Lisp corpus growth. If the sharper denominator
    is zero the rate is 0.0 and the metric is effectively a no-op for
    the window.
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

    buckets = defaultdict(list)
    for e in events:
        buckets[_session_key(e)].append(e)

    sessions_total = len(summaries)
    sessions_lisp_no_rules = 0
    sessions_rubber_stamped = 0
    rubber_stamped_ids = []
    for key, evs in buckets.items():
        if not _is_lisp_session(evs):
            continue
        sessions_lisp_no_rules += 1
        if any(_is_successful_build_outcome(e) for e in evs):
            sessions_rubber_stamped += 1
            rubber_stamped_ids.append(key)

    rate = (
        sessions_rubber_stamped / sessions_lisp_no_rules
        if sessions_lisp_no_rules else 0.0
    )
    return {
        "window": window_str,
        "sessions_total": sessions_total,
        "sessions_lisp_no_rules": sessions_lisp_no_rules,
        "sessions_rubber_stamped": sessions_rubber_stamped,
        "regression_rate": round(rate, 4),
        "rubber_stamped_session_ids": rubber_stamped_ids,
        "project_filter": project_filter,
        "log_files_scanned": [str(f) for f in files],
    }


def format_summary(result: Dict) -> str:
    return (
        f"window={result['window']} "
        f"sessions_total={result['sessions_total']} "
        f"sessions_lisp_no_rules={result['sessions_lisp_no_rules']} "
        f"sessions_rubber_stamped={result['sessions_rubber_stamped']} "
        f"regression_rate={result['regression_rate']:.4f}"
    )


def main(argv: Optional[list] = None) -> int:
    from src.learner.miner import _load_env_if_available
    _load_env_if_available()

    p = argparse.ArgumentParser(
        prog="python -m src.learner.metrics.lisp_validator_gap",
        description="Baseline regression rate for the '.lisp rubber-stamp' class (M2 P1).",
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
