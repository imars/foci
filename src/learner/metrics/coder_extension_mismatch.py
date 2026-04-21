# src/learner/metrics/coder_extension_mismatch.py
"""Metric: 'Coder output extension diverges from architect intent' regression rate.

Counts sessions where the coder wrote a file with a niche-language
extension (.lisp, .cl, .el, .scm, .clj) but neither the architect's
manifest_name nor the project_slug carried a cue that justifies that
extension. This is the regression class addressed by P2 of miner
pass 2 (``out/miner/reports/2026-04-21-01-09-next-steps.md``): the
``bench-expression-evaluator-default-1776714438`` session wrote
``.lisp`` output despite no lisp cue anywhere in the architect's
decomposition — the planner-adjacent ``_infer_extension`` LLM
fallback hallucinated ``.lisp`` from the parenthesised arithmetic
example in the prompt.

Kept parallel to ``output_file_exists.py`` and ``lisp_validator_gap.py``
in shape and discovery behaviour — same cross-worktree corpus, same
``_parse_window`` semantics, same JSON vs summary output.

Denominator sharpening: only sessions that actually reached a
``build_outcome`` with a niche-extension output_file count. Sessions
that failed earlier (provider rate-limits, no architect) can't trip
this regression and shouldn't dilute the rate.

Noise note: without raw user_utterance text in the schema, the metric
approximates user intent from (manifest_name ∪ project_slug). A
session whose user prompt explicitly said "in Common Lisp" but whose
slug generator dropped the lisp token (e.g. project_slug
``conway-game-of-life`` for a lisp-variant Conway run) will count
as a mismatch — that's also a routing-fragility bug, just a
different one. The metric deliberately lumps both into a single
"extension routing is fragile" signal.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional, Tuple

from src.learner.miner import (
    _candidate_roots,
    _find_log_files,
    _parse_window,
    _session_key,
    load_events,
    sessionize,
)


# Extensions we consider "niche-language" — the ones where the pipeline's
# LLM-based extension inference has been observed to hallucinate from
# syntactic cues (parens, lambdas, etc.) absent an explicit user mention.
# Kept narrow on purpose; expanding requires fresh observation data.
NICHE_EXTENSIONS: Tuple[str, ...] = (".lisp", ".cl", ".el", ".scm", ".clj")

# Cues that justify a niche-language extension when present in the
# architect's manifest_name or the session's project_slug. Flat list —
# any match clears the session as intentional.
LANGUAGE_CUES: Tuple[str, ...] = (
    "lisp",
    "scheme",
    "racket",
    "clojure",
    "sbcl",
    "clisp",
    "emacs",
    "elisp",
    "guile",
)


def _niche_extension(output_file: str) -> Optional[str]:
    """Return the niche extension if `output_file` ends in one, else None."""
    if not output_file:
        return None
    lo = output_file.lower()
    for ext in NICHE_EXTENSIONS:
        if lo.endswith(ext):
            return ext
    return None


def _has_language_cue(*texts: Optional[str]) -> bool:
    """True if any of the provided strings contain a language cue token.

    Case-insensitive substring match — intentional, since cues appear
    in manifest names like ``priority_queue_common_lisp`` and in slugs
    like ``lisp-math-eval``. No word-boundary check because some
    manifest conventions collapse underscores.
    """
    joined = " ".join((t or "") for t in texts).lower()
    return any(cue in joined for cue in LANGUAGE_CUES)


def session_fires(events) -> bool:
    """True if the session fires the metric.

    Predicate: the session reached a build_outcome with a niche-extension
    output_file AND neither the architect_decomposition.manifest_name
    nor the session's project_slug (captured from either event) carries
    a language cue that would justify the extension.
    """
    manifest_name: Optional[str] = None
    project_slug: Optional[str] = None
    niche_output: Optional[str] = None
    for e in events:
        et = e.get("event_type")
        payload = e.get("payload") or {}
        if et == "architect_decomposition":
            if not manifest_name:
                manifest_name = payload.get("manifest_name") or ""
            project_slug = e.get("project_slug") or project_slug
        elif et == "build_outcome":
            out = payload.get("output_file") or ""
            if _niche_extension(out):
                niche_output = out
            project_slug = e.get("project_slug") or project_slug
    if not niche_output:
        return False
    if manifest_name is None:
        # No architect event — outside the class. Sharpened denominator
        # will also exclude this session.
        return False
    return not _has_language_cue(manifest_name, project_slug)


def _has_architect_and_niche_output(events) -> bool:
    """Denominator predicate — session reached both an architect
    decomposition and a build_outcome with a niche-extension output.
    """
    has_arch = False
    has_niche = False
    for e in events:
        et = e.get("event_type")
        if et == "architect_decomposition":
            has_arch = True
        elif et == "build_outcome":
            out = (e.get("payload") or {}).get("output_file") or ""
            if _niche_extension(out):
                has_niche = True
    return has_arch and has_niche


def event_matches(event: Dict) -> bool:
    """Per-event classifier for M3 harness historical-mode slicing.

    Historical mode asks "did this session fire?" by running this
    predicate across the session's events. The metric is intrinsically
    session-shaped (needs both an architect event and a build_outcome),
    so the per-event check is necessarily partial — it flags each
    "mismatch build_outcome" individually. The harness groups by
    session, and if any of a session's events returns True, the
    session counts. See `historical_slice` in src/learner/eval.py.

    This mirrors the approach output_file_exists takes for a
    session-shaped regression: return True on the marker event and
    let the runner de-dupe by session_id.

    Divergence from session-level ``measure()`` — not strictly
    conservative. The per-event classifier sees only ``project_slug``
    on a single event; session-level ``measure()`` sees
    ``manifest_name ∪ project_slug`` across the whole session. That
    asymmetry can cut both ways:

    * **False-negative** relative to session view: the historical
      slicer aggregates by session, so a niche-extension build_outcome
      whose slug happens to carry a cue is cleared here even if the
      session's manifest_name would also have cleared it — no miss in
      that case. But if a session has multiple build_outcomes and only
      some carry a cue-bearing slug, the slicer may miss the session
      depending on dedup order. Observed harness rate 0.0305 vs
      session-level 0.3333 on the current corpus reflects this
      under-count.
    * **False-positive** relative to session view: a session whose
      manifest_name carries a Lisp cue (e.g.
      ``priority_queue_common_lisp``) but whose project_slug is
      generic (``priority-queue``) will be flagged here — the
      classifier can't see the manifest — while session-level
      ``measure()`` correctly clears it.

    Use session-level ``measure()`` for authoritative rates. The
    per-event classifier exists so the harness can slice an explicit
    ``[start, end)`` event range without re-running the full metric.
    """
    if event.get("event_type") != "build_outcome":
        return False
    out = (event.get("payload") or {}).get("output_file") or ""
    if not _niche_extension(out):
        return False
    project_slug = event.get("project_slug") or ""
    return not _has_language_cue(project_slug)


def measure(
    *,
    window: str = "7d",
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable] = None,
) -> Dict:
    """Return {
        window, sessions_total, sessions_architect_niche_output,
        sessions_mismatch, regression_rate, mismatch_session_ids,
        project_filter, log_files_scanned
    }.

    ``sessions_total`` is the whole corpus in the window (parallel to
    output_file_exists). ``sessions_architect_niche_output`` is the
    sharpened denominator — sessions that actually reached a
    build_outcome with a niche-language extension AND had an
    architect_decomposition event. ``regression_rate`` divides
    ``sessions_mismatch`` by that sharper denominator. If the sharper
    denominator is zero the rate is 0.0 and the metric is a no-op.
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
    sessions_arch_niche = 0
    sessions_mismatch = 0
    mismatch_ids = []
    for key, evs in buckets.items():
        if not _has_architect_and_niche_output(evs):
            continue
        sessions_arch_niche += 1
        if session_fires(evs):
            sessions_mismatch += 1
            sid = next(
                (e.get("session_id") for e in evs if e.get("session_id")),
                f"[unkn:{key[1]}]",
            )
            mismatch_ids.append(sid)

    rate = (
        sessions_mismatch / sessions_arch_niche
        if sessions_arch_niche else 0.0
    )
    return {
        "window": window_str,
        "sessions_total": sessions_total,
        "sessions_architect_niche_output": sessions_arch_niche,
        "sessions_mismatch": sessions_mismatch,
        "regression_rate": round(rate, 4),
        "mismatch_session_ids": sorted(mismatch_ids),
        "project_filter": project_filter,
        "log_files_scanned": [str(f) for f in files],
    }


def format_summary(result: Dict) -> str:
    return (
        f"window={result['window']} "
        f"sessions_total={result['sessions_total']} "
        f"sessions_architect_niche_output={result['sessions_architect_niche_output']} "
        f"sessions_mismatch={result['sessions_mismatch']} "
        f"regression_rate={result['regression_rate']:.4f}"
    )


def main(argv: Optional[list] = None) -> int:
    from src.learner.miner import _load_env_if_available
    _load_env_if_available()

    p = argparse.ArgumentParser(
        prog="python -m src.learner.metrics.coder_extension_mismatch",
        description=(
            "Baseline regression rate for the 'coder output extension "
            "diverges from architect intent' class (M2 P2)."
        ),
    )
    p.add_argument("--window", default="7d",
                   help="Time window — e.g. 7d, 24h, 90m (default 7d).")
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
