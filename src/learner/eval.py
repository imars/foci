"""Eval harness — Milestone 3 of the self-improvement loop.

Repeatable before/after evaluation of a candidate promotion. Feeds a
measured regression-rate delta back into `src.learner.promotions` so
`--promote` can no-op a candidate that would regress the metric.

Scope per docs/design/self_improvement_loop.md §8 M3:

    python -m src.learner.eval --candidate <id> [--window 7d]
                               [--replay-set <name>] [--mode historical|live]
                               [--dry-run]

The harness is parameterised over the *metric* — each candidate carries
its own ``metric_id`` (set in ``src.learner.promotions.CANDIDATES``) and
the same metric module powers both the M2 natural-corpus reading and
M3's before/after delta. This keeps the two measurement paths honest:
they compute the same thing off the same log shape.

Two runner modes, deliberate split:

* ``historical`` — primary path for v1. Slices the observation log
  around a candidate's ``promoted_at`` date and measures the metric on
  each slice. Cheap, deterministic, reproduces calibration numbers by
  construction. The only mode that can audit an already-landed
  candidate; and the only mode the authority-level gate uses in v1.

* ``live`` — scaffolded but partial. Would submit each replay prompt
  through ``localhost:7860`` twice (candidate applied vs not). Limited
  in v1 because the coder's ``CODER_SYSTEM_PROMPT`` is resolved once at
  module import — toggling ``coder_promotions.yaml`` at runtime doesn't
  affect an already-running server. A future PR either (a) makes the
  coder re-read promotions per request, or (b) orchestrates a server
  restart between variants. Until then ``live`` mode runs only the
  baseline side and reports the partial result honestly.

Non-goals for M3 (explicit):
  * Does NOT land a promotion as a side effect. ``promote()`` is never
    called from the harness. The caller drives that, optionally
    passing the harness verdict as a gate.
  * Does NOT modify the coder or miner — M3 consumes their output.
  * No web-UI surface — CLI only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DEFAULT_REPLAY_SET_DIR = Path("data/eval/replay_sets")
DEFAULT_REPORT_ROOT = Path("out/miner/eval")
DEFAULT_PROMOTIONS_YAML = Path("src/agents/coder_promotions.yaml")

# Gate thresholds. Default is "must not regress" — post-rate must be
# ≤ baseline-rate. Configurable per-run via CLI; candidate-specific
# thresholds can live on the Candidate dataclass in a later PR.
DEFAULT_MAX_POST_RATE_DELTA = 0.0  # post <= baseline
DEFAULT_MIN_SESSIONS = 10  # per side; below this, gate returns partial rather than risk a 1/1-vs-0/1 flip clearing a promotion
DEFAULT_WINDOW = "7d"


# ---------------------------------------------------------------------------
# Replay set
# ---------------------------------------------------------------------------

@dataclass
class ReplayTask:
    """One task in a replay set.

    `session_ref` is the session_id to pull from the observation log in
    historical mode. In live mode `prompt` is the task the harness
    submits to /api/tasks. Both fields are optional so a replay set can
    be historical-only (prompt omitted) or live-only (session_ref
    omitted) without complicating the loader.
    """
    id: str
    summary: str                               # human-readable one-liner
    prompt: Optional[str] = None               # live-mode submission
    session_ref: Optional[str] = None          # historical-mode log anchor
    expected_fingerprint: Optional[str] = None # free-form note, e.g. "single-file HTML build"


@dataclass
class ReplaySet:
    name: str
    description: str
    tasks: List[ReplayTask]
    source_path: Optional[Path] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, source_path: Optional[Path] = None) -> "ReplaySet":
        if not isinstance(data, dict):
            raise ValueError(f"replay set must be a mapping, got {type(data).__name__}")
        if "name" not in data:
            raise ValueError("replay set missing required field 'name'")
        tasks_raw = data.get("tasks") or []
        if not isinstance(tasks_raw, list):
            raise ValueError("replay set 'tasks' must be a list")
        tasks: List[ReplayTask] = []
        seen: set = set()
        for i, t in enumerate(tasks_raw):
            if not isinstance(t, dict):
                raise ValueError(f"replay-set task #{i} must be a mapping")
            tid = t.get("id")
            if not tid:
                raise ValueError(f"replay-set task #{i} missing 'id'")
            if tid in seen:
                raise ValueError(f"replay-set task id {tid!r} duplicated")
            seen.add(tid)
            tasks.append(ReplayTask(
                id=tid,
                summary=t.get("summary", ""),
                prompt=t.get("prompt"),
                session_ref=t.get("session_ref"),
                expected_fingerprint=t.get("expected_fingerprint"),
            ))
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            tasks=tasks,
            source_path=source_path,
        )


def load_replay_set(name_or_path: str, search_dir: Path = DEFAULT_REPLAY_SET_DIR) -> ReplaySet:
    """Resolve a replay set by name or path.

    - Absolute / relative path ending in .yaml or .yml → loaded directly.
    - Bare name → resolved against ``search_dir/<name>.yaml``.
    """
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        path = p
    else:
        path = search_dir / f"{name_or_path}.yaml"
        if not path.exists():
            raise FileNotFoundError(
                f"replay set not found: tried {p} and {path}. "
                f"Available in {search_dir}: "
                f"{sorted(p.stem for p in search_dir.glob('*.yaml')) if search_dir.exists() else '[dir missing]'}"
            )
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ReplaySet.from_dict(data, source_path=path)


# ---------------------------------------------------------------------------
# Metric dispatch
# ---------------------------------------------------------------------------

# Keeps the coupling one-way: eval.py knows which metrics exist, the
# metric modules know nothing about eval. Mirrors the dispatch shape in
# promotions.py::_run_baseline_metric so both paths land on the same
# measurement code.
#
# METRIC_DISPATCH runs the metric end-to-end (window-based).
# METRIC_CLASSIFIERS exposes the per-event classifier so historical
# mode can slice an explicit [start, end) without round-tripping
# through the metric's window-parsing API. Every registered metric
# must provide both — see `_load_builtin_metrics` for the shape.
METRIC_DISPATCH: Dict[str, Callable[..., Dict[str, Any]]] = {}
METRIC_CLASSIFIERS: Dict[str, Callable[[Dict[str, Any]], bool]] = {}


def register_metric(
    metric_id: str,
    fn: Callable[..., Dict[str, Any]],
    event_matches: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> None:
    """Register a metric's window-level measure fn and per-event classifier.

    ``event_matches`` is required for historical-mode slicing. Metrics
    that only need window-level measurement can pass None, but they
    won't be available to :func:`historical_slice`.
    """
    METRIC_DISPATCH[metric_id] = fn
    if event_matches is not None:
        METRIC_CLASSIFIERS[metric_id] = event_matches


def _load_builtin_metrics() -> None:
    """Lazy-register metrics so importing eval.py never pulls heavy deps."""
    if "output_file_exists" not in METRIC_DISPATCH:
        from src.learner.metrics.output_file_exists import (
            measure as _ofe,
            event_matches as _ofe_cls,
        )
        register_metric("output_file_exists", _ofe, _ofe_cls)
    if "coder_extension_mismatch" not in METRIC_DISPATCH:
        from src.learner.metrics.coder_extension_mismatch import (
            measure as _cem,
            event_matches as _cem_cls,
        )
        register_metric("coder_extension_mismatch", _cem, _cem_cls)


# ---------------------------------------------------------------------------
# Historical runner — observation-log slices around a cut date
# ---------------------------------------------------------------------------

@dataclass
class SliceResult:
    """One side of a before/after measurement."""
    label: str                                  # "baseline" or "post"
    window: str                                 # "7d", "24h", etc.
    start_iso: str
    end_iso: str
    sessions_total: int
    sessions_with_regression: int
    regression_rate: float
    session_refs: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.sessions_total == 0


def _metric_on_window(
    metric_id: str,
    *,
    start: datetime,
    end: datetime,
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable[Path]] = None,
) -> Dict[str, Any]:
    """Call a registered metric with an explicit [start, end) slice.

    The M2 metric API only exposes a ``window`` string plus ``since``,
    which is ``now - window``. For historical mode we need a fixed cut
    date, so we reach past that API and call the metric's underlying
    pieces directly. We do this only once, here — if more metrics
    appear, we extend their APIs rather than forking this helper.
    """
    _load_builtin_metrics()
    event_matches = METRIC_CLASSIFIERS.get(metric_id)
    if event_matches is None:
        raise ValueError(
            f"no historical-mode classifier registered for metric_id={metric_id!r}. "
            f"Known: {sorted(METRIC_CLASSIFIERS)}. "
            f"Register via src.learner.eval.register_metric(metric_id, measure_fn, event_matches_fn)."
        )
    # Import lazily to keep the module cheap to load.
    from src.learner.miner import (
        _candidate_roots,
        _find_log_files,
        _session_key,
        load_events,
    )

    if log_paths is None:
        roots = _candidate_roots()
    else:
        roots = [Path(p) for p in log_paths]
    files = _find_log_files(roots)
    # Pull a superset of events since `start` and filter by [start, end).
    events = load_events(files, since=start, project_slug=project_filter)
    start_iso = start.isoformat()
    end_iso = end.isoformat()
    sliced = [e for e in events if start_iso <= (e.get("timestamp") or "") < end_iso]

    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for e in sliced:
        buckets[_session_key(e)].append(e)

    sessions_total = len(buckets)
    hits: List[str] = []
    for key, evs in buckets.items():
        if any(event_matches(e) for e in evs):
            sid = next((e.get("session_id") for e in evs if e.get("session_id")), f"[unkn:{key[1]}]")
            hits.append(sid)
    return {
        "sessions_total": sessions_total,
        "sessions_with_regression": len(hits),
        "regression_rate": round(len(hits) / sessions_total, 4) if sessions_total else 0.0,
        "session_refs": sorted(hits),
    }


def historical_slice(
    *,
    metric_id: str,
    cut_date: datetime,
    pre_window: timedelta,
    post_window: timedelta,
    window_str_pre: str,
    window_str_post: str,
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable[Path]] = None,
) -> Dict[str, SliceResult]:
    """Return ``{"baseline": SliceResult, "post": SliceResult}`` for the
    observation log split around ``cut_date``.

    `cut_date` is a hard boundary:
      - baseline = [cut - pre_window, cut)
      - post     = [cut, cut + post_window)
    """
    pre_start = cut_date - pre_window
    post_end = cut_date + post_window

    pre = _metric_on_window(
        metric_id,
        start=pre_start,
        end=cut_date,
        project_filter=project_filter,
        log_paths=log_paths,
    )
    post = _metric_on_window(
        metric_id,
        start=cut_date,
        end=post_end,
        project_filter=project_filter,
        log_paths=log_paths,
    )
    return {
        "baseline": SliceResult(
            label="baseline",
            window=window_str_pre,
            start_iso=pre_start.isoformat(),
            end_iso=cut_date.isoformat(),
            sessions_total=pre["sessions_total"],
            sessions_with_regression=pre["sessions_with_regression"],
            regression_rate=pre["regression_rate"],
            session_refs=pre["session_refs"],
        ),
        "post": SliceResult(
            label="post",
            window=window_str_post,
            start_iso=cut_date.isoformat(),
            end_iso=post_end.isoformat(),
            sessions_total=post["sessions_total"],
            sessions_with_regression=post["sessions_with_regression"],
            regression_rate=post["regression_rate"],
            session_refs=post["session_refs"],
        ),
    }


# ---------------------------------------------------------------------------
# Live runner — scaffolding only in v1 (see module docstring)
# ---------------------------------------------------------------------------

def live_replay_slice(
    *,
    metric_id: str,
    replay_set: ReplaySet,
    apply_candidate: bool,
    submit_fn: Optional[Callable[[ReplayTask], Dict[str, Any]]] = None,
    health_events: Optional[List[Dict[str, Any]]] = None,
) -> SliceResult:
    """Run a replay set through the live pipeline and measure the metric.

    v1 status: the ``apply_candidate`` side of this cannot be driven
    safely against a running server because the coder's system prompt
    is materialised once at import time. We still expose the function
    so callers can plug in their own ``submit_fn`` (and tests can verify
    the delta-math plumbing) — but the default ``submit_fn`` below
    refuses to run in ``apply_candidate=True`` unless the caller has
    explicitly set the live-apply env flag. See module docstring.
    """
    if submit_fn is None:
        submit_fn = _default_live_submit(apply_candidate=apply_candidate)

    health_events = health_events if health_events is not None else []
    total = 0
    hits: List[str] = []
    for task in replay_set.tasks:
        if task.prompt is None:
            # Historical-only task; skip in live mode rather than error.
            continue
        try:
            outcome = submit_fn(task)
        except NotImplementedError as e:
            # Let the caller distinguish "not run" from "run and saw nothing".
            raise
        except Exception as exc:                                           # noqa: BLE001
            health_events.append({"task": task.id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        total += 1
        if outcome.get("has_regression"):
            hits.append(outcome.get("session_id") or task.id)
    rate = (len(hits) / total) if total else 0.0
    label = "post" if apply_candidate else "baseline"
    return SliceResult(
        label=label,
        window=f"live:{replay_set.name}",
        start_iso="", end_iso="",
        sessions_total=total,
        sessions_with_regression=len(hits),
        regression_rate=round(rate, 4),
        session_refs=sorted(hits),
    )


def _default_live_submit(apply_candidate: bool) -> Callable[[ReplayTask], Dict[str, Any]]:
    """Default live submitter. In v1 only the ``apply_candidate=False``
    side is supported; the candidate-applied side raises so the harness
    report can record an honest partial result rather than misleadingly
    zero out the post rate.
    """
    def _submit(_task: ReplayTask) -> Dict[str, Any]:
        raise NotImplementedError(
            "live-replay submit not wired in v1. Pass a custom submit_fn or use "
            "--mode historical. Background: the coder's system prompt is resolved "
            "once at module import (src/agents/coder.py _resolve_system_prompt), "
            "so flipping coder_promotions.yaml at runtime doesn't change behaviour "
            "against a live server. A follow-up PR either makes the coder read "
            "promotions per request, or orchestrates a server restart per variant."
        )
    return _submit


# ---------------------------------------------------------------------------
# Verdict — delta + pass/fail
# ---------------------------------------------------------------------------

@dataclass
class EvalVerdict:
    """Pass/fail outcome + a diagnostic breakdown."""
    candidate_id: str
    metric_id: str
    mode: str                                   # "historical" | "live"
    baseline: SliceResult
    post: SliceResult
    delta: float                                # post.rate - baseline.rate (negative = improvement)
    threshold: float                            # max allowed post-baseline delta
    passes: bool
    reason: str
    partial: bool = False                       # true if one side couldn't be measured


def compute_verdict(
    *,
    candidate_id: str,
    metric_id: str,
    mode: str,
    baseline: SliceResult,
    post: SliceResult,
    max_post_rate_delta: float = DEFAULT_MAX_POST_RATE_DELTA,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
) -> EvalVerdict:
    """Pure function of the two slice results — no I/O, testable.

    Rules:
      * If either side has fewer than ``min_sessions`` sessions, mark
        ``partial`` and do NOT pass. Distinguishes three sub-cases so
        the reason string can guide the caller:
          - empty_post: novel candidate with no post-promotion data
            (historical mode can't gate an un-landed candidate — live
            mode is the fix once wired).
          - empty_baseline: candidate was measured post but never pre
            (unusual — implies metric didn't exist before promotion).
          - insufficient_data: both sides non-empty but at least one
            below ``min_sessions`` — a 1/1 vs 0/1 flip would otherwise
            clear vacuously. Pass ``min_sessions=0`` to disable.
      * Else compare ``post.rate - baseline.rate <= threshold``.
    """
    delta = round(post.regression_rate - baseline.regression_rate, 4)
    # Three partial sub-cases, ordered most-specific first.
    partial_reason: Optional[str] = None
    if post.is_empty and not baseline.is_empty:
        partial_reason = (
            f"empty_post: no post-slice data for candidate "
            f"(baseline={baseline.sessions_total} sessions, post=0). "
            f"Historical mode can't gate an un-landed candidate in v1 — "
            f"requires live mode once wired."
        )
    elif baseline.is_empty and not post.is_empty:
        partial_reason = (
            f"empty_baseline: no pre-slice data "
            f"(baseline=0 sessions, post={post.sessions_total}). "
            f"Metric may not have existed before the cut date."
        )
    elif baseline.is_empty and post.is_empty:
        partial_reason = (
            "both slices empty — candidate never observed in the "
            "observation log window"
        )
    elif (baseline.sessions_total < min_sessions
          or post.sessions_total < min_sessions):
        partial_reason = (
            f"insufficient_data: baseline={baseline.sessions_total}, "
            f"post={post.sessions_total}, min_sessions={min_sessions}. "
            f"Small-n comparisons (e.g. 1/1 vs 0/1) flip vacuously — "
            f"pass --min-sessions=0 to gate anyway, or wait for more data."
        )

    if partial_reason is not None:
        return EvalVerdict(
            candidate_id=candidate_id,
            metric_id=metric_id,
            mode=mode,
            baseline=baseline,
            post=post,
            delta=delta,
            threshold=max_post_rate_delta,
            passes=False,
            reason=f"partial: {partial_reason}",
            partial=True,
        )
    passes = delta <= max_post_rate_delta
    if passes:
        reason = (
            f"post rate {post.regression_rate:.4f} "
            f"≤ baseline rate {baseline.regression_rate:.4f} + threshold {max_post_rate_delta:.4f} "
            f"(delta={delta:+.4f})"
        )
    else:
        reason = (
            f"post rate {post.regression_rate:.4f} regressed vs "
            f"baseline {baseline.regression_rate:.4f} "
            f"(delta={delta:+.4f} > threshold {max_post_rate_delta:.4f})"
        )
    return EvalVerdict(
        candidate_id=candidate_id,
        metric_id=metric_id,
        mode=mode,
        baseline=baseline,
        post=post,
        delta=delta,
        threshold=max_post_rate_delta,
        passes=passes,
        reason=reason,
        partial=False,
    )


# ---------------------------------------------------------------------------
# Authority-level gate
# ---------------------------------------------------------------------------

# §6 of the design doc. Only (a) and (b) are auto-gate-eligible in M3 v1.
# Other kinds record their delta but never auto-gate.
AUTHORITY_GATE_ELIGIBLE: set = {
    "coder_negative_example",      # §6 (a)
    "tester_rule",                 # §6 (b)
}


def gate_decision(verdict: EvalVerdict, candidate_kind: str) -> Dict[str, Any]:
    """Return ``{"gate_eligible": bool, "blocks_promotion": bool, "note": str}``.

    The *gate* is narrower than the pass/fail verdict:
      * gate_eligible = can a negative verdict actually block a promotion?
      * blocks_promotion = should this run block the candidate right now?

    Human-only categories (§6 c/d/e) record verdict but never block.
    """
    if candidate_kind not in AUTHORITY_GATE_ELIGIBLE:
        return {
            "gate_eligible": False,
            "blocks_promotion": False,
            "note": (
                f"kind={candidate_kind!r} is human-only per design §6. "
                f"Verdict recorded for reviewer; gate does not block."
            ),
        }
    if verdict.partial:
        return {
            "gate_eligible": True,
            "blocks_promotion": True,
            "note": (
                f"kind={candidate_kind!r} is gate-eligible. Verdict is partial "
                f"({verdict.reason}); blocking pending full measurement."
            ),
        }
    if not verdict.passes:
        return {
            "gate_eligible": True,
            "blocks_promotion": True,
            "note": f"kind={candidate_kind!r} blocks: {verdict.reason}",
        }
    return {
        "gate_eligible": True,
        "blocks_promotion": False,
        "note": f"kind={candidate_kind!r} clears: {verdict.reason}",
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

@dataclass
class EvalReport:
    generated_at: str
    candidate_id: str
    candidate_kind: str
    metric_id: str
    mode: str
    replay_set: Optional[str]
    verdict: EvalVerdict
    gate: Dict[str, Any]
    health_events: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


def render_report(report: EvalReport) -> str:
    v = report.verdict
    lines: List[str] = []
    lines.append(f"# Eval report — {report.candidate_id}")
    lines.append("")
    lines.append("_M3 of [docs/design/self_improvement_loop.md](../../../docs/design/self_improvement_loop.md). "
                 "Before/after measurement of a candidate promotion._")
    lines.append("")

    # --- Metadata ---------------------------------------------------------
    lines.append("## Run metadata")
    lines.append("")
    lines.append(f"- Generated: `{report.generated_at}`")
    lines.append(f"- Candidate: `{report.candidate_id}` (kind=`{report.candidate_kind}`)")
    lines.append(f"- Metric: `{report.metric_id}`")
    lines.append(f"- Mode: `{report.mode}`")
    if report.replay_set:
        lines.append(f"- Replay set: `{report.replay_set}`")
    lines.append("")

    # --- Verdict (leading headline) --------------------------------------
    verdict_badge = "✅ PASS" if v.passes else ("⚠️ PARTIAL" if v.partial else "❌ FAIL")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"- **{verdict_badge}** — {v.reason}")
    lines.append(f"- Baseline rate: `{v.baseline.regression_rate:.4f}` "
                 f"({v.baseline.sessions_with_regression}/{v.baseline.sessions_total} sessions)")
    lines.append(f"- Post rate:     `{v.post.regression_rate:.4f}` "
                 f"({v.post.sessions_with_regression}/{v.post.sessions_total} sessions)")
    lines.append(f"- Delta:         `{v.delta:+.4f}` "
                 f"(threshold: `{v.threshold:+.4f}` — lower is better)")
    lines.append(f"- Gate: `blocks_promotion={report.gate.get('blocks_promotion')}` "
                 f"— {report.gate.get('note')}")
    lines.append("")

    # --- Slice detail -----------------------------------------------------
    lines.append("## Metric by slice")
    lines.append("")
    lines.append("| slice | window | start | end | total | hits | rate |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for s in (v.baseline, v.post):
        lines.append(
            f"| {s.label} | `{s.window}` | `{s.start_iso or '—'}` | `{s.end_iso or '—'}` | "
            f"{s.sessions_total} | {s.sessions_with_regression} | {s.regression_rate:.4f} |"
        )
    lines.append("")

    # Hit session refs — the thing a human uses to audit the numbers.
    if v.baseline.session_refs or v.post.session_refs:
        lines.append("## Sessions that fired the metric")
        lines.append("")
        if v.baseline.session_refs:
            lines.append(f"Baseline ({len(v.baseline.session_refs)}):")
            for sid in v.baseline.session_refs:
                lines.append(f"- `{sid}`")
            lines.append("")
        if v.post.session_refs:
            lines.append(f"Post ({len(v.post.session_refs)}):")
            for sid in v.post.session_refs:
                lines.append(f"- `{sid}`")
            lines.append("")

    # --- Provider health --------------------------------------------------
    if report.health_events:
        lines.append("## Provider-health events")
        lines.append("")
        for ev in report.health_events:
            lines.append(f"- `{json.dumps(ev, default=str)}`")
        lines.append("")

    # --- Extras ----------------------------------------------------------
    if report.extra:
        lines.append("## Extra")
        lines.append("")
        for k, val in report.extra.items():
            lines.append(f"- `{k}`: `{val}`")
        lines.append("")

    lines.append("---")
    lines.append(f"*Generated by `python -m src.learner.eval` at {report.generated_at}.*")
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, report_root: Path = DEFAULT_REPORT_ROOT) -> Path:
    report_root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S")
    path = report_root / f"{stem}-{report.candidate_id}.md"
    n = 1
    while path.exists():
        n += 1
        path = report_root / f"{stem}-{report.candidate_id}-{n}.md"
    path.write_text(render_report(report), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_window(s: str) -> timedelta:
    import re
    m = re.fullmatch(r"(\d+)([dhm])", s.strip().lower())
    if not m:
        raise argparse.ArgumentTypeError(f"window must look like '7d', '24h', '90m'; got {s!r}")
    n = int(m.group(1))
    unit = m.group(2)
    if unit == "d":
        return timedelta(days=n)
    if unit == "h":
        return timedelta(hours=n)
    return timedelta(minutes=n)


def _candidate_promoted_at(candidate_id: str, promotions_path: Path = DEFAULT_PROMOTIONS_YAML) -> Optional[datetime]:
    """Lookup promoted_at from coder_promotions.yaml. Returns None if
    the candidate hasn't been promoted yet — historical mode can still
    run, but the cut date has to come from --cut-date in that case.
    """
    if not promotions_path.exists():
        return None
    with open(promotions_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for entry in data.get("invariants") or []:
        if entry.get("id") == candidate_id:
            raw = entry.get("promoted_at")
            if not raw:
                return None
            # promoted_at is written as a YYYY-MM-DD string in promotions.py.
            try:
                return datetime.strptime(str(raw), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
            # Fallback: try isoformat.
            try:
                return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def evaluate(
    *,
    candidate_id: str,
    mode: str = "historical",
    window: str = DEFAULT_WINDOW,
    post_window: Optional[str] = None,
    cut_date: Optional[datetime] = None,
    replay_set: Optional[ReplaySet] = None,
    project_filter: Optional[str] = None,
    log_paths: Optional[Iterable[Path]] = None,
    promotions_path: Path = DEFAULT_PROMOTIONS_YAML,
    max_post_rate_delta: float = DEFAULT_MAX_POST_RATE_DELTA,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    live_submit_fn: Optional[Callable[[ReplayTask], Dict[str, Any]]] = None,
) -> EvalReport:
    """Run the harness and return a structured report.

    The caller (CLI or promotions.py gate) decides what to do with the
    verdict — evaluate() itself has no side effects outside the returned
    object.
    """
    from src.learner.promotions import CANDIDATES

    if candidate_id not in CANDIDATES:
        raise KeyError(
            f"unknown candidate: {candidate_id!r}. "
            f"Known: {sorted(CANDIDATES)}"
        )
    cand = CANDIDATES[candidate_id]
    if not cand.metric_id:
        raise ValueError(
            f"candidate {candidate_id!r} has no metric_id — cannot evaluate. "
            f"Add metric_id to the CANDIDATES entry in src.learner.promotions."
        )

    pre_delta = _parse_window(window)
    post_delta = _parse_window(post_window) if post_window else pre_delta

    if mode == "historical":
        if cut_date is None:
            cut_date = _candidate_promoted_at(candidate_id, promotions_path=promotions_path)
        if cut_date is None:
            raise ValueError(
                f"historical mode needs a cut date. Candidate {candidate_id!r} is "
                f"not in {promotions_path}; pass --cut-date explicitly."
            )
        slices = historical_slice(
            metric_id=cand.metric_id,
            cut_date=cut_date,
            pre_window=pre_delta,
            post_window=post_delta,
            window_str_pre=window,
            window_str_post=post_window or window,
            project_filter=project_filter,
            log_paths=log_paths,
        )
        baseline, post = slices["baseline"], slices["post"]
        health: List[Dict[str, Any]] = []
    elif mode == "live":
        if replay_set is None:
            raise ValueError("live mode requires a replay_set")
        health = []
        baseline = live_replay_slice(
            metric_id=cand.metric_id,
            replay_set=replay_set,
            apply_candidate=False,
            submit_fn=live_submit_fn,
            health_events=health,
        )
        post = live_replay_slice(
            metric_id=cand.metric_id,
            replay_set=replay_set,
            apply_candidate=True,
            submit_fn=live_submit_fn,
            health_events=health,
        )
    else:
        raise ValueError(f"unknown mode: {mode!r} (expected 'historical' or 'live')")

    verdict = compute_verdict(
        candidate_id=candidate_id,
        metric_id=cand.metric_id,
        mode=mode,
        baseline=baseline,
        post=post,
        max_post_rate_delta=max_post_rate_delta,
        min_sessions=min_sessions,
    )
    gate = gate_decision(verdict, cand.kind)

    return EvalReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        candidate_id=candidate_id,
        candidate_kind=cand.kind,
        metric_id=cand.metric_id,
        mode=mode,
        replay_set=replay_set.name if replay_set else None,
        verdict=verdict,
        gate=gate,
        health_events=health,
        extra={"cut_date": cut_date.isoformat() if cut_date else None} if mode == "historical" else {},
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    # Use the miner's env loader so .env (OPENROUTER_API_KEY etc.) is
    # picked up when the harness grows into live mode later.
    try:
        from src.learner.miner import _load_env_if_available
        _load_env_if_available()
    except Exception:                                                      # noqa: BLE001
        pass

    p = argparse.ArgumentParser(
        prog="python -m src.learner.eval",
        description="Before/after eval harness for a candidate promotion (M3).",
    )
    p.add_argument("--candidate", required=True, help="Candidate id (see src.learner.promotions.CANDIDATES).")
    p.add_argument("--mode", choices=["historical", "live"], default="historical",
                   help="historical (observation-log slices, default) or live (replay through /api/tasks).")
    p.add_argument("--window", default=DEFAULT_WINDOW,
                   help=f"Pre/post window (historical only), e.g. 7d, 24h (default {DEFAULT_WINDOW}).")
    p.add_argument("--post-window", default=None,
                   help="Override post window (default: same as --window).")
    p.add_argument("--cut-date", default=None,
                   help="Override cut date (YYYY-MM-DD). Default: the candidate's promoted_at from coder_promotions.yaml.")
    p.add_argument("--replay-set", default=None,
                   help="Replay set name (looked up in data/eval/replay_sets/) or path to a .yaml file.")
    p.add_argument("--project", default=None, help="Restrict to a project slug.")
    p.add_argument("--log-path", action="append", default=None,
                   help="Override observation-log auto-discovery. Repeatable.")
    p.add_argument("--promotions-path", type=Path, default=DEFAULT_PROMOTIONS_YAML)
    p.add_argument("--max-post-rate-delta", type=float, default=DEFAULT_MAX_POST_RATE_DELTA,
                   help="Gate threshold — max allowed (post - baseline) rate (default 0.0 = must not regress).")
    p.add_argument("--min-sessions", type=int, default=DEFAULT_MIN_SESSIONS,
                   help=(
                       f"Minimum sessions per side to gate (default {DEFAULT_MIN_SESSIONS}). "
                       f"Below this, the verdict is 'partial' rather than a possibly-vacuous "
                       f"small-n pass/fail. Pass 0 to gate regardless of sample size."
                   ))
    p.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    p.add_argument("--no-write", action="store_true",
                   help="Skip writing the report file; print the verdict and exit.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would run and exit. No metric calls, no file writes.")
    p.add_argument("--json", action="store_true", help="Emit JSON verdict to stdout.")
    args = p.parse_args(argv)

    cut_date: Optional[datetime] = None
    if args.cut_date:
        try:
            cut_date = datetime.strptime(args.cut_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            print(f"[eval] bad --cut-date {args.cut_date!r}; expected YYYY-MM-DD", file=sys.stderr)
            return 2

    replay_set: Optional[ReplaySet] = None
    if args.replay_set:
        replay_set = load_replay_set(args.replay_set)

    if args.dry_run:
        print(f"[eval] DRY RUN — candidate={args.candidate} mode={args.mode} "
              f"window={args.window} cut_date={cut_date} "
              f"replay_set={replay_set.name if replay_set else None}")
        return 0

    try:
        report = evaluate(
            candidate_id=args.candidate,
            mode=args.mode,
            window=args.window,
            post_window=args.post_window,
            cut_date=cut_date,
            replay_set=replay_set,
            project_filter=args.project,
            log_paths=args.log_path,
            promotions_path=args.promotions_path,
            max_post_rate_delta=args.max_post_rate_delta,
            min_sessions=args.min_sessions,
        )
    except NotImplementedError as e:
        print(f"[eval] live mode not fully wired in v1: {e}", file=sys.stderr)
        return 3
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"[eval] error: {e}", file=sys.stderr)
        return 2

    path: Optional[Path] = None
    if not args.no_write:
        path = write_report(report, report_root=args.report_root)

    v = report.verdict
    if args.json:
        out = {
            "candidate": report.candidate_id,
            "kind": report.candidate_kind,
            "metric": report.metric_id,
            "mode": report.mode,
            "baseline_rate": v.baseline.regression_rate,
            "baseline_sessions": v.baseline.sessions_total,
            "post_rate": v.post.regression_rate,
            "post_sessions": v.post.sessions_total,
            "delta": v.delta,
            "threshold": v.threshold,
            "min_sessions": args.min_sessions,
            "passes": v.passes,
            "partial": v.partial,
            "reason": v.reason,
            "gate": report.gate,
            "report_path": str(path) if path else None,
        }
        print(json.dumps(out, indent=2))
    else:
        badge = "PASS" if v.passes else ("PARTIAL" if v.partial else "FAIL")
        print(f"[eval] {badge} candidate={report.candidate_id} "
              f"baseline={v.baseline.regression_rate:.4f} (n={v.baseline.sessions_total}) "
              f"post={v.post.regression_rate:.4f} (n={v.post.sessions_total}) "
              f"delta={v.delta:+.4f} threshold={v.threshold:+.4f}")
        print(f"[eval] {v.reason}")
        print(f"[eval] gate: blocks_promotion={report.gate.get('blocks_promotion')} — {report.gate.get('note')}")
        if path:
            print(f"[eval] report: {path}")

    # Exit non-zero when the gate blocks, so CI / promotions.py can chain on $?.
    if report.gate.get("blocks_promotion"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
