#!/usr/bin/env python3
"""A/B benchmark: Lisp coder prompt vs default language-by-extension pipeline.

Submits the same task to Loki twice — once with "in Common Lisp" appended
(→ planner routes language=lisp, coder picks up the bottom-up Lisp variant),
once plain (→ default pipeline, typically HTML/Python by extension). Records
tester pass/fail, iterations, wall time, output size, and the output file path.

Usage:
    python3 scripts/bench_lisp_vs_default.py                  # full corpus
    python3 scripts/bench_lisp_vs_default.py --tasks fizzbuzz # single task
    python3 scripts/bench_lisp_vs_default.py --dry-run        # print plan only

Routes through the web API at http://localhost:7860 — start Loki with
`./scripts/start.sh` first. Writes results as JSON next to the report.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib import request as urlreq
from urllib import error as urlerr


LOKI_BASE = os.environ.get("LOKI_BASE", "http://localhost:7860")
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "out"
REPORT_DIR = REPO_ROOT / "docs" / "benchmarks"

# Per-run hard cap. Each run includes planning + coder + tester iterations.
# Loki's tester max_iterations is 5; with LLM latency 15-45s per step a
# healthy run lands well under 10 minutes. Anything beyond is a hang.
DEFAULT_TIMEOUT_S = 900

# Task corpus. Kept small and fair: no UI, no heavy stdlib advantages.
# Each task is a plain English prompt — the only variable is whether
# "in Common Lisp" is appended. Slugs match what Loki typically derives
# from the prompt so the output lives under out/<slug>/v<N>/.
TASKS = [
    {
        "id": "fizzbuzz",
        "prompt": "Build a fizzbuzz program that prints 1..50, where multiples of 3 print Fizz, multiples of 5 print Buzz, and multiples of both print FizzBuzz.",
    },
    {
        "id": "priority-queue",
        "prompt": "Build a priority queue data structure with insert and pop-min operations. Include a small demo at the bottom that inserts five items with different priorities and pops them in order.",
    },
    {
        "id": "expression-evaluator",
        "prompt": "Build an arithmetic expression evaluator that parses and evaluates strings like \"(3 + 4) * 2 - 5\" supporting + - * / and parentheses. Include a demo that evaluates three example expressions.",
    },
    {
        "id": "conways-life",
        "prompt": "Build Conway's Game of Life on a 10x10 grid. Start from a glider pattern and print the grid for 5 generations.",
    },
    {
        "id": "word-frequency",
        "prompt": "Build a word-frequency counter that takes a short paragraph of text, splits it into words, counts occurrences, and prints the top 5 most frequent words.",
    },
]


@dataclass
class RunResult:
    task_id: str
    variant: str          # "lisp" or "default"
    prompt: str
    task_uuid: str = ""
    success: bool = False
    tester_passed: bool = False
    wall_time_s: float = 0.0
    iterations: Optional[int] = None
    output_file: str = ""
    output_bytes: int = 0
    output_loc: int = 0
    output_ext: str = ""
    language_routed: Optional[str] = None
    error: str = ""
    events_seen: int = 0


# ---------- HTTP helpers (stdlib only, no extra deps) ----------------------


def _http_post_json(path: str, payload: dict, timeout: float = 180.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urlreq.Request(
        f"{LOKI_BASE}{path}", data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlreq.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(path: str, timeout: float = 10.0) -> dict:
    req = urlreq.Request(f"{LOKI_BASE}{path}", method="GET")
    with urlreq.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(path: str, timeout: float = 15.0) -> Optional[bytes]:
    """GET a raw byte stream; returns None on 404, raises on other errors."""
    req = urlreq.Request(f"{LOKI_BASE}{path}", method="GET")
    try:
        with urlreq.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urlerr.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _http_get_sse(path: str, timeout: float = 600.0):
    """Yield parsed SSE event dicts until the stream closes.

    Wraps the entire read loop in a broad except — SSE streams over
    urllib can die with `http.client.IncompleteRead`, raw socket
    `ConnectionResetError`, or `TimeoutError` and we don't want the
    whole benchmark run to crash on a single stream glitch.
    """
    req = urlreq.Request(f"{LOKI_BASE}{path}", method="GET",
                         headers={"Accept": "text/event-stream"})
    try:
        with urlreq.urlopen(req, timeout=timeout) as resp:
            for line in resp:
                if line.startswith(b"data: "):
                    raw = line[len("data: "):].rstrip(b"\n").rstrip(b"\r")
                    try:
                        yield json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
    except Exception as e:  # noqa: BLE001
        # Surface the error as a synthetic event so the caller can record
        # it on the run result without stopping the benchmark.
        yield {"event_type": "_stream_error", "content": f"{type(e).__name__}: {e}"}


# ---------- Single-run execution ------------------------------------------


_ATTEMPT_RE = re.compile(r"attempt\s+(\d+)\s*/\s*\d+", re.IGNORECASE)
_LANGUAGE_RE = re.compile(r"Target language:\s*(\w+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"/v(\d+)/")


def _run_once(task_id: str, variant: str, prompt: str,
              timeout_s: int) -> RunResult:
    # uuid suffix — `int(time.time())` can collide if two variants submit
    # within the same wall-clock second (happens on --tasks smoke runs).
    session_id = (
        f"bench-{task_id}-{variant}-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    )
    result = RunResult(task_id=task_id, variant=variant, prompt=prompt)

    t0 = time.time()
    try:
        resp = _http_post_json("/api/tasks", {
            "prompt": prompt, "session_id": session_id,
        })
    except Exception as e:
        result.error = f"submit failed: {e}"
        return result

    tid = resp.get("task_id")
    if not tid:
        result.error = f"no task_id in response: {resp}"
        return result
    result.task_uuid = tid

    # Stream events until task_complete or stream_end.
    max_attempt = 0
    complete_event = None
    try:
        for evt in _http_get_sse(f"/api/tasks/{tid}/events?cursor=0",
                                 timeout=timeout_s):
            result.events_seen += 1
            etype = evt.get("event_type", "")
            content = evt.get("content", "") or ""

            # Track tester attempts from message content.
            m = _ATTEMPT_RE.search(content)
            if m:
                try:
                    max_attempt = max(max_attempt, int(m.group(1)))
                except ValueError:
                    pass
            # Track routed language from system-emitted message.
            lm = _LANGUAGE_RE.search(content)
            if lm and not result.language_routed:
                result.language_routed = lm.group(1).lower()

            if etype == "_stream_error":
                result.error = (result.error + f" | {content}").strip(" |")
                break
            if etype == "task_complete":
                complete_event = evt
                break
            if etype == "stream_end":
                break
            # Wall-clock cap. The urllib `timeout` on _http_get_sse is a
            # per-read inactivity timeout, so a slow-but-steady stream
            # can push total wall-clock past `timeout_s` (observed
            # conways-life/default at 908s vs 900s cap). We accept the
            # small overshoot rather than hard-killing a nearly-finished
            # run — the next iteration of the event loop will catch it.
            if time.time() - t0 > timeout_s:
                result.error = f"timeout after {timeout_s}s"
                break
    except (urlerr.URLError, TimeoutError) as e:
        result.error = f"sse error: {e}"

    result.wall_time_s = round(time.time() - t0, 2)
    result.iterations = max_attempt or None

    if complete_event:
        meta = complete_event.get("metadata", {}) or {}
        result.success = bool(meta.get("success", False))
        result.tester_passed = result.success
        # content holds output_file path for build-style tasks.
        out_path = (complete_event.get("content", "") or "").strip()
        result.output_file = out_path

        # vN in the path is the tester-iteration proxy. If max_attempt
        # was captured from an agent_message, prefer that; otherwise
        # use the version number as the canonical iteration count.
        # Caveat: publisher versioning correlates with tester cycles
        # but is not identical — a tester retry that doesn't trigger
        # a re-publish will not bump vN. Treat this as a lower bound.
        vm = _VERSION_RE.search(out_path)
        if vm and not result.iterations:
            try:
                result.iterations = int(vm.group(1))
            except ValueError:
                pass

        content = _load_output(out_path)
        if content is not None:
            result.output_bytes = len(content.encode("utf-8"))
            result.output_loc = sum(
                1 for ln in content.splitlines() if ln.strip()
            )
            result.output_ext = Path(out_path).suffix.lstrip(".").lower()
        elif out_path:
            result.error = (
                result.error + f" | could not fetch output: {out_path}"
            ).strip(" |")

    elif not result.error:
        result.error = "no task_complete event before stream end"

    return result


def _load_output(path: str) -> Optional[str]:
    """Try local fs first, then the Loki /api/output API.

    Benchmark client and Loki server typically run in different
    worktrees (worktree_A runs the server, worktree_B runs the bench).
    Path on task_complete is relative to the server's cwd, so a local
    Path.is_file() from the bench worktree returns False. /api/output
    resolves it from wherever the server sees it.
    """
    if not path:
        return None
    p = Path(path)
    if p.is_file():
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    # Strip leading out/ so /api/output/<rest> points at OUT_DIR/<rest>.
    rel = path
    if rel.startswith("out/"):
        rel = rel[len("out/"):]
    try:
        data = _http_get_bytes(f"/api/output/{rel}")
        if data is None:
            return None
        return data.decode("utf-8", errors="replace")
    except Exception:
        return None


# ---------- Orchestration -------------------------------------------------


def _lisp_variant_prompt(base: str) -> str:
    # Simple and explicit — matches phrasings the planner already handles
    # and the runtime_wrapper.py belt-and-braces regex fallback. The
    # "(Common Lisp version)" tag is a hint the planner uses when
    # deriving a slug, so the lisp and default runs write to distinct
    # out/<slug>/ dirs and don't race each other on the same v1/ path.
    return f"{base} Write it in Common Lisp (Common Lisp version)."


def _default_variant_prompt(base: str) -> str:
    # Symmetric slug-disambiguation tag for the default variant.
    return f"{base} (default version)"


def run_benchmark(task_ids: list[str], timeout_s: int,
                  dry_run: bool) -> list[RunResult]:
    tasks = [t for t in TASKS if not task_ids or t["id"] in task_ids]
    if task_ids:
        missing = set(task_ids) - {t["id"] for t in tasks}
        if missing:
            raise SystemExit(f"unknown task ids: {sorted(missing)}")

    results: list[RunResult] = []
    try:
        for task in tasks:
            for variant in ("default", "lisp"):
                prompt = (_lisp_variant_prompt(task["prompt"])
                          if variant == "lisp"
                          else _default_variant_prompt(task["prompt"]))
                print(f"\n━━━ [{task['id']} / {variant}] ━━━", flush=True)
                print(f"prompt: {prompt}", flush=True)
                if dry_run:
                    continue
                try:
                    r = _run_once(task["id"], variant, prompt, timeout_s)
                except Exception as e:  # noqa: BLE001
                    # One crashed run must not sink the rest of the corpus.
                    r = RunResult(task_id=task["id"], variant=variant,
                                  prompt=prompt,
                                  error=f"run crashed: {type(e).__name__}: {e}")
                _summarise(r)
                results.append(r)
                _dump_partial(results)
    finally:
        _dump_partial(results)
    return results


# Scratch state, not a deliverable — keep out of the docs dir.
_PARTIAL_JSON = Path(tempfile.gettempdir()) / "foci-bench.partial.json"


def _dump_partial(results: list[RunResult]) -> None:
    """Write results-so-far on every iteration so a crash still yields data."""
    try:
        _PARTIAL_JSON.parent.mkdir(parents=True, exist_ok=True)
        _PARTIAL_JSON.write_text(
            json.dumps([asdict(r) for r in results], indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _summarise(r: RunResult) -> None:
    badge = "✅" if r.success else "❌"
    print(
        f"{badge} {r.task_id}/{r.variant}: "
        f"success={r.success} iters={r.iterations} "
        f"wall={r.wall_time_s}s loc={r.output_loc} "
        f"ext={r.output_ext or '-'} "
        f"routed={r.language_routed or '-'}",
        flush=True,
    )
    if r.error:
        print(f"   ⚠️  error: {r.error}", flush=True)
    if r.output_file:
        print(f"   📄 {r.output_file}", flush=True)


# ---------- Reporting -----------------------------------------------------


def score_results(
    results: list[RunResult],
    by_task: Optional[dict[str, dict[str, RunResult]]] = None,
) -> tuple[int, int, int]:
    """Tally (lisp_wins, default_wins, ties) from a flat results list.

    Win = tester accepted; tie-breaker on both-pass is fewer iterations.
    Factored out of write_raw_report so it can be tested without touching
    the filesystem. Callers that already grouped results by task_id can
    pass `by_task` to skip the rebuild.
    """
    if by_task is None:
        by_task = {}
        for r in results:
            by_task.setdefault(r.task_id, {})[r.variant] = r

    lisp_wins = 0
    default_wins = 0
    ties = 0
    for pair in by_task.values():
        L = pair.get("lisp")
        D = pair.get("default")
        if not (L and D):
            continue
        if L.success and not D.success:
            lisp_wins += 1
        elif D.success and not L.success:
            default_wins += 1
        elif L.success and D.success:
            li = L.iterations or 999
            di = D.iterations or 999
            if li < di:
                lisp_wins += 1
            elif di < li:
                default_wins += 1
            else:
                ties += 1
        else:
            ties += 1
    return lisp_wins, default_wins, ties


# Report-split policy (addresses review on PR #387):
#   - Machine writes `<stem>_raw.md` — table + tallies only, NO verdict.
#     The scoring function can't see output quality (planner-trace
#     verbiage in `.lisp` files, HTML-in-`.lisp`, planner routing
#     false-positives), so auto-generating a promote/keep recommendation
#     contradicts quality analysis a human would do by reading the files.
#   - Human authors `<stem>_analysis.md` — the verdict lives there.
#   - Runner never overwrites the analysis file. If only a raw file is
#     present, the human adds analysis alongside.
def write_raw_report(results: list[RunResult], report_path: Path,
                     json_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Save raw JSON for reproducibility.
    json_path.write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )

    by_task: dict[str, dict[str, RunResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, {})[r.variant] = r

    def _fmt(r: Optional[RunResult], field_: str) -> str:
        if r is None:
            return "–"
        v = getattr(r, field_)
        if v is None:
            return "–"
        if isinstance(v, bool):
            return "✅" if v else "❌"
        return str(v)

    rows = []
    rows.append(
        "| task | lisp pass | default pass | lisp iters[^iters] | default iters[^iters] | "
        "lisp loc | default loc | lisp wall(s) | default wall(s) | notes |"
    )
    rows.append(
        "|------|-----------|--------------|------------|---------------|"
        "----------|-------------|--------------|------------------|-------|"
    )

    for task_id in (t["id"] for t in TASKS):
        pair = by_task.get(task_id, {})
        L = pair.get("lisp")
        D = pair.get("default")

        notes_bits: list[str] = []
        if L and L.language_routed != "lisp":
            notes_bits.append(f"lisp route={L.language_routed or 'none'}")
        if L and L.output_ext and L.output_ext not in ("lisp", "lsp", "cl"):
            notes_bits.append(f"lisp ext={L.output_ext}")
        if L and L.error:
            notes_bits.append(f"L:{L.error[:40]}")
        if D and D.error:
            notes_bits.append(f"D:{D.error[:40]}")
        notes = "; ".join(notes_bits) or ""

        rows.append(
            f"| {task_id} | {_fmt(L, 'success')} | {_fmt(D, 'success')} | "
            f"{_fmt(L, 'iterations')} | {_fmt(D, 'iterations')} | "
            f"{_fmt(L, 'output_loc')} | {_fmt(D, 'output_loc')} | "
            f"{_fmt(L, 'wall_time_s')} | {_fmt(D, 'wall_time_s')} | {notes} |"
        )

    lisp_wins, default_wins, ties = score_results(results, by_task=by_task)

    header = [
        f"# Lisp coder prompt A/B — raw — {datetime.now():%Y-%m-%d}",
        "",
        "Machine-generated by `scripts/bench_lisp_vs_default.py`. Tallies below",
        "are tester-pass + iteration counts only — **not** a quality verdict.",
        "The scoring function can't see planner-trace verbiage, HTML-in-`.lisp`,",
        "or wrong-language routing. A human reads the outputs and writes the",
        "verdict in the sibling `_analysis.md` file.",
        "",
        f"**Commit under test:** `{_git_head()}`",
        f"**Loki base:** `{LOKI_BASE}`",
        f"**Raw results:** `{json_path.relative_to(REPO_ROOT)}`",
        "",
        "## Results",
        "",
    ]
    trailer = [
        "",
        "[^iters]: Iteration count is taken from `attempt N/M` messages when",
        "    available, otherwise from the `vN` segment of the output path.",
        "    Publisher versioning correlates with tester cycles but isn't",
        "    identical — a tester retry that doesn't trigger a re-publish",
        "    won't bump `vN`. Treat this column as a lower bound.",
        "",
        "## Tallies (raw)",
        "",
        f"- Lisp tester-pass wins: **{lisp_wins}**",
        f"- Default tester-pass wins: **{default_wins}**",
        f"- Ties (both pass same iters, or both fail): **{ties}**",
        "",
        "Tie-breaker on both-pass: fewer iterations. These are signal-not-verdict;",
        "see the `_analysis.md` companion for the human read.",
        "",
    ]

    report_path.write_text(
        "\n".join(header + rows + trailer), encoding="utf-8",
    )
    print(f"\n📝 raw report: {report_path}")
    print(f"📊 json:       {json_path}")


def _git_head() -> str:
    try:
        import subprocess
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, text=True,
        ).strip()
        return sha
    except Exception:
        return "unknown"


# ---------- Main ----------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="*", default=[],
                   help="Subset of task ids to run (default: all)")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S,
                   help=f"Per-run timeout seconds (default: {DEFAULT_TIMEOUT_S})")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the plan without submitting tasks")
    p.add_argument("--report-stamp", default=None,
                   help="Override the date stamp in the report filename")
    args = p.parse_args()

    # Sanity check — fail fast if the server isn't up.
    if not args.dry_run:
        try:
            _http_get_json("/api/commands", timeout=3.0)
        except Exception as e:
            print(f"❌ Loki not reachable at {LOKI_BASE}: {e}", file=sys.stderr)
            print("   Run ./scripts/start.sh first.", file=sys.stderr)
            return 2

    # Proactivity gate: build-style prompts auto-pipeline at level ≥ 2.
    # Benchmarks must exercise the pipeline, so bump and restore.
    prior_level = None
    if not args.dry_run:
        try:
            prior = _http_get_json("/api/settings/proactivity", timeout=3.0)
            prior_level = int(prior.get("proactivity", 1))
            if prior_level < 2:
                _http_post_json("/api/settings/proactivity",
                                {"level": 2}, timeout=5.0)
                print(f"ℹ️  bumped proactivity {prior_level} → 2 for benchmark")
        except Exception as e:
            print(f"⚠️  proactivity gate check failed: {e}", file=sys.stderr)

    try:
        results = run_benchmark(args.tasks, args.timeout, args.dry_run)
    finally:
        if prior_level is not None and prior_level < 2:
            try:
                _http_post_json("/api/settings/proactivity",
                                {"level": prior_level}, timeout=5.0)
                print(f"ℹ️  restored proactivity → {prior_level}")
            except Exception as e:
                print(f"⚠️  proactivity restore failed: {e}", file=sys.stderr)

    if args.dry_run:
        return 0

    stamp = args.report_stamp or datetime.now().strftime("%Y-%m-%d")
    # Raw/machine output goes to `_raw.md`. The human-authored verdict
    # lives in `_analysis.md` (see write_raw_report docstring).
    report_path = REPORT_DIR / f"lisp_vs_default_{stamp}_raw.md"
    json_path = REPORT_DIR / f"lisp_vs_default_{stamp}.json"
    write_raw_report(results, report_path, json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
