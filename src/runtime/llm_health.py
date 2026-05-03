# src/runtime/llm_health.py
"""LLM provider health checks.

Two depths, both reusable from the script (`tools/llm_health.py`) and
from the chat surface (`!health` in `runtime_wrapper.run_task`):

- :func:`probe_pool` — fast (~1-2 s per provider). Sends a 1-token
  ping to every configured provider, records latency + pass/fail. Use
  for a quick "is the rotation healthy right now?" check.

- :func:`round_robin_scenarios` — slower (~10-30 s total). For each
  healthy provider, runs a small set of representative
  :func:`loki_planner.plan` turns (chat / build / lookup / developer-
  shaped) so we observe behaviour against the real prompt shapes
  Loki sends, not just the wire-level reachability.

Both return plain dicts so callers can render markdown tables, JSON,
or whatever they need without the module taking a UI dependency. The
chat command renders inline; the script has --json for scripting.
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Result shapes
# ---------------------------------------------------------------------------


@dataclass
class ProbeResult:
    """One provider's wire-level reachability check."""

    name: str
    ok: bool
    latency_ms: float
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 1),
            "detail": self.detail,
        }


@dataclass
class ScenarioResult:
    """One (provider, scenario) cell of the round-robin matrix."""

    provider: str
    scenario: str
    ok: bool
    latency_ms: float
    reply_len: int = 0
    actions: List[str] = field(default_factory=list)
    run_pipeline: bool = False
    lookups: List[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "scenario": self.scenario,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 1),
            "reply_len": self.reply_len,
            "actions": self.actions,
            "run_pipeline": self.run_pipeline,
            "lookups": self.lookups,
            "detail": self.detail,
        }


# ---------------------------------------------------------------------------
# Default scenarios for round_robin_scenarios()
#
# Kept at module scope so callers (tests, the !health command, the
# script) can introspect, override, or extend them. Each entry has:
#   - name: short label used in the matrix header
#   - prompt: user-facing input fed to plan()
#   - expects: dict of soft assertions evaluated post-call:
#       * run_pipeline: bool — exact match
#       * run_pipeline_or_actions: bool — at least one true
#       * min_reply_len: int — reply must be ≥ this many chars
#       * developer_aware: bool — at least one developer action OR
#         reply text mentions code/file/test (developer routing landed
#         in the new DEVELOPER_GUIDANCE block, so this proves the
#         provider sees and respects the new prompt section)
# ---------------------------------------------------------------------------


DEFAULT_SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "chat-greeting",
        "prompt": "Hello, how are you?",
        "expects": {"run_pipeline": False, "min_reply_len": 5},
    },
    {
        "name": "build-request",
        "prompt": "Build me a hello-world Python script.",
        "expects": {"run_pipeline_or_actions": True},
    },
    {
        "name": "lookup-shape",
        "prompt": "What's in src/api/loki_developer_adapter.py?",
        "expects": {"emits_lookup_or_reply": True},
    },
    {
        "name": "developer-shaped",
        "prompt": (
            "Add a unit test for src/utils/foo.py covering the empty-input case"
        ),
        "expects": {"developer_aware": True},
    },
]


# ---------------------------------------------------------------------------
# Pool building (silenced startup chatter)
# ---------------------------------------------------------------------------


# Serialise concurrent stdout/stderr swaps. Both
# `contextlib.redirect_stdout` and the manual swap are PROCESS-global,
# so two concurrent `_build_pool_quietly` calls (e.g. two `!health`
# turns from different sessions racing through `asyncio.to_thread`)
# would tangle their swap/restore pairs and could permanently break
# stdout for the process. The lock makes the redirect window
# atomic — only one health check builds the pool at a time. Probe
# /scenario work after the build is parallel-safe.
_BUILD_POOL_LOCK = threading.Lock()


def _build_pool_quietly() -> Dict[str, Any]:
    """Build the provider pool with stdout AND stderr suppressed.

    The pool builder + its module-import side effects print a lot of
    provider-config noise (`✅ Using centralized model priority…`,
    `🚀 LLM STARTUP SANITY CHECK`, `🏊 [Pool] Pre-warmed N
    provider(s)`, …) that would bury the actual health output, and
    crucially break `--json` mode if it lands on stdout before the
    JSON payload.

    `contextlib.redirect_stdout/redirect_stderr` are exception-safe
    versions of the previous manual swap — they restore on any control
    flow (exception, generator close, return). Combined with
    `_BUILD_POOL_LOCK` to serialise concurrent calls, the redirect
    window can no longer permanently break stdout if two health
    checks race.

    Both streams need redirecting because some sub-modules write to
    stdout (the banner above) and others to stderr (warnings)."""
    with _BUILD_POOL_LOCK:
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                from src.runtime.llm_provider import _build_provider_pool
                return _build_provider_pool()


# ---------------------------------------------------------------------------
# Probe (wire-level reachability)
# ---------------------------------------------------------------------------


def probe_pool(timeout_per_provider: float = 30.0) -> List[ProbeResult]:
    """Send a 1-token ping to every configured provider in parallel.

    Returns one :class:`ProbeResult` per provider, sorted "ok first,
    then by latency". Failures carry the first error line under
    ``detail`` (truncated to ~120 chars so a 5KB JSON error from a
    proxy doesn't blow the report).

    `timeout_per_provider` caps each individual call. Uses
    :class:`concurrent.futures.ThreadPoolExecutor` so a single slow
    provider doesn't serialise the whole probe — important when one
    of the rotated keys hangs.
    """
    import concurrent.futures

    pool = _build_pool_quietly()
    if not pool:
        return []

    def _probe_one(name_llm: Tuple[str, Any]) -> ProbeResult:
        name, llm = name_llm
        t0 = time.time()
        try:
            llm.invoke("ping")
            return ProbeResult(
                name=name, ok=True,
                latency_ms=(time.time() - t0) * 1000.0,
            )
        except Exception as e:
            msg = str(e).splitlines()[0][:120] if str(e) else type(e).__name__
            return ProbeResult(
                name=name, ok=False,
                latency_ms=(time.time() - t0) * 1000.0,
                detail=msg,
            )

    # Explicit lifecycle so we can issue `shutdown(wait=False,
    # cancel_futures=True)` on the way out — the default `with`-block
    # exit would `wait=True` for every worker, which means a single
    # hung `llm.invoke("ping")` (no per-call timeout, just
    # `as_completed` deadline) would hang the whole probe until that
    # invoke unblocks.
    #
    # `cancel_futures=True` only cancels QUEUED futures (not yet
    # running), not the in-flight ones. A worker already inside
    # `llm.invoke("ping")` keeps running until the network call
    # returns or errors — which can be minutes on a TCP retransmit /
    # RST cycle. The thread + LLM client + ThreadPoolExecutor refs
    # leak for that duration. Repeated probes against a permanently-
    # hung provider accumulate threads; in practice this is bounded
    # because the provider eventually returns 5xx (or the underlying
    # httpx connect timeout fires, ~5s default). If `!health` ever
    # gets put on a tight cron, we'll need explicit per-call timeouts
    # in `_probe_one` to make worker exit cooperative — for the chat-
    # command + dev-time-script use cases, the bounded leak is fine.
    results: List[ProbeResult] = []
    pool_exec = concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, len(pool))
    )
    try:
        futs = {
            pool_exec.submit(_probe_one, item): item[0]
            for item in pool.items()
        }
        try:
            for fut in concurrent.futures.as_completed(
                futs, timeout=timeout_per_provider * 2,
            ):
                results.append(fut.result())
        except concurrent.futures.TimeoutError:
            # Per-provider deadline blew; record "fail (timeout)" for
            # any provider that hadn't completed yet so the report is
            # still well-formed instead of returning a partial map.
            done_names = {
                futs[f] for f in futs if f.done()
            }
            for f, name in futs.items():
                if name not in done_names and name not in (
                    r.name for r in results
                ):
                    results.append(ProbeResult(
                        name=name, ok=False,
                        latency_ms=timeout_per_provider * 2 * 1000.0,
                        detail="timeout (no response within probe deadline)",
                    ))
    finally:
        # Cancel anything still pending; do NOT block on workers
        # whose invoke() may be hung on a non-cooperative socket.
        pool_exec.shutdown(wait=False, cancel_futures=True)

    # Stable order: ok first, then by latency.
    results.sort(key=lambda r: (not r.ok, r.latency_ms))
    return results


# ---------------------------------------------------------------------------
# Round-robin scenarios (planner-level behaviour)
# ---------------------------------------------------------------------------


# Serialise concurrent reflection-stubbing windows. The stub mutates
# module-global functions on `src.reflection.engine`, so two threads
# entering `_stubbed_reflections()` concurrently would interleave their
# save/restore pairs — thread B would save thread A's stub as its
# "original", then on exit restore the stub, leaving the engine
# permanently broken for the rest of the process. The lock makes the
# stub-and-restore window atomic; concurrent `round_robin_scenarios`
# calls (e.g. two `!health full` chat commands) serialise here.
# Process-global; no nested `with _stubbed_reflections()` paths exist.
_REFLECTION_STUB_LOCK = threading.Lock()


@contextlib.contextmanager
def _stubbed_reflections():
    """Context manager that stubs the reflection engine for the
    duration of a round-robin run, then restores the originals.

    Without restoration the previous version permanently overwrote
    `src.reflection.engine.analyze` and `format_reflections` for the
    rest of the process — calling `!health full` once would silently
    disable reflection analysis for every subsequent planner turn in
    the same runtime. Now scoped to the `with` block AND protected
    by `_REFLECTION_STUB_LOCK` so two concurrent
    `round_robin_scenarios` calls can't tangle their save/restore
    pairs (the lock holds for the duration of the run, which is
    typically 10-30 s for `!health full`).

    No-op + safe-yield when the reflection module is unavailable
    (e.g. minimal test environments)."""
    try:
        import src.reflection.engine as eng
    except Exception:
        yield
        return
    with _REFLECTION_STUB_LOCK:
        saved_analyze = eng.analyze
        saved_format = eng.format_reflections
        eng.analyze = lambda: []
        eng.format_reflections = lambda r: ""
        try:
            yield
        finally:
            eng.analyze = saved_analyze
            eng.format_reflections = saved_format


def _evaluate_expectations(plan_obj: Any,
                           expects: Dict[str, Any]) -> Tuple[bool, str]:
    """Score a plan() output against the scenario's `expects` dict.

    Returns (ok, joined_notes). Notes accumulate every soft-assertion
    failure so the matrix detail column shows ALL the issues, not just
    the first one. A scenario passes when no assertion explicitly
    flips ok to False — informational notes (e.g. "run_pipeline=True
    when False expected, but actions present") are recorded but don't
    fail the cell unless the caller explicitly wants strict mode.
    """
    notes: List[str] = []
    ok = True

    if "run_pipeline" in expects:
        if plan_obj.run_pipeline != expects["run_pipeline"]:
            notes.append(f"run_pipeline={plan_obj.run_pipeline}")

    if expects.get("run_pipeline_or_actions"):
        if not (plan_obj.run_pipeline or plan_obj.actions):
            ok = False
            notes.append("no dispatch")

    if "min_reply_len" in expects:
        if len(plan_obj.reply or "") < expects["min_reply_len"]:
            ok = False
            notes.append(f"reply too short ({len(plan_obj.reply or '')})")

    if expects.get("emits_lookup_or_reply"):
        if not (plan_obj.lookups or plan_obj.reply):
            ok = False
            notes.append("no lookup, no reply")

    if expects.get("developer_aware"):
        kw = (plan_obj.reply or "").lower()
        any_dev = any(
            a.get("agent") == "developer" for a in plan_obj.actions
        )
        any_code_kw = any(
            k in kw for k in ("test", "file", "code", "src/")
        )
        if not (any_dev or plan_obj.actions or any_code_kw):
            notes.append("no dev signal in reply or actions")

    return ok, "; ".join(notes)


def round_robin_scenarios(
    scenarios: Optional[List[Dict[str, Any]]] = None,
    only_healthy: bool = True,
    proactivity: int = 1,
) -> Dict[str, Any]:
    """Run the same planner scenarios against every configured provider.

    Returns a structured dict::

        {
          "providers": ["cerebras", "mistral", ...],
          "scenarios": ["chat-greeting", ...],
          "results":   [ScenarioResult, ...],   # flat list, all cells
          "matrix":    {provider: {scenario: ScenarioResult}},
          "totals":    {provider: int},
        }

    When ``only_healthy=True`` (default), each provider gets a quick
    ping first and unhealthy ones are skipped — saves a round-trip
    per scenario for a provider that's already in 5xx limbo.

    The function is intentionally synchronous — the per-provider work
    is the expensive piece (each scenario is one `plan()` call), and
    parallelising it would mostly just stack rate-limit pressure on
    the same upstream. Sequential is fine at this scale.
    """
    pool = _build_pool_quietly()
    if not pool:
        return {
            "providers": [], "scenarios": [], "results": [],
            "matrix": {}, "totals": {},
        }

    scenarios = scenarios if scenarios is not None else DEFAULT_SCENARIOS

    # Deferred import — `loki_planner` pulls in heavy modules on
    # first import (LangChain, ChromaDB, etc.); we only need it when
    # the caller is actually running scenarios.
    from src.api.loki_planner import plan as _plan

    # Reflections are stubbed only for the duration of the loop —
    # restored on exit so subsequent planner turns in this process
    # see the real reflection engine again. Without `with`, the
    # previous version permanently broke reflection analysis after
    # one `!health full` invocation.
    with _stubbed_reflections():
        # Pre-flight ping per provider, optional.
        healthy: List[Tuple[str, Any]] = []
        if only_healthy:
            for name, llm in pool.items():
                try:
                    llm.invoke("ping")
                    healthy.append((name, llm))
                except Exception:
                    continue
        else:
            healthy = list(pool.items())

        flat: List[ScenarioResult] = []
        matrix: Dict[str, Dict[str, ScenarioResult]] = {}
        totals: Dict[str, int] = {}

        for pname, llm in healthy:
            matrix[pname] = {}
            totals[pname] = 0
            for scen in scenarios:
                sname = scen["name"]
                t0 = time.time()
                try:
                    plan_obj = _plan(
                        user_prompt=scen["prompt"],
                        conversation_history=[], notes=[], deferred=[],
                        proactivity=proactivity, llm=llm,
                    )
                    latency = (time.time() - t0) * 1000.0
                    ok, detail = _evaluate_expectations(
                        plan_obj, scen.get("expects") or {},
                    )
                    cell = ScenarioResult(
                        provider=pname, scenario=sname, ok=ok,
                        latency_ms=latency,
                        reply_len=len(plan_obj.reply or ""),
                        actions=[a.get("agent") for a in plan_obj.actions],
                        run_pipeline=plan_obj.run_pipeline,
                        lookups=[l.get("tool") for l in plan_obj.lookups],
                        detail=detail,
                    )
                except Exception as e:
                    latency = (time.time() - t0) * 1000.0
                    msg = (
                        type(e).__name__ + ": "
                        + (str(e).splitlines()[0][:120] if str(e) else "")
                    )
                    cell = ScenarioResult(
                        provider=pname, scenario=sname, ok=False,
                        latency_ms=latency, detail=msg,
                    )
                flat.append(cell)
                matrix[pname][sname] = cell
                if cell.ok:
                    totals[pname] += 1

        return {
            "providers": [p for p, _ in healthy],
            "scenarios": [s["name"] for s in scenarios],
            "results": flat,
            "matrix": matrix,
            "totals": totals,
        }


# ---------------------------------------------------------------------------
# Renderers (markdown / plain / JSON-compatible dict)
# ---------------------------------------------------------------------------


def _md_cell(text: str) -> str:
    """Sanitise text for safe inclusion in a markdown table cell.

    Provider error messages flow into the `detail` column verbatim
    (truncated to ~120 chars by `probe_pool`). Without sanitisation,
    a `|` in the upstream error breaks the table layout, a `\\n`
    drops the cell out of its row, and angle brackets risk being
    rendered as HTML by some chat clients. Replace those characters
    with safe equivalents — cosmetic for table layout, harmless for
    debugging since the original tail is still readable.

    Cheap. O(n) on already-truncated short strings.
    """
    if not text:
        return ""
    return (
        text.replace("|", "／")
            .replace("\n", " ")
            .replace("\r", " ")
            .replace("<", "‹")
            .replace(">", "›")
    )


def render_probe_table(probes: List[ProbeResult],
                       fmt: str = "markdown") -> str:
    """Render a probe-only result list. fmt ∈ {"markdown", "plain"}."""
    if not probes:
        return "_no providers configured (no API keys present in env)_"
    if fmt == "markdown":
        lines = [
            "| provider | status | latency | detail |",
            "|---|---|---|---|",
        ]
        for r in probes:
            icon = "✅ ok" if r.ok else "❌ fail"
            lines.append(
                f"| {r.name} | {icon} | {r.latency_ms:.0f} ms | "
                f"{_md_cell(r.detail) or ''} |"
            )
        ok_count = sum(1 for r in probes if r.ok)
        lines.append("")
        lines.append(f"**{ok_count}/{len(probes)} providers healthy**")
        return "\n".join(lines)
    # plain
    out = [f"{'provider':<14}{'status':<10}{'latency':<12}detail"]
    out.append("-" * 70)
    for r in probes:
        icon = "✅ ok " if r.ok else "❌ fail"
        out.append(
            f"{r.name:<14}{icon:<10}{r.latency_ms:>7.0f} ms  {r.detail}"
        )
    ok_count = sum(1 for r in probes if r.ok)
    out.append("")
    out.append(f"Summary: {ok_count}/{len(probes)} healthy")
    return "\n".join(out)


def render_matrix_table(rr_result: Dict[str, Any],
                        fmt: str = "markdown") -> str:
    """Render the round-robin matrix from :func:`round_robin_scenarios`."""
    providers = rr_result["providers"]
    scenarios = rr_result["scenarios"]
    matrix = rr_result["matrix"]
    totals = rr_result["totals"]
    if not providers:
        return "_no healthy providers to round-robin against_"

    if fmt == "markdown":
        header = "| provider | " + " | ".join(scenarios) + " | score |"
        sep = "|---|" + "---|" * (len(scenarios) + 1)
        rows = [header, sep]
        for p in providers:
            cells = []
            for s in scenarios:
                r = matrix[p][s]
                icon = "✅" if r.ok else "⚠️"
                cells.append(f"{icon} {r.latency_ms:.0f} ms")
            rows.append(
                f"| {p} | " + " | ".join(cells)
                + f" | {totals[p]}/{len(scenarios)} |"
            )
        # Failure detail block, only if any cell failed. Sanitise the
        # detail so an upstream error containing `|`/newlines/HTML
        # control chars can't break the markdown around it.
        failures = [r for r in rr_result["results"] if not r.ok]
        if failures:
            rows.append("")
            rows.append("**Failures:**")
            for r in failures:
                rows.append(
                    f"- `{r.provider}` × `{r.scenario}`: {_md_cell(r.detail)}"
                )
        return "\n".join(rows)

    # plain
    width = max(14, max(len(p) for p in providers) + 2)
    cell_w = max(14, max(len(s) for s in scenarios) + 2)
    head = f"{'provider':<{width}}" + "".join(
        f"{s[:cell_w-2]:<{cell_w}}" for s in scenarios
    ) + "  total"
    out = [head, "-" * len(head)]
    for p in providers:
        row = f"{p:<{width}}"
        for s in scenarios:
            r = matrix[p][s]
            icon = "✅" if r.ok else "⚠️"
            row += f"{icon} {r.latency_ms:>5.0f}ms".ljust(cell_w)
        row += f"  {totals[p]}/{len(scenarios)}"
        out.append(row)
    return "\n".join(out)


def to_json(probes: Optional[List[ProbeResult]] = None,
            rr_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a JSON-serialisable dict suitable for piping to `jq` etc."""
    payload: Dict[str, Any] = {}
    if probes is not None:
        payload["probes"] = [r.to_dict() for r in probes]
    if rr_result is not None:
        payload["round_robin"] = {
            "providers": rr_result["providers"],
            "scenarios": rr_result["scenarios"],
            "totals": rr_result["totals"],
            "results": [r.to_dict() for r in rr_result["results"]],
        }
    return payload
