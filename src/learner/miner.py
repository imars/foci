# src/learner/miner.py
"""Miner — Milestone 1 of the self-improvement loop.

Reads the append-only observation log (M0, PR #338), groups events by
session, and asks Claude to extract candidate improvements in four
categories from §6 of docs/design/self_improvement_loop.md:

  1. Regression classes    — recurring coder failure patterns
  2. Tester rules          — gaps between tester verdicts and outcomes
  3. Candidate skills      — projects/sub-projects that converged cleanly
  4. Decomposition priors  — architect choices that correlate with success

The miner is strictly read-only:
  - Input:  observation JSONL files under data/observations/ (and
            per-worktree data/observations/ for the M0 seed corpus).
  - Output: one markdown report at out/miner/reports/<ts>.md.

Nothing else is touched. No prompts, skills, or tester rules are
updated here — those are M2+ and go through a separate promotion PR.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Config knobs. Kept in the module rather than a config file because the
# miner is a dev tool; changes here are reviewable in the same PR as the
# behaviour they affect.
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "claude-sonnet-4-5"           # Sonnet 4.5 — only used by the direct anthropic/openrouter callers. The runtime route ignores this and lets the pipeline pool choose.
DEFAULT_WINDOW_DAYS = 7                       # Design §8 M1 — weekly cadence.
DEFAULT_TOKEN_CEILING = 120_000               # Total input+output across all 4 categories.
DEFAULT_MAX_OUTPUT_TOKENS = 4096              # Per-category output cap.
DEFAULT_REPORT_ROOT = Path("out/miner/reports")
DEFAULT_PROVIDER = "runtime"                  # runtime|auto|anthropic|openrouter — 'runtime' routes through src.runtime.llm_provider's health-aware pool (PR #<runtime-wire>); direct callers remain for override.

CATEGORY_ORDER = [
    "regression_classes",
    "tester_rules",
    "candidate_skills",
    "decomposition_priors",
]

CATEGORY_TITLE = {
    "regression_classes":   "Regression classes",
    "tester_rules":         "Tester rules",
    "candidate_skills":     "Candidate skills",
    "decomposition_priors": "Decomposition priors",
}

# Per-category capability hints. These are currently declarative — the
# pipeline's ProviderHealthRegistry + model_selector already pick by
# health, latency, and complexity tier, and there's no capability schema
# in config/model_priority.yaml yet. We surface the hints in the report
# so when a capability schema lands (follow-up), wiring becomes a local
# edit to _runtime_caller rather than a prompt-contract change.
CATEGORY_CAPABILITIES = {
    "regression_classes":   ["long_context", "structured_markdown"],
    "tester_rules":         ["long_context", "structured_markdown"],
    "candidate_skills":     ["structured_markdown"],
    "decomposition_priors": ["structured_markdown"],
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SessionSummary:
    """Compact per-session view fed to the miner prompts.

    Raw events are kept out of the prompt — we summarise into structural
    facts (counts, outcomes, error signatures) so the prompt stays small
    regardless of corpus size. The miner prompt asks for *signatures* and
    *session refs*, not verbatim transcript.
    """
    session_id: Optional[str]
    project_slug: Optional[str]
    first_ts: str
    last_ts: str
    user_utterances: int
    dispatched_tasks: int
    architect_manifests: List[str]
    coder_runs: int
    tester_verdicts: int
    tester_failures: int
    final_success: Optional[bool]
    final_tester_attempts: Optional[int]
    final_cycles: Optional[int]
    duration_s: Optional[float]
    model: Optional[str]
    error_sigs: List[str]                     # distinct tester error signatures, in order seen
    output_file: Optional[str] = None
    escape_hatches: List[str] = field(default_factory=list)


@dataclass
class CategoryResult:
    name: str
    markdown: str
    input_tokens: int
    output_tokens: int
    error: Optional[str] = None
    # Which provider actually served the call. Populated by the runtime
    # caller; None for the direct callers (anthropic/openrouter — their
    # identity is already in the report's `model` field).
    served_by: Optional[str] = None


@dataclass
class MinerReport:
    generated_at: str
    window: str                                     # As given on CLI ('7d', '24h', '30m') — renders verbatim.
    project_filter: Optional[str]
    corpus: Dict[str, Any]
    model: str
    categories: List[CategoryResult]
    total_input_tokens: int
    total_output_tokens: int
    token_ceiling: int
    aborted: bool = False
    abort_reason: Optional[str] = None
    # Which provider mode was used. 'runtime' means categories.served_by is
    # the actual provider per call; 'anthropic'/'openrouter'/'auto' means
    # the model field above is the truthful identifier.
    provider_mode: Optional[str] = None
    # schema v2 — rolled up from EventType.PROVIDER_CALL events. Empty
    # list if the window has no provider_call events (logs predate v2).
    provider_spend: List["ProviderSpendRow"] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Log discovery and loading
# ---------------------------------------------------------------------------

def _canonical_from_git_file(git_file: Path) -> Optional[Path]:
    """If ``git_file`` is a git-worktree ``.git`` *file* pointing at the
    canonical repo's ``.git/worktrees/<name>`` gitdir, return the canonical
    checkout path. Returns ``None`` for anything else.
    """
    try:
        text = git_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    # Canonical layout: <canonical>/.git/worktrees/<name>
    # So the canonical checkout is gitdir.parents[2] (worktrees → .git → canonical).
    try:
        if gitdir.name and gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
            return gitdir.parent.parent.parent
    except Exception:
        pass
    return None


def _repo_root() -> Optional[Path]:
    """Locate the foci repo's *canonical* checkout without hardcoding a
    user path.

    Preference order:
      1. ``FOCI_REPO_ROOT`` env var (explicit override).
      2. Script location — if the miner is running from the canonical
         checkout, ``Path(__file__).resolve().parents[2]`` *is* the repo
         root. If it's running from a git worktree, that ``parents[2]``
         is the worktree — we then follow the worktree's ``.git`` file
         to discover the canonical checkout, because observation logs
         from *sibling* worktrees live under the canonical checkout's
         ``.claude/worktrees/`` tree, not the current worktree's.
      3. Walk up from cwd for a directory that has ``.git`` as a
         directory (that's canonical — worktrees have ``.git`` as a file).
    """
    env = os.environ.get("FOCI_REPO_ROOT")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
    try:
        here = Path(__file__).resolve().parents[2]
        git_entry = here / ".git"
        if git_entry.is_dir():
            return here
        if git_entry.is_file():
            canonical = _canonical_from_git_file(git_entry)
            if canonical is not None and canonical.exists():
                return canonical
        # No .git at all: treat `here` as the repo root if it has the
        # structural markers we expect. Keeps test fixtures and packaged
        # installs working.
        if (here / "src").is_dir() and (here / "data").exists():
            return here
    except Exception:
        pass
    cwd = Path.cwd().resolve()
    for ancestor in [cwd, *cwd.parents]:
        if (ancestor / ".git").is_dir() and (ancestor / "src").is_dir():
            return ancestor
    return None


def _candidate_roots() -> List[Path]:
    """Return well-known observation-log roots to scan by default.

    The M0 corpus is scattered across worktrees (one events.jsonl per
    worktree, because ``slate_data_dir()`` resolves relative to cwd). For
    M1 we want the union — any worktree's output counts as real signal.
    Explicit ``--log-path`` overrides this list.

    The scan is script-relative and env-driven only; no user path is
    hardcoded, so the module is portable across checkouts and CI.
    """
    roots: List[Path] = []
    # Always include cwd-relative — usually empty unless tests ran here,
    # but cheap to check and useful when the miner is invoked mid-worktree.
    roots.append(Path("data/observations"))

    repo = _repo_root()
    if repo is not None:
        roots.append(repo / "data" / "observations")
        # Both worktree conventions Foci has used in practice:
        # Claude/.claude/worktrees/... (older) and .claude/worktrees/... (newer).
        for wt_parent in ("Claude/.claude/worktrees", ".claude/worktrees"):
            wtp = repo / wt_parent
            if wtp.is_dir():
                for sub in wtp.iterdir():
                    p = sub / "data" / "observations"
                    if p.is_dir():
                        roots.append(p)

    # Also walk parents of cwd for a .claude/worktrees dir, in case the
    # miner is invoked from a detached checkout not under the repo root.
    here = Path.cwd().resolve()
    for ancestor in [here, *here.parents]:
        wt = ancestor / ".claude" / "worktrees"
        if wt.is_dir():
            for sub in wt.iterdir():
                p = sub / "data" / "observations"
                if p.is_dir():
                    roots.append(p)
            break

    # De-dup by resolved path (so symlinks to the same dir collapse).
    seen: set = set()
    out: List[Path] = []
    for r in roots:
        key = str(r.resolve()) if r.exists() else str(r)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _find_log_files(roots: Iterable[Path]) -> List[Path]:
    """Expand month-partitioned directories into concrete events.jsonl files."""
    files: List[Path] = []
    for r in roots:
        if not r.exists():
            continue
        if r.is_file() and r.suffix == ".jsonl":
            files.append(r)
            continue
        for jsonl in sorted(r.rglob("events.jsonl")):
            files.append(jsonl)
    return files


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def load_events(
    paths: Iterable[Path],
    since: Optional[datetime] = None,
    project_slug: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read + dedupe + filter observation records.

    Dedup key is (timestamp, event_type, session_id, turn_id). The same
    event can appear in multiple worktrees if filesystems were copied;
    dedup keeps the first one encountered.
    """
    events: List[Dict[str, Any]] = []
    seen: set = set()
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = (
                        e.get("timestamp"),
                        e.get("event_type"),
                        e.get("session_id"),
                        e.get("turn_id"),
                    )
                    if k in seen:
                        continue
                    seen.add(k)
                    events.append(e)
        except OSError:
            continue
    if since is not None:
        events = [e for e in events if (_parse_iso(e.get("timestamp", "")) or datetime.min.replace(tzinfo=timezone.utc)) >= since]
    if project_slug:
        events = [e for e in events if e.get("project_slug") == project_slug]
    events.sort(key=lambda e: e.get("timestamp") or "")
    return events


# ---------------------------------------------------------------------------
# Sessionisation
# ---------------------------------------------------------------------------

def _session_key(event: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Group events.

    Prefer session_id. When it is missing, fall back to turn_id alone —
    not turn_id + slug, because a single run can start with slug=null
    (L1 user_utterance before routing) and later events carry a slug
    (L2 coder_run), and those belong in the same bucket.
    """
    sid = event.get("session_id")
    if sid:
        return ("s", sid)
    tid = event.get("turn_id")
    if tid:
        return ("t", tid)
    return ("t", event.get("timestamp", "")[:16])


def sessionize(events: List[Dict[str, Any]]) -> List[SessionSummary]:
    buckets: Dict[Tuple[str, Optional[str]], List[Dict[str, Any]]] = defaultdict(list)
    for e in events:
        buckets[_session_key(e)].append(e)

    summaries: List[SessionSummary] = []
    for key, evs in buckets.items():
        evs.sort(key=lambda e: e.get("timestamp") or "")
        sid = evs[0].get("session_id") or f"[unkn:{key[1]}]"
        slug = next((e.get("project_slug") for e in evs if e.get("project_slug")), None)
        arch = [
            e["payload"].get("manifest_name")
            for e in evs
            if e.get("event_type") == "architect_decomposition"
            and e.get("payload", {}).get("manifest_name")
        ]
        # Tester failures — distinct error signatures preserved in order.
        error_sigs: List[str] = []
        tester_failures = 0
        for e in evs:
            if e.get("event_type") != "tester_verdict":
                continue
            p = e.get("payload", {}) or {}
            if p.get("success") is False:
                tester_failures += 1
            sig = (p.get("error_sig") or "").strip()
            if sig and sig not in error_sigs:
                error_sigs.append(sig)
        # Final outcome.
        bo = next((e for e in reversed(evs) if e.get("event_type") == "build_outcome"), None)
        final_success = None
        final_tester_attempts = None
        final_cycles = None
        duration_s = None
        output_file = None
        model = None
        if bo:
            bop = bo.get("payload", {}) or {}
            final_success = bop.get("success")
            final_tester_attempts = bop.get("tester_attempts")
            final_cycles = bop.get("cycles")
            duration_s = bop.get("duration_s")
            output_file = bop.get("output_file")
            model = bop.get("current_model")
        if not model:
            model = next(
                (e.get("payload", {}).get("current_model")
                 for e in evs if e.get("event_type") in ("coder_run", "tester_verdict")
                 and e.get("payload", {}).get("current_model")),
                None,
            )
        escape = [
            e.get("payload", {}).get("escape_hatch")
            for e in evs
            if e.get("payload", {}).get("escape_hatch")
        ]
        summaries.append(SessionSummary(
            session_id=sid,
            project_slug=slug,
            first_ts=evs[0].get("timestamp", ""),
            last_ts=evs[-1].get("timestamp", ""),
            user_utterances=sum(1 for e in evs if e.get("event_type") == "user_utterance"),
            dispatched_tasks=sum(1 for e in evs if e.get("event_type") == "dispatched_task"),
            architect_manifests=arch,
            coder_runs=sum(1 for e in evs if e.get("event_type") == "coder_run"),
            tester_verdicts=sum(1 for e in evs if e.get("event_type") == "tester_verdict"),
            tester_failures=tester_failures,
            final_success=final_success,
            final_tester_attempts=final_tester_attempts,
            final_cycles=final_cycles,
            duration_s=duration_s,
            model=model,
            error_sigs=error_sigs,
            output_file=output_file,
            escape_hatches=sorted(set(x for x in escape if x)),
        ))
    summaries.sort(key=lambda s: s.first_ts or "")
    return summaries


def corpus_stats(events: List[Dict[str, Any]], summaries: List[SessionSummary]) -> Dict[str, Any]:
    return {
        "event_count": len(events),
        "session_count": len(summaries),
        "project_counts": dict(Counter(s.project_slug or "(none)" for s in summaries)),
        "event_type_counts": dict(Counter(e.get("event_type") for e in events)),
        "success_count": sum(1 for s in summaries if s.final_success is True),
        "failure_count": sum(1 for s in summaries if s.final_success is False),
        "in_progress_count": sum(1 for s in summaries if s.final_success is None),
    }


# ---------------------------------------------------------------------------
# Provider-level token spend — schema v2, EventType.PROVIDER_CALL.
# Pre-LLM mechanical rollup. Not fed to Claude; rendered directly in the
# report so the reader can see per-provider cost without a dashboard scrape.
# ---------------------------------------------------------------------------

@dataclass
class ProviderSpendRow:
    provider: str
    model: Optional[str]
    caller: Optional[str]
    calls: int
    ok: int
    rate_limit: int
    other_failures: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    sessions: int
    latency_ms_avg: int


def provider_spend_stats(events: List[Dict[str, Any]]) -> List[ProviderSpendRow]:
    """Aggregate ``provider_call`` events by (provider, model, caller).

    Rows are sorted by total tokens desc so the heavy callers surface
    first. Empty input returns an empty list — the renderer handles that
    as "no provider_call events in this window".
    """
    calls_by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    sessions_by_key: Dict[Tuple[str, str, str], set] = defaultdict(set)
    for e in events:
        if e.get("event_type") != "provider_call":
            continue
        p = e.get("payload") or {}
        key = (
            str(p.get("provider") or "(unknown)"),
            str(p.get("model") or "(unknown)"),
            str(p.get("caller") or "(unattributed)"),
        )
        calls_by_key[key].append(p)
        sid = e.get("session_id")
        if sid:
            sessions_by_key[key].add(sid)

    rows: List[ProviderSpendRow] = []
    for key, payloads in calls_by_key.items():
        provider, model, caller = key
        ok = sum(1 for p in payloads if p.get("status") == "ok")
        rl = sum(1 for p in payloads if p.get("status") == "rate_limit")
        other = len(payloads) - ok - rl
        in_tok = sum(int(p.get("input_tokens") or 0) for p in payloads)
        out_tok = sum(int(p.get("output_tokens") or 0) for p in payloads)
        cr = sum(int(p.get("cache_read_tokens") or 0) for p in payloads)
        cc = sum(int(p.get("cache_creation_tokens") or 0) for p in payloads)
        latencies = [int(p.get("latency_ms") or 0) for p in payloads if p.get("latency_ms") is not None]
        avg_lat = int(sum(latencies) / len(latencies)) if latencies else 0
        rows.append(ProviderSpendRow(
            provider=provider,
            model=model if model != "(unknown)" else None,
            caller=caller if caller != "(unattributed)" else None,
            calls=len(payloads),
            ok=ok,
            rate_limit=rl,
            other_failures=other,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cr,
            cache_creation_tokens=cc,
            sessions=len(sessions_by_key.get(key, set())),
            latency_ms_avg=avg_lat,
        ))
    rows.sort(key=lambda r: -(r.input_tokens + r.output_tokens))
    return rows


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

LlmCallable = Callable[[str, str, int], Tuple[str, int, int, Optional[str]]]
"""(system, user, max_tokens) -> (text, input_tokens, output_tokens, served_by).

``served_by`` is the provider name that actually handled the call when the
miner routes via the runtime pool (e.g. ``"cerebras"``, ``"mistral"``),
or ``None`` for the direct Anthropic / OpenRouter callers where the
provider identity is already implicit in the report's ``model`` field.

Error sentinel: if the returned text starts with ``LLM_ERROR_PREFIX``,
``run_miner`` treats the category as failed — it records the text as
the category's ``error`` field (not just its markdown body) so the
per-category token-spend table doesn't read as falsely clean.
"""

LLM_ERROR_PREFIX = "[miner-error] "
MIN_OUTPUT_TOKENS = 256  # Don't make an API call with a smaller output budget than this.


def _anthropic_caller(model: str) -> LlmCallable:
    """Anthropic SDK with prompt caching on the shared system prompt."""
    import anthropic
    client = anthropic.Anthropic()

    def call(system: str, user: str, max_tokens: int) -> Tuple[str, int, int, Optional[str]]:
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user}],
            )
            text_parts = []
            for block in resp.content or []:
                if getattr(block, "type", None) == "text":
                    text_parts.append(block.text)
            text = "\n".join(text_parts).strip() or "[miner] empty response from model"
            in_tok = (
                getattr(resp.usage, "input_tokens", 0)
                + getattr(resp.usage, "cache_read_input_tokens", 0)
                + getattr(resp.usage, "cache_creation_input_tokens", 0)
            )
            out_tok = getattr(resp.usage, "output_tokens", 0)
            return (text, int(in_tok), int(out_tok), None)
        except Exception as e:                                              # noqa: BLE001
            return (f"{LLM_ERROR_PREFIX}anthropic call failed: {type(e).__name__}: {e}", 0, 0, None)

    return call


def _openrouter_caller(model: str) -> LlmCallable:
    """OpenRouter via the OpenAI SDK. Ian's .env has OPENROUTER_API_KEY and
    no ANTHROPIC_API_KEY, so this is the default live route. Model names
    that don't contain a '/' are auto-prefixed with 'anthropic/' so the
    miner remains a *Claude-based* agent per design §2.
    """
    from openai import OpenAI
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        def _noop(_s, _u, _m):
            return ("[miner] OPENROUTER_API_KEY unset", 0, 0, None)
        return _noop
    if "/" not in model:
        model = f"anthropic/{model}"
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    def call(system: str, user: str, max_tokens: int) -> Tuple[str, int, int, Optional[str]]:
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            text = (resp.choices[0].message.content or "").strip() or "[miner] empty response from model"
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return (text, in_tok, out_tok, None)
        except Exception as e:                                              # noqa: BLE001
            return (f"{LLM_ERROR_PREFIX}openrouter call failed: {type(e).__name__}: {e}", 0, 0, None)

    return call


def _runtime_caller(capabilities: Optional[List[str]] = None) -> LlmCallable:
    """Route miner calls through src.runtime.llm_provider's pre-warmed pool.

    Pipeline-agnostic: the miner no longer assumes a specific provider.
    Iteration order follows ``_REMOTE_PROVIDERS`` in llm_provider.py, filtered
    by ``ProviderHealthRegistry.is_available()`` so rate-limited / 402'd /
    403'd providers are skipped. On failure we call ``record_failure()`` with
    the same error classifier the main pipeline uses, so the miner's traffic
    contributes to the shared health signal instead of running in a silo.

    ``capabilities`` is currently informational — the pipeline's selector
    routes by complexity tier and health, not by explicit capability flags.
    Wired up here so a future capability schema in model_priority.yaml is
    a local edit.
    """
    try:
        from src.runtime.llm_provider import (
            _REMOTE_PROVIDERS,
            _classify_error,
            _extract_usage,
            _get_provider_pool,
        )
        from src.runtime.provider_health import ProviderHealthRegistry
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as e:
        def _no_runtime(_s, _u, _m, _err=str(e)):
            return (f"{LLM_ERROR_PREFIX}runtime pipeline import failed: {_err}", 0, 0, None)
        return _no_runtime

    pool = _get_provider_pool()
    if not pool:
        def _no_pool(_s, _u, _m):
            return (
                f"{LLM_ERROR_PREFIX}runtime pool is empty — no provider credentials in env",
                0, 0, None,
            )
        return _no_pool

    health = ProviderHealthRegistry.get_instance()
    # Ordered provider name list from the pipeline registry, intersected
    # with what actually got built in the pool (envs set + SDK available).
    ordered = [name for (name, *_) in _REMOTE_PROVIDERS if name in pool]

    def call(system: str, user: str, max_tokens: int) -> Tuple[str, int, int, Optional[str]]:
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        attempts: List[str] = []
        for name in ordered:
            if not health.is_available(name):
                attempts.append(f"{name}:unavailable")
                continue
            llm = pool.get(name)
            if llm is None:
                continue
            start = time.time()
            try:
                # max_tokens honours the per-category remaining budget. Some
                # providers need it as model_kwargs rather than top-level; we
                # try top-level first and fall back if the SDK complains.
                try:
                    resp = llm.invoke(messages, max_tokens=max_tokens)
                except TypeError:
                    resp = llm.invoke(messages)
            except Exception as exc:                                        # noqa: BLE001
                latency_ms = (time.time() - start) * 1000
                err_type = _classify_error(str(exc))
                health.record_failure(name, err_type)
                attempts.append(f"{name}:{err_type}")
                print(f"[miner] runtime call to {name} failed ({err_type}): {type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)
                continue
            latency_ms = (time.time() - start) * 1000
            health.record_success(name, latency_ms)
            usage = _extract_usage(resp)
            text = (getattr(resp, "content", "") or "").strip() or "[miner] empty response from model"
            return (
                text,
                int(usage.get("input_tokens") or 0),
                int(usage.get("output_tokens") or 0),
                name,
            )
        return (
            f"{LLM_ERROR_PREFIX}all runtime providers failed — attempts: {', '.join(attempts) or '(none)'}",
            0, 0, None,
        )

    return call


def _default_claude_caller(model: str, provider: str = DEFAULT_PROVIDER) -> LlmCallable:
    """Build an LLM caller, selecting a provider.

    - ``runtime`` (default): route via src.runtime.llm_provider's pool, which
      is health-aware, round-robin-capable, and honors the pipeline's circuit
      breaker. Pipeline-agnostic; no Claude assumption.
    - ``auto``: legacy behaviour — direct Anthropic SDK if ANTHROPIC_API_KEY,
      else direct OpenRouter. Kept as an override for runs that need a
      Claude-specific prompt contract.
    - ``anthropic`` / ``openrouter``: hard overrides for the direct callers.
    """
    resolved = provider
    if resolved == "runtime":
        return _runtime_caller()
    if resolved == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            resolved = "anthropic"
        elif os.environ.get("OPENROUTER_API_KEY"):
            resolved = "openrouter"
        else:
            def _no_key(_s, _u, _m):
                return (f"{LLM_ERROR_PREFIX}no LLM credentials: set ANTHROPIC_API_KEY or OPENROUTER_API_KEY, or use --provider runtime", 0, 0, None)
            return _no_key

    if resolved == "anthropic":
        try:
            return _anthropic_caller(model)
        except ImportError as e:
            def _no_sdk(_s, _u, _m, _err=str(e)):
                return (f"{LLM_ERROR_PREFIX}anthropic SDK import failed: {_err}", 0, 0, None)
            return _no_sdk
    if resolved == "openrouter":
        return _openrouter_caller(model)

    def _unknown(_s, _u, _m, _p=resolved):
        return (f"{LLM_ERROR_PREFIX}unknown provider: {_p}", 0, 0, None)
    return _unknown


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the Foci self-improvement miner. You read structured observation summaries from the Loki auto-coding pipeline and extract *candidate* improvements. The human operator reviews your report and decides what lands. You never propose changes; you propose *candidates*.

Ground rules:
- Be blunt about weak signal. If the corpus is too small to extract a given category, say so. Do NOT pad with speculation.
- Every candidate must include: a one-line signature, observed count, session refs, a confidence hedge (strong / medium / weak / speculative), and a proposed action phrased as "If promoted: ...".
- Session refs are session_id values from the summaries you are given. Keep them as-is.
- Do NOT quote raw transcripts or file bodies — they are not in the input by design.
- Output GitHub-flavoured markdown. Use `### Candidate N: <signature>` as candidate headings.
- At the top of your section, include a one-paragraph "Signal read" noting corpus size, strongest signal, and where the data is thin.
"""


def _format_sessions_block(summaries: List[SessionSummary], include_errors: bool = True) -> str:
    """Compact per-session lines the prompts share."""
    lines: List[str] = []
    for s in summaries:
        parts = [
            f"- session_id={s.session_id}",
            f"project={s.project_slug or '(none)'}",
            f"outcome={s.final_success}",
            f"tester_attempts={s.final_tester_attempts}",
            f"cycles={s.final_cycles}",
            f"dur={s.duration_s}",
            f"model={s.model}",
        ]
        if s.architect_manifests:
            parts.append(f"manifests={s.architect_manifests}")
        if s.escape_hatches:
            parts.append(f"escape={s.escape_hatches}")
        lines.append(", ".join(parts))
        if include_errors and s.error_sigs:
            for sig in s.error_sigs:
                lines.append(f"    · err: {sig}")
    return "\n".join(lines) if lines else "(no sessions in window)"


def _prompt_regression_classes(summaries: List[SessionSummary]) -> str:
    return (
        "## Category: Regression classes\n\n"
        "Cluster tester error signatures across sessions into recurring coder failure patterns. "
        "A regression class is a failure the coder hit in more than one session, or hit repeatedly "
        "within one session before resolving. Signatures that appear once across the whole corpus "
        "are probably not regressions — mark them as weak.\n\n"
        "For each candidate:\n"
        "- Signature (1 line, normalised — strip file paths, line numbers, variable names)\n"
        "- Observed count (number of distinct sessions, not total occurrences)\n"
        "- Session refs\n"
        "- Confidence (strong / medium / weak / speculative)\n"
        "- Proposed action (e.g. 'If promoted: add a negative-example block to the coder fix-turn prompt')\n\n"
        "Sessions:\n"
        f"{_format_sessions_block(summaries, include_errors=True)}\n"
    )


def _prompt_tester_rules(summaries: List[SessionSummary]) -> str:
    # Tester rules are the shakiest category from raw observations: the
    # log does not capture "bugs the user caught that the tester missed"
    # (that would require user-correction prose, which lives in session
    # archives, not here). Be explicit with the model about what it can
    # and cannot infer.
    return (
        "## Category: Tester rules\n\n"
        "Identify tester gaps. The observation log does NOT include user correction prose, so you "
        "cannot directly see 'bugs the user caught that the tester missed'. Instead, infer gap "
        "candidates from:\n"
        "  - sessions with high tester_attempts before eventual success (late-caught bugs)\n"
        "  - sessions that failed and had non-null final error_sig (bugs that exhausted the loop)\n"
        "  - error signatures that appear *only* inside one session (possibly one-off, possibly a "
        "    gap that should become a permanent rule if it recurs)\n"
        "Be explicit that this signal is indirect. Many candidates here should be marked weak or "
        "speculative. If the data doesn't support *any* strong candidate, say so.\n\n"
        "For each candidate:\n"
        "- Bug class (1 line)\n"
        "- Draft rule (1 line, phrased as a check the tester should perform)\n"
        "- Session refs\n"
        "- Confidence\n"
        "- Proposed action\n\n"
        "Sessions:\n"
        f"{_format_sessions_block(summaries, include_errors=True)}\n"
    )


def _prompt_candidate_skills(summaries: List[SessionSummary]) -> str:
    return (
        "## Category: Candidate skills\n\n"
        "Identify projects or sub-projects that converged cleanly — candidates for named skills that "
        "L1 could cite rather than rediscovering. Good markers: build_outcome.success=True, low "
        "tester_attempts (≤2), moderate cycles, same project slug succeeding across multiple "
        "sessions. One-off successes are weak candidates; repeated clean convergence on the same "
        "pattern is strong.\n\n"
        "For each candidate:\n"
        "- Pattern (1 line — 'a simple hello-world HTML page', 'MathJax-in-textarea display' etc.)\n"
        "- Successful session refs\n"
        "- Confidence\n"
        "- Proposed action (e.g. 'If promoted: extract as reusable skill in Claude-Code skill format')\n\n"
        "Sessions:\n"
        f"{_format_sessions_block(summaries, include_errors=False)}\n"
    )


def _prompt_decomposition_priors(summaries: List[SessionSummary]) -> str:
    return (
        "## Category: Decomposition priors\n\n"
        "Look at architect_decomposition events (manifest_name + build_steps_count, visible in the "
        "'manifests' field of each session line). Correlate with outcome, tester_attempts, and "
        "cycles. A prior is a hint like 'for TeX/MathJax work, prefer the update_tex_formula manifest' "
        "that the architect could preload.\n\n"
        "For each candidate:\n"
        "- Hint (1 line)\n"
        "- Build shape it produced (manifest name + step count)\n"
        "- Outcome summary (successes / failures / attempts)\n"
        "- Confidence\n"
        "- Proposed action\n\n"
        "Sessions:\n"
        f"{_format_sessions_block(summaries, include_errors=False)}\n"
    )


CATEGORY_PROMPT_FN = {
    "regression_classes":   _prompt_regression_classes,
    "tester_rules":         _prompt_tester_rules,
    "candidate_skills":     _prompt_candidate_skills,
    "decomposition_priors": _prompt_decomposition_priors,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_miner(
    events: List[Dict[str, Any]],
    *,
    window: str = f"{DEFAULT_WINDOW_DAYS}d",
    project_filter: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
    token_ceiling: int = DEFAULT_TOKEN_CEILING,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    llm: Optional[LlmCallable] = None,
    dry_run: bool = False,
) -> MinerReport:
    """Run the miner over a pre-loaded event list. Pure function of events.

    `llm` is injectable for tests. If None and dry_run is False, uses the
    anthropic SDK directly. If dry_run is True, skips LLM calls entirely
    and writes a mechanical-only report (useful for verifying plumbing
    against fixtures without spending tokens).
    """
    summaries = sessionize(events)
    stats = corpus_stats(events, summaries)
    categories: List[CategoryResult] = []
    total_in = 0
    total_out = 0
    aborted = False
    abort_reason: Optional[str] = None

    if dry_run:
        # Deterministic placeholder per category so the report still has
        # the expected structure and tests can assert against it.
        for name in CATEGORY_ORDER:
            user = CATEGORY_PROMPT_FN[name](summaries)
            categories.append(CategoryResult(
                name=name,
                markdown=f"*dry-run — LLM skipped. Input size: {len(user)} chars.*",
                input_tokens=0,
                output_tokens=0,
            ))
    else:
        caller = llm if llm is not None else _default_claude_caller(model, provider)
        for name in CATEGORY_ORDER:
            used = total_in + total_out
            remaining = token_ceiling - used
            # Clamp the per-call output budget to what's genuinely left. If
            # the remaining budget can't support a reasonable response,
            # abort rather than making a doomed call.
            if remaining < MIN_OUTPUT_TOKENS:
                aborted = True
                abort_reason = (
                    f"token ceiling {token_ceiling} reached before category "
                    f"'{name}' (used {used}, remaining {remaining} < min {MIN_OUTPUT_TOKENS})"
                )
                categories.append(CategoryResult(
                    name=name, markdown=f"*skipped: {abort_reason}*",
                    input_tokens=0, output_tokens=0, error=abort_reason,
                ))
                continue
            user = CATEGORY_PROMPT_FN[name](summaries)
            mx = min(max_output_tokens, remaining)
            result = caller(SYSTEM_PROMPT, user, mx)
            # 4-tuple is the post-runtime-wire shape; older callers returned
            # a 3-tuple. Accept both so test fixtures aren't forced to update.
            if len(result) == 4:
                text, in_tok, out_tok, served_by = result
            else:
                text, in_tok, out_tok = result
                served_by = None
            total_in += in_tok
            total_out += out_tok
            # If the caller signalled failure, record it as `error` so the
            # token table reads honestly and the report-reader sees the
            # category as not-really-populated.
            err: Optional[str] = None
            if text.startswith(LLM_ERROR_PREFIX):
                err = text[len(LLM_ERROR_PREFIX):].strip()
            categories.append(CategoryResult(
                name=name, markdown=text, input_tokens=in_tok,
                output_tokens=out_tok, error=err, served_by=served_by,
            ))

    return MinerReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        window=window,
        project_filter=project_filter,
        corpus=stats,
        model=model,
        categories=categories,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        token_ceiling=token_ceiling,
        aborted=aborted,
        abort_reason=abort_reason,
        provider_spend=provider_spend_stats(events),
        provider_mode=provider,
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_report(report: MinerReport, summaries: List[SessionSummary]) -> str:
    """Render the miner report as markdown."""
    lines: List[str] = []
    lines.append(f"# Miner report — {report.generated_at}\n")
    lines.append(f"_M1 of docs/design/self_improvement_loop.md. Read-only candidates — no promotions land from this pass._\n")

    # Metadata + budget.
    lines.append("## Run metadata\n")
    lines.append(f"- Window: last `{report.window}`")
    lines.append(f"- Project filter: `{report.project_filter or 'none'}`")
    if report.provider_mode == "runtime":
        # Model field is meaningless here — the runtime pool picks whichever
        # healthy provider is first in _REMOTE_PROVIDERS. Per-category actual
        # provider is shown under each section; roll it up in the metadata
        # too so readers don't have to hunt.
        served = [c.served_by for c in report.categories if c.served_by]
        uniq = sorted(set(served)) if served else []
        if uniq:
            lines.append(f"- Provider mode: `runtime` (health-aware pool) — categories served by: {', '.join(f'`{p}`' for p in uniq)}")
        else:
            lines.append(f"- Provider mode: `runtime` (health-aware pool) — no successful calls")
    else:
        lines.append(f"- Provider mode: `{report.provider_mode or 'auto'}`")
        lines.append(f"- Model: `{report.model}`")
    lines.append(f"- Token ceiling: `{report.token_ceiling:,}`")
    lines.append(f"- Tokens used: `{report.total_input_tokens:,}` in + `{report.total_output_tokens:,}` out = `{report.total_input_tokens + report.total_output_tokens:,}` total")
    if report.aborted:
        lines.append(f"- **Aborted:** {report.abort_reason}")
    lines.append("")

    # Corpus stats.
    lines.append("## Corpus\n")
    c = report.corpus
    lines.append(f"- Events: **{c['event_count']}**")
    lines.append(f"- Sessions: **{c['session_count']}** — success={c['success_count']}, failure={c['failure_count']}, in-progress={c['in_progress_count']}")
    if c.get("project_counts"):
        proj = ", ".join(f"`{k}`×{v}" for k, v in sorted(c["project_counts"].items(), key=lambda x: -x[1]))
        lines.append(f"- Projects: {proj}")
    if c.get("event_type_counts"):
        et = ", ".join(f"`{k}`×{v}" for k, v in sorted(c["event_type_counts"].items(), key=lambda x: -x[1]))
        lines.append(f"- Event mix: {et}")
    lines.append("")

    # Provider-level token spend (schema v2). Mechanical rollup over
    # EventType.PROVIDER_CALL events. Quiet when the window has none —
    # pre-v2 logs don't carry these rows and we don't want to crowd the
    # report with an empty table.
    if report.provider_spend:
        lines.append("## Provider-level token spend\n")
        lines.append("_Per-call telemetry from `EventType.PROVIDER_CALL` (schema v2). Zero-token rows mean the SDK didn't surface a usage block (e.g. Cloudflare, HF endpoint, some Ollama builds) — not that the call was free._\n")
        lines.append("| provider | model | caller | calls | ok | rate_limit | other_fail | in | out | cache_rd | cache_wr | sessions | avg ms |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        tot_in = tot_out = tot_cr = tot_cc = tot_calls = tot_rl = 0
        for r in report.provider_spend:
            lines.append(
                f"| `{r.provider}` | `{r.model or '—'}` | `{r.caller or '—'}` | "
                f"{r.calls:,} | {r.ok:,} | {r.rate_limit:,} | {r.other_failures:,} | "
                f"{r.input_tokens:,} | {r.output_tokens:,} | "
                f"{r.cache_read_tokens:,} | {r.cache_creation_tokens:,} | "
                f"{r.sessions:,} | {r.latency_ms_avg:,} |"
            )
            tot_in += r.input_tokens
            tot_out += r.output_tokens
            tot_cr += r.cache_read_tokens
            tot_cc += r.cache_creation_tokens
            tot_calls += r.calls
            tot_rl += r.rate_limit
        lines.append(
            f"| **total** | | | **{tot_calls:,}** | | **{tot_rl:,}** | | "
            f"**{tot_in:,}** | **{tot_out:,}** | **{tot_cr:,}** | **{tot_cc:,}** | | |"
        )
        lines.append("")

    # Per-category token spend.
    lines.append("## Per-category token spend\n")
    lines.append("| category | input | output | total |")
    lines.append("|---|---:|---:|---:|")
    for cat in report.categories:
        lines.append(f"| {CATEGORY_TITLE[cat.name]} | {cat.input_tokens:,} | {cat.output_tokens:,} | {cat.input_tokens + cat.output_tokens:,} |")
    lines.append("")

    # Session index — lets reviewers jump from a candidate's session_ref to
    # concrete facts without drowning the report in per-event detail.
    lines.append("## Session index\n")
    lines.append("| session_id | project | outcome | attempts | cycles | errors | model |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    for s in summaries:
        outcome = "✓" if s.final_success is True else ("✗" if s.final_success is False else "…")
        lines.append(
            f"| `{s.session_id}` | `{s.project_slug or '—'}` | {outcome} | "
            f"{s.final_tester_attempts if s.final_tester_attempts is not None else '—'} | "
            f"{s.final_cycles if s.final_cycles is not None else '—'} | "
            f"{len(s.error_sigs)} | `{s.model or '—'}` |"
        )
    lines.append("")

    # Category sections.
    for cat in report.categories:
        lines.append(f"## {CATEGORY_TITLE[cat.name]}\n")
        caps = CATEGORY_CAPABILITIES.get(cat.name)
        meta_bits: List[str] = []
        if caps:
            meta_bits.append(f"Capabilities: {', '.join(f'`{c}`' for c in caps)}")
        if cat.served_by:
            meta_bits.append(f"served by: `{cat.served_by}`")
        if meta_bits:
            lines.append(f"_{' — '.join(meta_bits)}. Runtime selection is by health + latency today; capability hints are informational until `config/model_priority.yaml` grows a `capabilities:` schema._\n")
        if cat.error:
            lines.append(f"*[error] {cat.error}*\n")
        lines.append(cat.markdown.strip())
        lines.append("")

    # Footer.
    lines.append("---")
    lines.append(f"*Generated by `python -m src.learner.miner` at {report.generated_at}.*")
    return "\n".join(lines) + "\n"


def write_report(
    report: MinerReport,
    summaries: List[SessionSummary],
    report_root: Path = DEFAULT_REPORT_ROOT,
) -> Path:
    """Persist the report as `<root>/<YYYY-MM-DD-HH-MM>.md`."""
    report_root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M")
    path = report_root / f"{stem}.md"
    # If run twice in the same minute, keep both.
    n = 1
    while path.exists():
        n += 1
        path = report_root / f"{stem}-{n}.md"
    path.write_text(render_report(report, summaries), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_window(s: str) -> Tuple[str, timedelta]:
    """Parse a window CLI arg into its normalised string form AND the
    corresponding timedelta — returning both so the report can render
    the exact form the user typed ("7d", "24h", "90m") rather than a
    lossy rounded-days integer.
    """
    raw = s.strip().lower()
    m = re.fullmatch(r"(\d+)([dhm])", raw)
    if not m:
        raise argparse.ArgumentTypeError(f"window must look like '7d', '24h', or '90m'; got {s!r}")
    n = int(m.group(1))
    unit = m.group(2)
    if unit == "d":
        return (raw, timedelta(days=n))
    if unit == "h":
        return (raw, timedelta(hours=n))
    return (raw, timedelta(minutes=n))


def _load_env_if_available() -> None:
    """Load the foci repo's ``.env`` if python-dotenv is installed.

    The miner is a batch dev tool usually invoked outside the API
    process, where no one has already loaded ``.env`` — without this,
    ``OPENROUTER_API_KEY`` is unset even though the key sits at the
    repo root. We bound the search to the foci repo root (via
    ``_repo_root()``) so a stray miner invocation from an unrelated
    directory can't accidentally load somebody else's ``.env``.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    repo = _repo_root()
    if repo is None:
        return
    env = repo / ".env"
    if env.is_file():
        load_dotenv(env)


def main(argv: Optional[List[str]] = None) -> int:
    _load_env_if_available()
    p = argparse.ArgumentParser(
        prog="python -m src.learner.miner",
        description="Mine the observation log for candidate improvements (M1, read-only).",
    )
    p.add_argument("--window", type=_parse_window, default=(f"{DEFAULT_WINDOW_DAYS}d", timedelta(days=DEFAULT_WINDOW_DAYS)),
                   help="Time window — e.g. 7d, 24h, 90m (default: 7d).")
    p.add_argument("--project", default=None, help="Restrict to a single project slug.")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default: {DEFAULT_MODEL}).")
    p.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["runtime", "auto", "anthropic", "openrouter"],
                   help="LLM provider. 'runtime' (default) routes via src.runtime.llm_provider's health-aware pool. 'auto' prefers Anthropic key, falls through to OpenRouter. 'anthropic'/'openrouter' are hard overrides.")
    p.add_argument("--token-ceiling", type=int, default=DEFAULT_TOKEN_CEILING,
                   help=f"Total token ceiling across all categories (default: {DEFAULT_TOKEN_CEILING:,}).")
    p.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS,
                   help=f"Per-category output cap (default: {DEFAULT_MAX_OUTPUT_TOKENS:,}).")
    p.add_argument("--log-path", action="append", default=None,
                   help="Explicit observation log path or directory. Repeatable. Overrides auto-discovery.")
    p.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT,
                   help=f"Where to write the report (default: {DEFAULT_REPORT_ROOT}).")
    p.add_argument("--dry-run", action="store_true",
                   help="Skip LLM calls — write a mechanical-only report with zero token spend.")
    p.add_argument("--stdout", action="store_true",
                   help="Also print the report body to stdout.")
    args = p.parse_args(argv)

    window_str, window_delta = args.window
    if args.log_path:
        roots = [Path(p) for p in args.log_path]
    else:
        roots = _candidate_roots()
    files = _find_log_files(roots)
    since = datetime.now(timezone.utc) - window_delta
    events = load_events(files, since=since, project_slug=args.project)
    summaries = sessionize(events)

    print(f"[miner] roots={[str(r) for r in roots]}", file=sys.stderr)
    print(f"[miner] files={[str(f) for f in files]}", file=sys.stderr)
    print(f"[miner] events={len(events)} sessions={len(summaries)} since={since.isoformat()}", file=sys.stderr)

    report = run_miner(
        events,
        window=window_str,
        project_filter=args.project,
        model=args.model,
        provider=args.provider,
        token_ceiling=args.token_ceiling,
        max_output_tokens=args.max_output_tokens,
        dry_run=args.dry_run,
    )
    path = write_report(report, summaries, report_root=args.report_root)
    print(f"[miner] wrote {path}", file=sys.stderr)
    print(str(path))
    if args.stdout:
        print("---")
        print(render_report(report, summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
