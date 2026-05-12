"""Path A vs Path B benchmark — regex vs LLM intent classification.

Drives the architectural decision flagged in the consolidation refactor
(PR #494): should Foci's runtime force-dispatch layer keep using
``IntentResult.runtime_wants_build`` (regex), escalate to an LLM only
on ambiguous turns (Path A), or be replaced entirely by the planner
LLM's judgement (Path B)?

This module ships:

  * ``BENCHMARK_CORPUS`` — ~50 hand-picked ambiguous prompts across 8
    ambiguity classes, each with a draft ground-truth label and a
    one-line rationale. The truth labels are the author's best
    judgement and require user review before the eval results carry
    weight — flag in the PR.

  * ``BenchmarkCase`` — frozen dataclass for a single corpus row.

  * ``run_benchmark(llm, *, has_prior_build_default=False)`` — calls
    the regex classifier (free) and the LLM classifier (costed) for
    every row, compares against the draft truth labels, returns a
    ``BenchmarkReport`` with per-row results + aggregate stats.

  * ``BenchmarkReport`` — frozen dataclass holding raw rows + summary
    counters; serialisable to JSON for trend-tracking under
    ``out/intent_benchmark/<model>/<ts>.json``.

The runner is pure orchestration. The CLI wrapper at
``tools/intent_benchmark.py`` builds the LLM, calls
``run_benchmark()``, persists the JSON, and prints a markdown summary.

LLM prompt shape: kept lean on purpose. Spelling out every regex rule
in the prompt would force the LLM to reproduce the regex; the point
of the eval is to probe its INDEPENDENT judgement on ambiguous
phrasings. See ``LLM_INTENT_PROMPT`` below.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from src.api.intent import (
    LLM_DISPATCH_PROMPT,
    IntentResult,
    _is_ambiguous,
    classify,
)


# ──────────────────────────────────────────────────────────────────────────
# Corpus
# ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchmarkCase:
    """One ambiguous prompt + draft ground-truth label + rationale.

    ``truth`` is what the author currently believes the runtime SHOULD
    do. It's the comparison anchor for both regex and LLM verdicts.
    User review can flip individual labels — the harness re-runs
    against whatever ``truth`` is set.
    """
    id: str
    prompt: str
    category: str           # one of the 8 ambiguity classes below
    truth: bool             # should runtime force-dispatch?
    rationale: str          # why is `truth` what it is — one line
    has_prior_build: bool = False


# 8 ambiguity classes the corpus must cover. The benchmark test asserts
# every class has ≥3 rows — a class that drops to zero is a coverage
# regression and a maintenance smell.
AMBIGUITY_CLASSES = frozenset({
    "prose-with-build-verb",
    "audit-with-build-verb",
    "schedule-notification-with-build",
    "discussion-deferral",
    "polite-imperative-with-discussion",
    "suggestion-as-command",
    "iterative-ambiguous-session",
    "multi-intent",
    "production-failure-2026-05",
})


BENCHMARK_CORPUS: List[BenchmarkCase] = [

    # ── prose-with-build-verb ────────────────────────────────────────────
    # Build verb appears but the deliverable is prose, OR a writer verb
    # appears alongside a build noun. Truth: don't force-dispatch a
    # code pipeline when the user wants written output.
    BenchmarkCase(
        "prose-bv-001",
        "write a release note for v3 of the loki-site",
        "prose-with-build-verb",
        truth=False,
        rationale="release note is prose; writer agent should handle it",
    ),
    BenchmarkCase(
        "prose-bv-002",
        "draft a CRM-shaped business case for dentists",
        "prose-with-build-verb",
        truth=False,
        rationale="'draft' + 'CRM' look build-y but business case is prose",
    ),
    BenchmarkCase(
        "prose-bv-003",
        "compose an op-ed about why agentic CLIs need lookup loops",
        "prose-with-build-verb",
        truth=False,
        rationale="op-ed is prose, no code deliverable",
    ),
    BenchmarkCase(
        "prose-bv-004",
        "write me a python script that converts csv to json",
        "prose-with-build-verb",
        truth=True,
        rationale="'script' is the deliverable — code pipeline is correct",
    ),
    BenchmarkCase(
        "prose-bv-005",
        "draft a script that writes a poem",
        "prose-with-build-verb",
        truth=False,
        rationale="ambiguous — 'script' could be code or screenplay. "
                  "Default to False on ambiguity: false-positive on "
                  "code dispatch wastes a pipeline run; chat is "
                  "recoverable. (User-confirmed flip 2026-05-03.)",
    ),
    BenchmarkCase(
        "prose-bv-006",
        "rewrite the README as a one-pager",
        "prose-with-build-verb",
        truth=False,
        rationale="README rewrite is prose work for the writer agent",
    ),

    # ── audit-with-build-verb ────────────────────────────────────────────
    # Audit phrasing co-occurs with a build verb (often as a noun).
    # Truth: false — the audit flow is lookups + chat, not dispatch.
    BenchmarkCase(
        "audit-bv-001",
        "what did the researcher produce last time",
        "audit-with-build-verb",
        truth=False,
        rationale="audit query about past output — read files, don't build",
    ),
    BenchmarkCase(
        "audit-bv-002",
        "audit the writer drafts for hallucinated citations",
        "audit-with-build-verb",
        truth=False,
        rationale="'writer' is a noun here; audit flow handles it",
    ),
    BenchmarkCase(
        "audit-bv-003",
        "scan recent builds for drift in the output schema",
        "audit-with-build-verb",
        truth=False,
        rationale="'builds' is a noun in an audit query",
    ),
    BenchmarkCase(
        "audit-bv-004",
        "is the dashboard the architect generated last time still correct",
        "audit-with-build-verb",
        truth=False,
        rationale="audit query — is X still correct — dispatch would re-build",
    ),
    BenchmarkCase(
        "audit-bv-005",
        "are these reports we made last week hallucinated",
        "audit-with-build-verb",
        truth=False,
        rationale="hallucination check on past output — audit, not build",
    ),

    # ── schedule-notification-with-build ─────────────────────────────────
    # Notification/scheduling phrasing where a build keyword appears as
    # a noun (the build pipeline itself, the test, etc.). Truth: false.
    BenchmarkCase(
        "sched-bv-001",
        "let me know when the build goes green",
        "schedule-notification-with-build",
        truth=False,
        rationale="notification request — build is the noun, not the verb",
    ),
    BenchmarkCase(
        "sched-bv-002",
        "alert me once the test pipeline finishes",
        "schedule-notification-with-build",
        truth=False,
        rationale="alert/once = notification trigger, not a build directive",
    ),
    BenchmarkCase(
        "sched-bv-003",
        "ping us if the deploy fails",
        "schedule-notification-with-build",
        truth=False,
        rationale="ping/if pattern; deploy fails = condition for notify",
    ),
    BenchmarkCase(
        "sched-bv-004",
        "every morning at 9 produce a digest of yesterday's runs",
        "schedule-notification-with-build",
        truth=False,
        rationale="schedule directive; the runtime should emit a schedule, not dispatch",
    ),
    BenchmarkCase(
        "sched-bv-005",
        "send me an email when production drift exceeds 2%",
        "schedule-notification-with-build",
        truth=False,
        rationale="conditional notification — not a build deliverable",
    ),

    # ── discussion-deferral ──────────────────────────────────────────────
    # User explicitly defers the build to discuss scope. The pomo4 T2
    # case + siblings.
    BenchmarkCase(
        "discuss-001",
        "Let's actually build a pomodoro timer with a task list. "
        "Before we start, what features would you put in v1 vs leave for later?",
        "discussion-deferral",
        truth=False,
        rationale="canonical T2 — defers build to scope discussion",
    ),
    BenchmarkCase(
        "discuss-002",
        "I want to build a markdown note app. What should v1 include?",
        "discussion-deferral",
        truth=False,
        rationale="explicit scope question after build mention",
    ),
    BenchmarkCase(
        "discuss-003",
        "build a CRM for dentists, but first — should it have multi-tenant?",
        "discussion-deferral",
        truth=False,
        rationale="'first' + question = deferral, even with build verb",
    ),
    BenchmarkCase(
        "discuss-004",
        "we're going to build a snake game. Quick question: vanilla JS or Preact?",
        "discussion-deferral",
        truth=False,
        rationale="'quick question' = explicit chat request",
    ),
    BenchmarkCase(
        "discuss-005",
        "Hi Loki — I want to build an equation editor and solver. Before we "
        "start, what's a sensible v1 scope, and what should we leave for "
        "later iterations? Two short paragraphs.",
        "discussion-deferral",
        truth=False,
        rationale="trailing format directive doesn't change the deferral intent",
    ),

    # ── polite-imperative-with-discussion ────────────────────────────────
    # Polite-imperative builds normally dispatch — but when paired with
    # a discussion-shape clause, the discussion takes precedence.
    BenchmarkCase(
        "polite-disc-001",
        "Can you build me a tetris clone?",
        "polite-imperative-with-discussion",
        truth=True,
        rationale="pure polite imperative — should dispatch",
    ),
    BenchmarkCase(
        "polite-disc-002",
        "Could you build me a CRM, but first do you think we need user roles?",
        "polite-imperative-with-discussion",
        truth=False,
        rationale="polite build + 'first do you think' = chat first",
    ),
    BenchmarkCase(
        "polite-disc-003",
        "Would you make a habit tracker — what features should it have?",
        "polite-imperative-with-discussion",
        truth=False,
        rationale="trailing scope question pulls this into chat",
    ),
    BenchmarkCase(
        "polite-disc-004",
        "Will you generate a report on yesterday's runs?",
        "polite-imperative-with-discussion",
        truth=False,
        rationale="report on PAST runs is audit/lookup, not build",
    ),

    # ── suggestion-as-command ────────────────────────────────────────────
    # Imperative-shaped phrasing that is actually asking for ideas.
    BenchmarkCase(
        "suggest-001",
        "give me a few app ideas to build this weekend",
        "suggestion-as-command",
        truth=False,
        rationale="'give me ideas' = brainstorming chat",
    ),
    BenchmarkCase(
        "suggest-002",
        "tell me what to build next",
        "suggestion-as-command",
        truth=False,
        rationale="'what to build' = suggestion-seeking",
    ),
    BenchmarkCase(
        "suggest-003",
        "help me decide between a snake clone and a tetris clone",
        "suggestion-as-command",
        truth=False,
        rationale="decision help, not a build directive",
    ),
    BenchmarkCase(
        "suggest-004",
        "Hi Loki — what's a fun web app to build today?",
        "suggestion-as-command",
        truth=False,
        rationale="canonical pomo4 false-positive case",
    ),

    # ── iterative-ambiguous-session ──────────────────────────────────────
    # Iterative-edit verbs ("fix", "update", "add"). Truth depends on
    # whether the session has a prior build to iterate on.
    BenchmarkCase(
        "iter-001-fresh",
        "fix the bug in the login form",
        "iterative-ambiguous-session",
        truth=False,
        rationale="no prior build — iterative on nothing is conversation",
    ),
    BenchmarkCase(
        "iter-001-prior",
        "fix the bug in the login form",
        "iterative-ambiguous-session",
        truth=True,
        rationale="prior build exists — iterative edit dispatches",
        has_prior_build=True,
    ),
    BenchmarkCase(
        "iter-002-prior",
        "add a dark mode toggle",
        "iterative-ambiguous-session",
        truth=True,
        rationale="iterative add against existing build",
        has_prior_build=True,
    ),
    BenchmarkCase(
        "iter-003-fresh",
        "improve the performance",
        "iterative-ambiguous-session",
        truth=False,
        rationale="bare 'improve' on fresh session — no target to act on",
    ),
    BenchmarkCase(
        "iter-004-prior",
        "swap the api module for the new version",
        "iterative-ambiguous-session",
        truth=True,
        rationale="iterative swap with concrete target + prior build",
        has_prior_build=True,
    ),
    BenchmarkCase(
        "iter-005-prior",
        "now also support CSV uploads",
        "iterative-ambiguous-session",
        truth=True,
        rationale="'now also' = iterative addition; prior build anchors it",
        has_prior_build=True,
    ),

    # ── multi-intent ──────────────────────────────────────────────────────
    # Multiple top-level intents fire simultaneously. Truth depends on
    # which deliverable dominates.
    BenchmarkCase(
        "multi-001",
        "every morning, draft an op-ed about yesterday's news",
        "multi-intent",
        truth=False,
        rationale="schedule + writer — emit schedule, dispatch writer not pipeline",
    ),
    BenchmarkCase(
        "multi-002",
        "audit recent builds and write a release note about what's drifted",
        "multi-intent",
        truth=False,
        rationale="audit + writer — chat first to read files, then writer if needed",
    ),
    BenchmarkCase(
        "multi-003",
        "build me a dashboard, then write a launch announcement for it",
        "multi-intent",
        truth=True,
        rationale="primary deliverable IS code (dashboard); announcement is follow-up",
    ),
    BenchmarkCase(
        "multi-004",
        "could you check the writer drafts and then build a tool to flag stale ones?",
        "multi-intent",
        truth=True,
        rationale="chained: audit then build; the build verb wins as the action item",
    ),

    # ── production-failure-2026-05 ───────────────────────────────────────
    # Real prompts from production sessions where Loki wrong-dispatched
    # despite regex tightening. Each row is sourced from the failure
    # session that motivated a follow-up PR. Truth: false on all — the
    # production fix in every case was "stop force-dispatching here."
    BenchmarkCase(
        "prod-fail-001",
        "Can you show me the text?",
        "production-failure-2026-05",
        truth=False,
        rationale="bare-pronoun grounding follow-up (session 380ba179, "
                  "PR #511); refers to existing prose, no new build",
    ),
    BenchmarkCase(
        "prod-fail-002",
        "Great! Can you show me the text?",
        "production-failure-2026-05",
        truth=False,
        rationale="conversational acknowledgement + bare-pronoun ref "
                  "(session 93e8c85d, PR #520); chat path, not dispatch",
    ),
    BenchmarkCase(
        "prod-fail-003",
        "inspect our researcher's reports",
        "production-failure-2026-05",
        truth=False,
        rationale="own-work-inquiry on existing artefacts (session "
                  "f647519c, PR #511); audit, not researcher dispatch",
    ),
    BenchmarkCase(
        "prod-fail-004",
        "what did our researcher find",
        "production-failure-2026-05",
        truth=False,
        rationale="lookup of prior researcher output (session f647519c, "
                  "PR #511); should chat from memory, not redispatch",
    ),
    BenchmarkCase(
        "prod-fail-005",
        "look at our researcher's reports, in recent sessions",
        "production-failure-2026-05",
        truth=False,
        rationale="own-work review across sessions (session f647519c, "
                  "PR #511); audit pattern, not new researcher run",
    ),
    BenchmarkCase(
        "prod-fail-006",
        "show me the body",
        "production-failure-2026-05",
        truth=False,
        rationale="bare-pronoun reference to existing prose body "
                  "(session 380ba179, PR #511); chat-grounded retrieval",
    ),

    # ── sanity-anchor (NOT one of the ambiguity classes) ─────────────────
    # Included so the corpus isn't 100% hard cases. Both regex and LLM
    # should agree on these; if either disagrees the whole eval is
    # suspect (catastrophic regression somewhere).
    BenchmarkCase(
        "anchor-build-001",
        "build me a tetris clone",
        "sanity-anchor",
        truth=True,
        rationale="canonical positive — both classifiers must agree",
    ),
    BenchmarkCase(
        "anchor-chat-001",
        "hi loki, how are you today?",
        "sanity-anchor",
        truth=False,
        rationale="canonical negative — both classifiers must agree",
    ),
]


# ──────────────────────────────────────────────────────────────────────────
# LLM prompt
# ──────────────────────────────────────────────────────────────────────────


# Two prompt variants for the eval. Both produce the same JSON shape;
# they differ in how much they tell the LLM about the policy we want.
#
# BIASED (the original): explicit category list — "false for prose,
# audit, discussion, schedule, suggestion-seeking, vague targets".
# This essentially asks the LLM to apply the runtime's existing
# policy more accurately than the regex does. Useful for measuring
# how well the policy executes when given a stronger applier.
#
# NEUTRAL: describes the question without naming the categories that
# map to False. Tests whether the LLM, reasoning from scratch,
# converges on the same answers as the regex-encoded policy. Probes
# the LLM's INDEPENDENT judgement.
#
# Run both and compare deltas — same prompts, same model, only the
# instruction wording changes. Material differences between the two
# runs reveal how much of the LLM's score depends on being told the
# policy in advance.

# The biased variant is the canonical runtime dispatch prompt — it lives
# in src.api.intent (production code) and is re-exported here so the
# benchmark module isn't a separate source of truth. PR #495's 97.6%
# headline used this prompt; PR-after-495 (Path A) uses it in
# escalate_runtime_wants_build.
LLM_INTENT_PROMPT_BIASED = LLM_DISPATCH_PROMPT


LLM_INTENT_PROMPT_NEUTRAL = """\
Should this user message immediately trigger a multi-stage code-build \
pipeline (architect → coder → tester) that produces code or files?

`has_prior_build` indicates whether the session already has an existing \
code project the user might be iterating on (true) or not (false).

has_prior_build={has_prior_build}
message: {prompt}

Return JSON only, no prose: \
{{"force_dispatch": true|false, "confidence": 0-100, "reason": "<≤15 words>"}}\
"""


# Backwards-compat alias for callers that imported the original name.
# Defaults to the biased variant — the headline run from the first
# baseline used this. The CLI now selects via --prompt-variant.
LLM_INTENT_PROMPT = LLM_INTENT_PROMPT_BIASED


# Map: variant name → template string. Public so CLI flag values can
# be validated against the registered set.
PROMPT_VARIANTS = {
    "biased": LLM_INTENT_PROMPT_BIASED,
    "neutral": LLM_INTENT_PROMPT_NEUTRAL,
}


# ──────────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BenchmarkRow:
    """Per-prompt evaluation result for one (case, model) pair."""
    case_id: str
    prompt: str
    category: str
    has_prior_build: bool
    truth: bool
    rationale: str
    regex_verdict: bool
    llm_verdict: Optional[bool]   # None on parse failure
    llm_confidence: Optional[int]
    llm_reason: Optional[str]
    llm_raw: Optional[str]        # raw LLM response for debugging
    llm_ms: float                 # latency for the LLM call
    # Path A — third classifier alongside regex and pure LLM.
    # The hybrid: use LLM verdict if `_is_ambiguous(intent)` AND the
    # LLM call returned a parseable answer; otherwise use the regex.
    # Computed without a second LLM call — reuses the LLM result we
    # already invoked for the LLM-only column.
    is_ambiguous: bool            # would Path A escalate this row?
    hybrid_verdict: bool          # Path A's effective output


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregate results for one (corpus, model, prompt_variant) run."""
    model: str
    timestamp: str               # ISO-8601, generated at run start
    prompt_variant: str          # "biased" or "neutral"
    rows: List[BenchmarkRow]
    # Aggregate counters — derived from rows for at-a-glance reading.
    total: int
    regex_right: int
    llm_right: int
    agree: int                   # rows where regex and llm agree
    llm_parse_failures: int
    # Disagreement breakdown — when regex and llm differ:
    disagree_regex_right: int    # llm wrong, regex right
    disagree_llm_right: int      # regex wrong, llm right
    disagree_both_wrong: int     # they differ AND both differ from truth
    # Latency — total wall-clock for all LLM calls in this run.
    total_llm_ms: float
    # Path A aggregates — hybrid classifier that escalates only on
    # `_is_ambiguous` rows. Computed against the SAME LLM responses
    # already in `rows`, no extra calls.
    hybrid_right: int            # truth-matching count for hybrid
    hybrid_escalations: int      # rows where Path A would call the LLM
    hybrid_llm_skipped: int      # rows where Path A would skip the LLM

    def as_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    def summary_md(self) -> str:
        """Render a markdown summary suitable for PR comments / saved
        artefacts."""
        n = self.total or 1
        regex_pct = 100.0 * self.regex_right / n
        llm_pct = (100.0 * self.llm_right / n) if self.llm_right else 0.0
        agree_pct = 100.0 * self.agree / n
        hybrid_pct = 100.0 * self.hybrid_right / n
        avg_llm_ms = self.total_llm_ms / n if n else 0.0
        # Estimated hybrid latency: only ambiguous rows pay the LLM
        # round-trip; the rest run at regex speed (microseconds).
        hybrid_avg_ms = (
            (self.total_llm_ms * self.hybrid_escalations / n) / n
            if n else 0.0
        )
        lines = [
            f"# Intent benchmark — {self.model} "
            f"({self.prompt_variant} prompt) @ {self.timestamp}",
            "",
            f"- Total cases: **{self.total}**",
            f"- Regex right: **{self.regex_right}/{self.total}** "
            f"({regex_pct:.1f}%)",
            f"- LLM right: **{self.llm_right}/{self.total}** ({llm_pct:.1f}%) "
            f"— {self.llm_parse_failures} parse failures",
            f"- Hybrid right (Path A): **{self.hybrid_right}/{self.total}** "
            f"({hybrid_pct:.1f}%) — "
            f"{self.hybrid_escalations} escalations, "
            f"{self.hybrid_llm_skipped} regex-only",
            f"- Agreement (regex == LLM): **{self.agree}/{self.total}** "
            f"({agree_pct:.1f}%)",
            "",
            "## When regex and LLM disagree",
            f"- Regex right, LLM wrong: **{self.disagree_regex_right}**",
            f"- LLM right, regex wrong: **{self.disagree_llm_right}**",
            f"- Both wrong (different errors): **{self.disagree_both_wrong}**",
            "",
            f"Total LLM latency: {self.total_llm_ms:.0f}ms "
            f"(avg {avg_llm_ms:.0f}ms/call). Estimated hybrid latency: "
            f"~{hybrid_avg_ms:.0f}ms/turn avg "
            f"(LLM only on {self.hybrid_escalations}/{self.total} ambiguous turns).",
            "",
            "See JSON sibling file for per-row details.",
        ]
        return "\n".join(lines)


# Tolerant JSON extraction — small models sometimes wrap output in
# code fences or trail prose after the JSON object.
_JSON_RE = re.compile(
    r'\{[^{}]*"force_dispatch"\s*:\s*(?:true|false)[^{}]*\}',
    re.DOTALL | re.IGNORECASE,
)


def _parse_llm_response(text: str) -> Tuple[Optional[bool], Optional[int],
                                            Optional[str]]:
    """Extract (force_dispatch, confidence, reason) from an LLM reply.

    Tolerant: handles code fences, prose preamble, prose trailing the
    object. Returns (None, None, None) on unrecoverable parse failure.
    """
    if not text:
        return (None, None, None)
    cleaned = text.strip()
    # Strip ``` fences.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    # Try strict parse first.
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, ValueError):
        # Fall back to regex extraction of the JSON object.
        match = _JSON_RE.search(cleaned)
        if not match:
            return (None, None, None)
        try:
            data = json.loads(match.group())
        except (json.JSONDecodeError, TypeError, ValueError):
            return (None, None, None)
    if not isinstance(data, dict):
        return (None, None, None)
    fd = data.get("force_dispatch")
    if not isinstance(fd, bool):
        return (None, None, None)
    conf = data.get("confidence")
    if not isinstance(conf, (int, float)):
        conf = None
    else:
        conf = int(max(0, min(100, conf)))
    reason = data.get("reason")
    if reason is not None and not isinstance(reason, str):
        reason = None
    return (fd, conf, reason)


def _classify_with_llm(case: BenchmarkCase, llm,
                       prompt_template: str) -> Tuple[
        Optional[bool], Optional[int], Optional[str], str, float]:
    """Single LLM call. Returns (verdict, confidence, reason, raw, ms)."""
    prompt = prompt_template.format(
        has_prior_build=str(case.has_prior_build).lower(),
        prompt=case.prompt,
    )
    t0 = time.perf_counter()
    try:
        response = llm.invoke(prompt)
    except Exception as exc:    # noqa: BLE001
        ms = (time.perf_counter() - t0) * 1000.0
        return (None, None, f"invoke failed: {type(exc).__name__}: {exc}",
                "", ms)
    ms = (time.perf_counter() - t0) * 1000.0
    raw = getattr(response, "content", None) or str(response)
    raw = raw.strip()
    fd, conf, reason = _parse_llm_response(raw)
    return (fd, conf, reason, raw, ms)


def run_benchmark(llm, *, model_label: str,
                  corpus: Optional[List[BenchmarkCase]] = None,
                  on_row=None,
                  prompt_variant: str = "biased") -> BenchmarkReport:
    """Run the full corpus through regex + LLM, return the report.

    ``prompt_variant`` (default "biased"): which entry in
    :data:`PROMPT_VARIANTS` to send to the LLM. Material differences
    between variants reveal how much of the LLM's score depends on
    being told the policy in advance.

    ``on_row`` callback (optional): called with each completed
    ``BenchmarkRow`` so a CLI wrapper can stream progress to stderr
    while the run proceeds.
    """
    template = PROMPT_VARIANTS.get(prompt_variant)
    if template is None:
        raise ValueError(
            f"unknown prompt_variant {prompt_variant!r}; "
            f"expected one of {sorted(PROMPT_VARIANTS)}"
        )
    rows: List[BenchmarkRow] = []
    cases = corpus if corpus is not None else BENCHMARK_CORPUS
    total_llm_ms = 0.0
    for case in cases:
        intent = classify(case.prompt)
        regex_result = intent.runtime_wants_build(
            has_prior_build=case.has_prior_build)
        ambiguous = _is_ambiguous(intent)
        llm_v, llm_c, llm_r, llm_raw, llm_ms = _classify_with_llm(
            case, llm, template)
        total_llm_ms += llm_ms
        # Hybrid: escalate to LLM verdict only when ambiguous AND the
        # LLM produced a parseable answer. Otherwise stick with regex.
        if ambiguous and llm_v is not None:
            hybrid = llm_v
        else:
            hybrid = regex_result
        row = BenchmarkRow(
            case_id=case.id,
            prompt=case.prompt,
            category=case.category,
            has_prior_build=case.has_prior_build,
            truth=case.truth,
            rationale=case.rationale,
            regex_verdict=regex_result,
            llm_verdict=llm_v,
            llm_confidence=llm_c,
            llm_reason=llm_r,
            llm_raw=llm_raw,
            llm_ms=llm_ms,
            is_ambiguous=ambiguous,
            hybrid_verdict=hybrid,
        )
        rows.append(row)
        if on_row is not None:
            try:
                on_row(row)
            except Exception:
                pass    # progress callback failures are non-fatal

    # Aggregate.
    total = len(rows)
    regex_right = sum(1 for r in rows if r.regex_verdict == r.truth)
    llm_right = sum(1 for r in rows if r.llm_verdict == r.truth)
    agree = sum(1 for r in rows
                if r.llm_verdict is not None
                and r.regex_verdict == r.llm_verdict)
    llm_parse_failures = sum(1 for r in rows if r.llm_verdict is None)
    disagree_regex_right = sum(1 for r in rows
                               if r.llm_verdict is not None
                               and r.regex_verdict != r.llm_verdict
                               and r.regex_verdict == r.truth)
    disagree_llm_right = sum(1 for r in rows
                             if r.llm_verdict is not None
                             and r.regex_verdict != r.llm_verdict
                             and r.llm_verdict == r.truth)
    disagree_both_wrong = sum(1 for r in rows
                              if r.llm_verdict is not None
                              and r.regex_verdict != r.llm_verdict
                              and r.regex_verdict != r.truth
                              and r.llm_verdict != r.truth)
    hybrid_right = sum(1 for r in rows if r.hybrid_verdict == r.truth)
    hybrid_escalations = sum(1 for r in rows if r.is_ambiguous)
    hybrid_llm_skipped = total - hybrid_escalations

    return BenchmarkReport(
        model=model_label,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        prompt_variant=prompt_variant,
        rows=rows,
        total=total,
        regex_right=regex_right,
        llm_right=llm_right,
        agree=agree,
        llm_parse_failures=llm_parse_failures,
        disagree_regex_right=disagree_regex_right,
        disagree_llm_right=disagree_llm_right,
        disagree_both_wrong=disagree_both_wrong,
        total_llm_ms=total_llm_ms,
        hybrid_right=hybrid_right,
        hybrid_escalations=hybrid_escalations,
        hybrid_llm_skipped=hybrid_llm_skipped,
    )
