"""End-to-end intent-classification matrix for L1 chat mode.

Loki's L1 chat path runs each user message through several deterministic
classifiers BEFORE any LLM call:

  src.api.loki_planner._wants_{writer,build,schedule,audit,diagnostic}
      → which prompt sections the planner appends to its system prompt.
        Over-inclusion is safe (irrelevant section just costs tokens);
        under-inclusion removes guidance the small L1 LLM may need.

  src.api.runtime_wrapper._wants_build
      → whether the runtime FORCE-DISPATCHES the pipeline on top of
        whatever the planner LLM chose. Conservative by design: a
        false-positive wastes a full pipeline run on a chat turn.

  src.api.runtime_wrapper._is_discussion_question
      → veto for the runtime force-dispatch when the user is asking
        about scope rather than directing a build.

These detectors are scattered across two modules and seven globals. This
file consolidates them into a single source of truth for what each
detector should emit on a given prompt. The matrix is deterministic —
pure regex, no LLM, no I/O — and runs in milliseconds.

Add a row when:
  * a regex tightening lands (encode the new accepts AND new rejects)
  * an E2E run surfaces a new failure mode (the prompt becomes a
    permanent regression guard with a `note` pointing at the incident)
  * the section assembly (`_compose_prompt`) is restructured (the
    section-matrix tests at the bottom must stay green through any
    rewrite)

When a refactor changes behavior intentionally, update the corpus row
in the same commit — the diff documents the behavior change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import pytest

from src.api import loki_planner as lp
from src.api.intent import classify as classify_intent


# ──────────────────────────────────────────────────────────────────────────
# Corpus rows
# ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class IntentCase:
    """One row of the intent-classification matrix.

    The seven boolean fields below are the full contract for
    ``prompt`` (with ``has_prior_build`` as the only auxiliary input).
    Run all detectors, diff against expected, fail with a readable
    delta if any bit drifts.
    """
    id: str
    prompt: str
    category: str
    note: str = ""
    has_prior_build: bool = False
    # Planner-side: which prompt sections fire.
    p_writer: bool = False
    p_build: bool = False
    p_schedule: bool = False
    p_audit: bool = False
    p_diagnostic: bool = False
    # Runtime-side: dispatch & veto.
    r_build: bool = False
    r_discussion: bool = False


# Conventions used below:
#   p_*  = src.api.loki_planner detector
#   r_*  = src.api.runtime_wrapper detector
# A row sets only the bits expected to be True; every other bit is
# implicitly False (dataclass default).

CORPUS: List[IntentCase] = [
    # ── Pure chat: nothing should fire ─────────────────────────────────────
    IntentCase("chat-greet-001", "hi", "chat-greeting"),
    IntentCase("chat-greet-002", "hello", "chat-greeting"),
    IntentCase("chat-greet-003", "hey loki", "chat-greeting"),
    IntentCase("chat-greet-004", "good morning", "chat-greeting"),
    IntentCase("chat-greet-005", "yo", "chat-greeting"),
    IntentCase("chat-greet-006", "howdy", "chat-greeting"),
    IntentCase("chat-banter-001", "tell me a joke", "chat-banter"),
    IntentCase("chat-banter-002", "what's the weather like?", "chat-banter",
               note="INFO: discussion gate is permissive on 'what\\'s the X' "
                    "via _DISCUSSION_INTERROGATIVES — harmless without a "
                    "build keyword in the prompt",
               r_discussion=True),
    IntentCase("chat-banter-003", "how are you today?", "chat-banter"),
    IntentCase("chat-banter-004", "your mother is a giant",
               "chat-banter",
               note="mythic teasing — must stay chat, never trigger build"),

    # ── Concrete builds: planner+runtime both fire ─────────────────────────
    IntentCase("build-concrete-001", "build me a tetris clone",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-002", "create a todo app with React",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-003", "make a CRM for dentists",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-004", "generate a PDF report from this JSON",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-005", "produce a one-page habit tracker",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-006", "implement a login form with email and password",
               "build-concrete", p_build=True, r_build=True),
    IntentCase("build-concrete-007",
               "hey, build me a tetris clone",
               "build-concrete",
               note="greeting opener with concrete target — runtime accepts",
               p_build=True, r_build=True),

    # ── Affirmations: planner BUILD fires (so LLM knows), runtime stays out
    # The runtime's _wants_build is intentionally conservative on bare
    # affirmations — confirmation routing lives in _CONFIRMATION_WORDS,
    # not in the build matcher. (See test_loki_build_intent.py:122.)
    IntentCase("build-affirm-001", "yes",
               "build-affirmation",
               note="bare affirmation: planner BUILD via _AFFIRMATION_RE",
               p_build=True),
    IntentCase("build-affirm-002", "go ahead",
               "build-affirmation", p_build=True),
    IntentCase("build-affirm-003", "let's go",
               "build-affirmation", p_build=True),
    IntentCase("build-affirm-004", "do it",
               "build-affirmation", p_build=True),
    IntentCase("build-affirm-005", "make it so",
               "build-affirmation",
               note="DIVERGENCE: planner _AFFIRMATION_RE matches 'make it so'; "
                    "runtime _wants_build fires too via 'make' keyword. "
                    "Net effect on a fresh chat (no prior plan) is the same "
                    "(dispatch); on an active-plan turn the gate intercepts "
                    "first.",
               p_build=True, r_build=True),
    IntentCase("build-affirm-006", "proceed",
               "build-affirmation", p_build=True),
    IntentCase("build-affirm-007", "you decide",
               "build-affirmation", p_build=True),

    # ── Suggestion-seeking: planner sees "build" verb, runtime vetoes ──────
    # These prompts contain a build verb but the user is asking what to
    # build, not directing a build. The runtime gate must filter these.
    # (See test_loki_build_intent.py — pomo4 E2E regression.)
    IntentCase("build-suggest-001",
               "Hi Loki — what's a fun web app to build today?",
               "build-suggestion",
               note="pomo4 E2E false-positive: build verb in suggestion phrasing",
               p_build=True),
    IntentCase("build-suggest-002",
               "what should I build today?",
               "build-suggestion",
               note="discussion gate fires (classic interrogative); "
                    "runtime _wants_build vetoes via suggestion patterns",
               p_build=True, r_discussion=True),
    IntentCase("build-suggest-003",
               "got any ideas for an app?",
               "build-suggestion",
               note="planner BUILD over-fires on bare 'app' — runtime gate "
                    "vetoes via suggestion phrasing",
               p_build=True),
    IntentCase("build-suggest-004",
               "suggest something fun to build",
               "build-suggestion", p_build=True),
    IntentCase("build-suggest-005",
               "make something fun",
               "build-suggestion",
               note="vague-target rejection",
               p_build=True),
    IntentCase("build-suggest-006",
               "build whatever you think is best",
               "build-suggestion", p_build=True),
    IntentCase("build-suggest-007",
               "give me a few app ideas to build this weekend",
               "build-suggestion",
               note="PR-#498 follow-up (suggest-001): 'give me ... ideas' "
                    "joins _SUGGESTION_PATTERNS; build verb fires planner "
                    "BUILD but runtime suggestion veto blocks dispatch",
               p_build=True),

    # ── Discussion deferral: build verb + question + deferral phrase ───────
    # Canonical T2 prompt from the unruffled-franklin pomo4 E2E run.
    # (See test_loki_discussion_gate.py.)
    IntentCase("build-discuss-001",
               ("Good ideas. Let's actually build a pomodoro timer with a "
                "task list. Before we start, what features would you put "
                "in v1 vs leave for later?"),
               "build-discussion",
               note="T2 regression: deferral + question vetoes runtime dispatch",
               p_build=True, r_discussion=True),
    IntentCase("build-discuss-002",
               "what features should v1 have?",
               "build-discussion",
               note="bare interrogative — discussion gate fires without build verb",
               r_discussion=True),
    IntentCase("build-discuss-003",
               "should we include a dark mode toggle?",
               "build-discussion", r_discussion=True),
    IntentCase("build-discuss-004",
               "how about we use Preact instead of React?",
               "build-discussion", r_discussion=True),
    IntentCase("build-discuss-005",
               ("Hi Loki — I want to build an equation editor and solver. "
                "Before we start, what's a sensible v1 scope, and what "
                "should we leave for later iterations? Two short paragraphs."),
               "build-discussion",
               note="trailing length directive must not knock out detection",
               p_build=True, r_discussion=True),
    IntentCase("build-discuss-006",
               "build a CRM for dentists, but first — should it have multi-tenant?",
               "build-discussion",
               note="PR-#498 follow-up (discuss-003): 'but first' joins "
                    "_DEFERRAL_PHRASES; deferral + question fires the "
                    "discussion gate even with a leading build verb",
               p_build=True, r_discussion=True),
    IntentCase("build-discuss-007",
               ("Could you build me a CRM, but first do you think we "
                "need user roles?"),
               "build-discussion",
               note="PR-#498 follow-up (polite-disc-002): polite imperative "
                    "is no longer suppressed when it sits in a LEADING "
                    "clause — the trailing scope question still triggers "
                    "the discussion gate",
               p_build=True, r_discussion=True),
    IntentCase("build-discuss-008",
               "Would you make a habit tracker — what features should it have?",
               "build-discussion",
               note="PR-#498 follow-up (polite-disc-003): em-dash splits "
                    "the polite imperative off; trailing scope question "
                    "matches the discussion-interrogative scan",
               p_build=True, r_discussion=True),

    # ── Polite-imperative builds: end with "?" but ARE build requests ──────
    IntentCase("build-polite-001", "can you build me a tetris clone?",
               "build-polite",
               note="polite imperative beats discussion-gate question mark",
               p_build=True, r_build=True),
    IntentCase("build-polite-002", "could you create a todo app for me?",
               "build-polite", p_build=True, r_build=True),
    IntentCase("build-polite-003", "would you make a snake game?",
               "build-polite", p_build=True, r_build=True),

    # ── Iterative edits: runtime accepts only when a prior build exists ────
    IntentCase("build-iter-001-fresh",
               "fix the bug in the login form",
               "build-iterative-fresh",
               note="bare iterative on fresh session stays in chat"),
    IntentCase("build-iter-001-prior",
               "fix the bug in the login form",
               "build-iterative-prior",
               note="same prompt with prior build → runtime dispatches",
               has_prior_build=True, r_build=True),
    IntentCase("build-iter-002-prior",
               "add a dark mode toggle",
               "build-iterative-prior",
               has_prior_build=True, r_build=True),
    IntentCase("build-iter-003-prior",
               "refactor the api module",
               "build-iterative-prior",
               has_prior_build=True, r_build=True),

    # ── Prose / writing: planner WRITER, runtime stays out ────────────────
    IntentCase("prose-001", "draft an op-ed about Loki",
               "prose", p_writer=True),
    IntentCase("prose-002", "write a release note for v3",
               "prose",
               note="FIXED (PR-after-490): prose-only veto in runtime "
                    "_wants_build returns False when planner sees writer "
                    "intent without build intent. 'write' still matches "
                    "runtime keyword regex but the veto trumps it.",
               p_writer=True),
    IntentCase("prose-003", "compose an email to the team",
               "prose", p_writer=True),
    IntentCase("prose-004", "rewrite the README",
               "prose",
               note="FIXED (PR-after-490): word-boundary regex no longer "
                    "substring-matches 'rewrite' to 'write'. Iterative "
                    "kw 'now/also/...' don't fire either on a fresh "
                    "session.",
               p_writer=True),
    IntentCase("prose-005", "publish a blog post tonight",
               "prose",
               note="'tonight' triggers schedule too — both fire",
               p_writer=True, p_schedule=True),

    # ── Audit: explicit verbs and audit-shape phrases ─────────────────────
    IntentCase("audit-001", "audit the writer drafts",
               "audit",
               note="FIXED (PR-after-490): word-boundary regex no longer "
                    "substring-matches 'writer' to 'write'. Audit veto in "
                    "_wants_build also catches it as a backstop.",
               p_audit=True),
    IntentCase("audit-002", "scan recent reports for drift",
               "audit", p_audit=True),
    IntentCase("audit-003", "are these reports hallucinated",
               "audit", p_audit=True),
    IntentCase("audit-004", "is this report stale",
               "audit", p_audit=True),
    IntentCase("audit-005",
               ("Can you look at recent research reports and see if "
                "anything looks hallucinated?"),
               "audit",
               note="phrase-pattern audit — 'recent reports' + "
                    "'hallucinated'. Discussion gate does NOT fire: "
                    "sentence opens with 'Can you', not a discussion "
                    "interrogative",
               p_audit=True),
    IntentCase("audit-006",
               "what did the researcher produce last time",
               "audit",
               note="FIXED (PR-after-490): audit veto in runtime "
                    "_wants_build catches this. Planner _BUILD_RE still "
                    "matches 'produce' (over-include is fine — the LLM "
                    "follows AUDIT_GUIDANCE which forbids dispatch).",
               p_audit=True, p_build=True),
    IntentCase("audit-007",
               "Will you generate a report on yesterday's runs?",
               "audit",
               note="PR-#498 follow-up (polite-disc-004): "
                    "\"yesterday's runs\" joins _AUDIT_RE; polite "
                    "imperative + build verb 'generate' would otherwise "
                    "force-dispatch, but the audit veto wins",
               p_audit=True, p_build=True),

    # ── Audit-negative: file-read prompts that USED to over-fire ──────────
    # Tightened 2026-04-29: dropped `look at`, `check`, `examine`, `review`,
    # `inspect` from _AUDIT_RE because they fired on file-read+plan
    # prompts. (See loki_planner.py:425-448 + valhalla.md regression.)
    IntentCase("audit-neg-001",
               ("Please take a look at docs/design/valhalla.md and form "
                "a plan to complete it."),
               "audit-negative",
               note="valhalla.md regression: file-read with plan, NOT audit"),
    IntentCase("audit-neg-002", "please review this PR", "audit-negative"),
    IntentCase("audit-neg-003", "check the README", "audit-negative",
               note="'README' is in _PROSE_RE → planner WRITER fires "
                    "(harmless — file-read intent still flows via Lookups "
                    "in CORE_PROMPT)",
               p_writer=True),
    IntentCase("audit-neg-004", "examine src/api/loki_planner.py",
               "audit-negative"),
    IntentCase("audit-neg-005", "inspect the bug",
               "audit-negative",
               note="'inspect' alone no longer triggers audit"),
    IntentCase("audit-neg-006", "look at the diff", "audit-negative"),

    # ── Schedule / temporal ────────────────────────────────────────────────
    IntentCase("schedule-001", "every morning at 8 summarize my inbox",
               "schedule", p_schedule=True),
    IntentCase("schedule-002", "tomorrow at 9 start working on X",
               "schedule",
               note="'start' is also a build verb — both fire",
               p_build=True, p_schedule=True),
    IntentCase("schedule-003", "check my email every 15 minutes",
               "schedule", p_schedule=True),
    IntentCase("schedule-004", "remind me at 3pm to call Alex",
               "schedule", p_schedule=True),
    IntentCase("schedule-005", "in 5 minutes ping me",
               "schedule", p_schedule=True),
    IntentCase("schedule-006", "@daily run the report",
               "schedule",
               note="'run' isn't a build verb but cron syntax fires schedule",
               p_schedule=True),
    IntentCase("schedule-007", "schedule a daily digest",
               "schedule", p_schedule=True),
    IntentCase("schedule-008", "let me know when the build goes green",
               "schedule",
               note="FIXED (PR-after-490): _NOTIFICATION_RE veto in "
                    "runtime _wants_build matches 'let me know when' "
                    "and returns False — notification request, not "
                    "code dispatch",
               p_build=True, p_schedule=True),
    IntentCase("schedule-009", "page me if the build fails",
               "schedule",
               note="positive notification coverage — `page me if` "
                    "matches _NOTIFICATION_RE; veto fires on top of "
                    "the build-keyword match. p_schedule=False because "
                    "_TEMPORAL_RE doesn't include `if` constructs.",
               p_build=True),
    IntentCase("schedule-010", "ping us when production is green",
               "schedule",
               note="positive notification coverage — `ping us when` "
                    "matches _NOTIFICATION_RE"),
    IntentCase("schedule-011", "send me an email about the build outcome",
               "schedule",
               note="negative notification coverage: `send` is NOT in "
                    "_NOTIFICATION_RE's verb alternation, so the "
                    "notification veto does NOT fire here. Documents "
                    "the regex's intentional narrow scope. Runtime "
                    "still dispatches via the `build` keyword — fine "
                    "if the user wants the build done before the email.",
               p_build=True, r_build=True),

    # ── Diagnostic / observability ─────────────────────────────────────────
    IntentCase("diag-001", "how is the system?",
               "diagnostic",
               note="'?' alone doesn't trigger discussion (no interrogative match)",
               p_diagnostic=True),
    IntentCase("diag-002", "system health check",
               "diagnostic", p_diagnostic=True),
    IntentCase("diag-003", "what went wrong",
               "diagnostic", p_diagnostic=True),
    IntentCase("diag-004", "debug this",
               "diagnostic", p_diagnostic=True),
    IntentCase("diag-005", "show me the metrics",
               "diagnostic",
               note="FIXED (PR-after-490): _DIAGNOSTIC_RE now matches "
                    "\\bmetrics?\\b — plurals 'metrics', 'reflections', "
                    "'monitors', 'signals' all match",
               p_diagnostic=True),
    IntentCase("diag-006", "system metric for last hour",
               "diagnostic",
               note="singular 'metric' has always matched",
               p_diagnostic=True),
    IntentCase("diag-007", "show me the reflections",
               "diagnostic",
               note="plural 'reflections' (added with the PR-after-490 "
                    "fix) — guards against the same word-boundary class "
                    "of bug for sibling diagnostic nouns",
               p_diagnostic=True),
    IntentCase("diag-008", "any active monitors",
               "diagnostic", p_diagnostic=True),

    # ── Mixed intent: multiple detectors fire ─────────────────────────────
    IntentCase("mixed-001",
               "every morning draft an op-ed about yesterday's news",
               "mixed",
               note="WRITER + SCHEDULE — both must fire",
               p_writer=True, p_schedule=True),
    IntentCase("mixed-002",
               "write me a python script that converts csv to json",
               "mixed",
               note="WRITER ('write') + BUILD ('script') + runtime build",
               p_writer=True, p_build=True, r_build=True),
    IntentCase("mixed-003",
               "hi loki, please create a todo list app",
               "mixed",
               note="greeting opener + concrete target → both fire",
               p_build=True, r_build=True),
    IntentCase("mixed-004",
               "draft a script that writes a poem",
               "mixed",
               note="prose-only veto guard: planner writer fires "
                    "(`draft`, `writes`) AND planner build fires "
                    "(`script`). The runtime prose-only veto checks "
                    "`writer && !build` — both fire so the veto does "
                    "NOT trigger, and runtime dispatches the code "
                    "pipeline (correct: deliverable is a script).",
               p_writer=True, p_build=True, r_build=True),
]


# ──────────────────────────────────────────────────────────────────────────
# Test
# ──────────────────────────────────────────────────────────────────────────


def _classify(case: IntentCase) -> Dict[str, bool]:
    """Run every detector against ``case``. Pure regex — no LLM, no I/O.

    Reads from the consolidated ``src.api.intent`` classifier — the
    seven scattered ``_wants_*`` globals + ``_is_discussion_question``
    that this corpus once probed are now fields and predicates on a
    single ``IntentResult``.
    """
    r = classify_intent(case.prompt)
    return {
        "p_writer": r.has_writer_verb,
        "p_build": r.planner_wants_build,
        "p_schedule": r.has_schedule_phrase,
        "p_audit": r.has_audit_phrase,
        "p_diagnostic": r.has_diagnostic_phrase,
        "r_build": r.runtime_wants_build(has_prior_build=case.has_prior_build),
        "r_discussion": r.is_discussion_question,
    }


def _expected(case: IntentCase) -> Dict[str, bool]:
    return {
        "p_writer": case.p_writer,
        "p_build": case.p_build,
        "p_schedule": case.p_schedule,
        "p_audit": case.p_audit,
        "p_diagnostic": case.p_diagnostic,
        "r_build": case.r_build,
        "r_discussion": case.r_discussion,
    }


@pytest.mark.parametrize("case", CORPUS, ids=lambda c: c.id)
def test_intent_classification(case: IntentCase) -> None:
    actual = _classify(case)
    expected = _expected(case)
    deltas = {k: (actual[k], expected[k])
              for k in actual if actual[k] != expected[k]}
    if deltas:
        pretty = "\n".join(
            f"    {k}: got {a}, expected {e}"
            for k, (a, e) in deltas.items()
        )
        prior = " (has_prior_build=True)" if case.has_prior_build else ""
        pytest.fail(
            f"\nIntent drift on {case.id} ({case.category}){prior}:\n"
            f"  prompt: {case.prompt!r}\n"
            f"  note:   {case.note or '—'}\n"
            f"  delta:\n{pretty}"
        )


def test_corpus_ids_unique() -> None:
    ids = [c.id for c in CORPUS]
    dupes = {i for i in ids if ids.count(i) > 1}
    assert not dupes, f"duplicate corpus ids: {sorted(dupes)}"


# Categories the corpus is contracted to cover. Adding a new category
# means adding an entry here too, so future rewrites can't silently drop
# coverage of an entire intent class.
_REQUIRED_CATEGORIES = frozenset({
    "chat-greeting",
    "chat-banter",
    "build-concrete",
    "build-affirmation",
    "build-suggestion",
    "build-discussion",
    "build-polite",
    "build-iterative-fresh",
    "build-iterative-prior",
    "prose",
    "audit",
    "audit-negative",
    "schedule",
    "diagnostic",
    "mixed",
})


def test_required_categories_present() -> None:
    """Each required category must have at least one row.

    This replaces an earlier `test_every_category_has_at_least_one_row`
    that iterated over `CORPUS` to build the category set itself — that
    contract was vacuous (a removed category just disappeared from the
    set, the test still passed). Now we hard-code the required set.
    """
    present = {c.category for c in CORPUS}
    missing = _REQUIRED_CATEGORIES - present
    assert not missing, f"required categories with no rows: {sorted(missing)}"


# ──────────────────────────────────────────────────────────────────────────
# Section-matrix sanity tests — _compose_prompt picks the right sections
# ──────────────────────────────────────────────────────────────────────────
#
# These guard the precedence rules that the per-row corpus can't express
# directly: which SECTIONS land in the system prompt for a given combo
# of detectors + plan-review state. Three rules matter most:
#
#   1. Plan-review gate REPLACES BUILD_GUIDANCE on a build affirmation
#      when loki-owned todos are still active.
#   2. AUDIT_GUIDANCE and BUILD_GUIDANCE are mutually exclusive sections —
#      a clean build prompt never picks up audit guidance.
#   3. The valhalla.md regression class: file-read prompts ("look at X")
#      stay in CORE-only mode; AUDIT must NOT fire.


# Stable section anchors — short, distinctive substrings of each section's
# header that survive .format() expansion. Substring-matching the raw
# template would fail for sections with placeholders (PLAN_CONFIRMATION
# expands `{todos_block}`).
#
# Each anchor is paired with the source-template attribute it must appear
# in. `test_section_anchors_are_present_in_their_source_templates` walks
# this mapping at import time so a rename of any header in
# `loki_planner.py` fails loudly here instead of silently making every
# section-matrix test pass vacuously.
_SECTION_ANCHORS = {
    "WRITER": ("[WRITER GUIDANCE", "WRITER_GUIDANCE"),
    "BUILD": ("[BUILD GUIDANCE", "BUILD_GUIDANCE"),
    "SCHEDULE": ("[SCHEDULE GUIDANCE", "SCHEDULE_GUIDANCE"),
    "AUDIT": ("[AUDIT GUIDANCE", "AUDIT_GUIDANCE"),
    "PLAN_CONFIRMATION": ("[PLAN-REVIEW GATE", "PLAN_CONFIRMATION_GUIDANCE"),
    "REFLECTIONS": ("[REFLECTIONS", "REFLECTIONS_HINT"),
    "PACKAGES": ("[PACKAGES", "PACKAGES_HINT"),
}


def _has_section(prompt: str, section_key: str) -> bool:
    """Check if a composed prompt contains a given section."""
    anchor, _ = _SECTION_ANCHORS[section_key]
    return anchor in prompt


def test_section_anchors_are_present_in_their_source_templates() -> None:
    """Anchor-vs-source self-check: a rename in `loki_planner.py` breaks
    every section-matrix test silently if the anchor never matches
    anything. Walk the mapping and assert each anchor still appears in
    its declared source template.
    """
    for key, (anchor, attr_name) in _SECTION_ANCHORS.items():
        template = getattr(lp, attr_name, None)
        assert template is not None, (
            f"section {key!r}: source template lp.{attr_name} is missing"
        )
        assert anchor in template, (
            f"section {key!r}: anchor {anchor!r} no longer appears in "
            f"lp.{attr_name} — section-matrix tests would pass vacuously. "
            f"Update _SECTION_ANCHORS or the source template."
        )


def test_section_audit_excluded_from_file_read_prompts() -> None:
    """Regression guard for valhalla.md (2026-04-29 audit-regex tightening)."""
    prompt = lp._compose_prompt(
        "Please take a look at docs/design/valhalla.md and form a plan "
        "to complete it.",
        "no prior context.",
        proactivity=1,
    )
    assert not _has_section(prompt, "AUDIT")


def test_section_build_excluded_from_audit_prompts() -> None:
    prompt = lp._compose_prompt(
        "audit recent research reports for hallucinations",
        "no prior context.",
        proactivity=1,
    )
    assert _has_section(prompt, "AUDIT")
    assert not _has_section(prompt, "BUILD")


def test_section_plan_confirmation_replaces_build_when_todos_active() -> None:
    """Build affirmation + active loki todos → plan-review gate fires.

    The PLAN_CONFIRMATION_GUIDANCE section MUST replace BUILD_GUIDANCE so
    the LLM knows to confirm the existing plan rather than dispatch a
    fresh pipeline.
    """
    todos = [
        {"content": "Tighten researcher temperature",
         "status": "pending",
         "owner": "loki"},
    ]
    prompt = lp._compose_prompt(
        "yes",
        "no prior context.",
        proactivity=1,
        loki_todos=todos,
        plan_review_active=False,
    )
    assert _has_section(prompt, "PLAN_CONFIRMATION")
    assert not _has_section(prompt, "BUILD")


def test_section_plan_confirmation_skipped_after_gate_already_active() -> None:
    """If the gate already fired in a prior turn, the next affirmation
    flows through normal BUILD_GUIDANCE so the dispatch can proceed.
    """
    todos = [
        {"content": "Tighten researcher temperature",
         "status": "pending",
         "owner": "loki"},
    ]
    prompt = lp._compose_prompt(
        "yes",
        "no prior context.",
        proactivity=1,
        loki_todos=todos,
        plan_review_active=True,
    )
    assert not _has_section(prompt, "PLAN_CONFIRMATION")
    assert _has_section(prompt, "BUILD")


def test_section_plan_confirmation_only_with_active_todos() -> None:
    """Done todos don't gate. A 'yes' with only completed todos must
    flow through normal BUILD_GUIDANCE.
    """
    todos = [
        {"content": "Old finished plan",
         "status": "completed",
         "owner": "loki"},
    ]
    prompt = lp._compose_prompt(
        "yes",
        "no prior context.",
        proactivity=1,
        loki_todos=todos,
        plan_review_active=False,
    )
    assert not _has_section(prompt, "PLAN_CONFIRMATION")
    assert _has_section(prompt, "BUILD")


# ──────────────────────────────────────────────────────────────────────────
# Token-economy smoke check — chat turns must stay cheap
# ──────────────────────────────────────────────────────────────────────────
#
# The L1 LLM is small and slow. The whole point of the section-gating
# refactor was to keep chat-only turns short. A future change that
# accidentally appends every section on every turn would silently
# regress latency without breaking any other test — this catches it.
#
# CORE_PROMPT alone is ~8KB, so percentage thresholds against the chat
# baseline are misleading. Assert byte savings instead — each suppressed
# section saves O(KB), measurable in absolute terms.


def test_token_economy_chat_only_omits_section_anchors() -> None:
    """A pure greeting must compose into a CORE-only prompt (no sections).

    Direct restatement of what already lives in
    ``test_loki_prompt_composition.test_chat_only_message_omits_all_optional_sections``
    but anchored to the section keys this corpus uses, so a future
    rewrite of the section markers can't silently desync.
    """
    chat = lp._compose_prompt("hi", "no prior context.", proactivity=1)
    for key in ("WRITER", "BUILD", "SCHEDULE",
                "AUDIT", "PLAN_CONFIRMATION", "REFLECTIONS", "PACKAGES"):
        assert not _has_section(chat, key), (
            f"section {key!r} leaked into a chat-only prompt"
        )


def test_token_economy_kitchen_sink_costs_at_least_2kb() -> None:
    """Stacking sections should produce a measurable byte gap vs chat-only.

    Concrete byte savings are the right currency here — a percentage
    bound against the 8KB CORE baseline papers over real regressions.
    Loose floor: a multi-section prompt must be at least 2KB longer
    than a chat-only one. If section assembly stops appending sections,
    this drops to ~0 and we catch it.
    """
    chat = lp._compose_prompt("hi", "no prior context.", proactivity=1)
    audit = lp._compose_prompt(
        "audit recent research reports for hallucinations",
        "no prior context.", proactivity=1,
    )
    build_with_packages = lp._compose_prompt(
        "build me a tetris clone",
        "Available Python packages: requests, pandas",
        proactivity=1,
    )
    assert len(audit) - len(chat) > 2000, (
        f"audit prompt only {len(audit) - len(chat)} chars longer than "
        f"chat — AUDIT_GUIDANCE may have stopped appending"
    )
    assert len(build_with_packages) - len(chat) > 1000, (
        f"build+packages prompt only "
        f"{len(build_with_packages) - len(chat)} chars longer than chat — "
        "BUILD_GUIDANCE or PACKAGES_HINT may have stopped appending"
    )


# ──────────────────────────────────────────────────────────────────────────
# Diagnostic helper — render the full matrix
# ──────────────────────────────────────────────────────────────────────────


def _render_matrix() -> str:
    """Pretty-print the corpus + actual classification — manual review aid.

    Run with:  python -m tests.test_loki_l1_intent_corpus
    """
    cols = ("p_writer", "p_build", "p_schedule",
            "p_audit", "p_diagnostic", "r_build", "r_discussion")
    headers = ("id", "cat", *cols, "prompt")
    rows: List[Tuple[str, ...]] = []
    for case in CORPUS:
        actual = _classify(case)
        bits = tuple("✓" if actual[c] else "·" for c in cols)
        prompt = case.prompt if len(case.prompt) <= 60 \
            else case.prompt[:57] + "…"
        rows.append((case.id, case.category, *bits, prompt))
    widths = [max(len(str(r[i])) for r in (headers, *rows))
              for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), fmt.format(*("-" * w for w in widths))]
    lines.extend(fmt.format(*r) for r in rows)
    return "\n".join(lines)


if __name__ == "__main__":
    print(_render_matrix())
