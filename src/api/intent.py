"""User-prompt intent classification — single source of truth.

The L1 chat path runs each user message through several deterministic
classifiers BEFORE any LLM call:

  * Planner (`src.api.loki_planner`) decides which prompt sections to
    append to the system prompt (BUILD/WRITER/SCHEDULE/AUDIT/...).
    Over-inclusion is safe — irrelevant section just costs tokens.

  * Runtime (`src.api.runtime_wrapper`) decides whether to force-dispatch
    the code pipeline on top of whatever the planner LLM chose.
    Conservative — false positive wastes a full pipeline run on chat.

Before this module landed, those two layers had seven scattered globals
each, with subtle divergences (e.g. ``write`` was in runtime's keyword
set but not in the planner's, so prose prompts force-dispatched the code
pipeline). This module consolidates the regex layer into a single
:func:`classify` call returning an :class:`IntentResult` with atomic
signals + computed predicates that encode policy.

The intent corpus at ``tests/test_loki_l1_intent_corpus.py`` is the
contract: every regex / signal / predicate change must keep the matrix
green or update it in the same commit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import FrozenSet, List, Tuple


# ──────────────────────────────────────────────────────────────────────────
# Regex sources — atomic signal definitions
# ──────────────────────────────────────────────────────────────────────────
#
# Each regex below captures one atomic intent signal. Convention: keep
# them lean and over-include rather than under-include; the IntentResult
# computed predicates layer policy on top.


# Prose / writer intent. Matches verbs that signal voiced prose (op-ed,
# article, README, email body, commit message, ...).
_PROSE_RE = re.compile(
    r"\b(write|writing|draft|drafting|compose|publish|post|edit|rewrite|"
    r"article|op[-\s]?ed|essay|letter|email body|announcement|"
    r"release notes?|readme|prose|blog|story|poem|memo|copy|dispatch|"
    r"editorial|showcase|about[-\s]?page|commit message)\b",
    re.IGNORECASE,
)


# Planner-side build signal. Broader than the runtime keyword set —
# includes affirmation-shaped phrases ("do it", "go ahead") and broader
# build vocabulary ("construct", "application", "begin", "start", ...).
# Used for prompt section gating (over-include is safe).
_BUILD_PHRASE_RE = re.compile(
    r"\b(build|create|make|produce|generate|implement|construct|develop|"
    r"script|app|application|tool|simulation|pdf|spreadsheet|dashboard|"
    r"prototype|run the pipeline|do it|go ahead|proceed|begin|start|"
    r"continue|engage|let'?s (?:go|do|build|build it)|yes\s+(?:please|go)?|"
    r"make it so|you decide|your choice|whatever you (?:think|prefer))\b",
    re.IGNORECASE,
)


# Runtime-side build keyword. Strict word-boundary regex — substring
# matching previously fired ``write`` inside ``writer`` and ``rewrite``,
# force-dispatching the code pipeline on prose / audit prompts (PR #492).
_BUILD_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"build|create|produce|make|implement|generate|write|develop|"
    r"code|output|pdf|script|app|program|file|upgrade|integrate|"
    r"hot-swap|train\s+model|transformer"
    r")\b",
    re.IGNORECASE,
)


# Iterative-edit keyword. Only meaningful when the session has prior
# build output — a bare "fix" or "update" on a fresh session is usually
# conversational, not a code edit. Callers branch on
# ``has_prior_build`` to decide whether to consult this signal.
_ITERATIVE_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"add|change|update|modify|refactor|"
    r"fix|improve|redesign|restyle|remove|"
    r"now|also|instead|swap|replace"
    r")\b",
    re.IGNORECASE,
)


# Bare-affirmation phrases — typically confirm a build the user proposed
# earlier. Used both as a regex (free-form prompt detection) and a
# frozenset (exact-match noise filtering elsewhere). Public via
# :data:`AFFIRMATION_PHRASES`.
AFFIRMATION_PHRASES: FrozenSet[str] = frozenset({
    "yes", "yep", "yeah", "ok", "okay", "sure", "go", "do it",
    "sounds good", "let's go", "lets go", "proceed", "continue",
    "make it so",
})
_AFFIRMATION_RE = re.compile(
    r"^\s*(yes|yep|yeah|ok|okay|sure|go|do it|sounds good|let'?s go|"
    r"proceed|continue|make it so)\s*[.!]*\s*$",
    re.IGNORECASE,
)


# Schedule / temporal phrasing. Cron syntax, named recurrences, relative
# clocks, and notification-shape phrases that imply timing.
_TEMPORAL_RE = re.compile(
    r"\b(every\s+\d+|every\s+(?:morning|evening|afternoon|night|day|week|"
    r"month|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"hour|minute|second)|tomorrow|tonight|daily|weekly|monthly|hourly|"
    r"nightly|in\s+\d+\s+(?:second|minute|hour|day|week|month|year)s?|"
    r"at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?|cron|schedule|recurring|"
    r"remind|notify\s+me\s+when|let\s+me\s+know\s+when|@daily|@hourly|"
    r"@weekly|@monthly)\b",
    re.IGNORECASE,
)


# Audit / inspection intent. Tightened 2026-04-29 after the valhalla.md
# regression — dropped `look at`, `check`, `examine`, `review`,
# `inspect` because they fired on file-read+plan prompts. Audit triggers
# now require an EXPLICIT verb (`audit`, `scan`) OR an audit-shape
# phrase (`recent reports`, `researcher's reports`, `past output`,
# `are X hallucinated`, `yesterday's runs`).
#
# Conscious tradeoff: temporal-past phrases (`yesterday's runs`,
# `today's outputs`, ...) and the `past/recent/prior <noun>` phrases
# fire on context-only mentions too — e.g.
# "build a dashboard for today's outputs" trips the audit veto even
# though the deliverable is a build. We accept this asymmetry: a false
# audit veto leaves the turn in chat (recoverable on the next message);
# a false build dispatch wastes a full pipeline run. Cost asymmetry
# favors more vetoes. Smart-quote apostrophes (U+2019) intentionally
# don't match — keeps the regex aligned with the rest of `_AUDIT_RE`
# and the existing `researcher'?s?` pattern.
_AUDIT_RE = re.compile(
    r"\b(audit|scan|"
    r"hallucinat|hallucination|hallucinated|drift|drifted|stale|"
    r"is\s+(?:this|that|it)\s+(?:correct|right|accurate|true)|"
    r"are\s+(?:the|these|those)\s+\w+\s+(?:hallucinated|wrong|right|"
    r"accurate|correct|stale)|"
    r"recent\s+(?:research\s+)?reports?|past\s+(?:research|reports?|"
    r"output|builds?|drafts?)|"
    r"(?:yesterday|today|last\s+night|this\s+morning)'?s\s+"
    r"(?:runs?|outputs?|reports?|builds?|results?|logs?|drafts?)|"
    r"researcher'?s?\s+reports?|prior\s+(?:reports?|output|builds?)|"
    r"what\s+did\s+(?:the\s+)?(?:researcher|writer|coder|architect)"
    r"\s+(?:produce|generate|find|do))\b",
    re.IGNORECASE,
)


# Diagnostic / observability intent. Plurals (metrics, reflections,
# monitors, signals) added in PR #492 — `\bmetric\b` alone missed
# "show me the metrics" due to the trailing word boundary.
_DIAGNOSTIC_RE = re.compile(
    r"\b(health|status|metrics?|diagnos|reflections?|monitors?|signals?|observ|"
    r"system\s+(?:state|health|status)|how\s+(?:is|are)\s+(?:the|loki|"
    r"the\s+system)|why\s+did|what\s+went\s+wrong|debug|investigate)\b",
    re.IGNORECASE,
)


# Notification phrasing — "let me know when X", "ping us when Y",
# "remind me if Z". Vetoes runtime force-dispatch when a build keyword
# appears as a noun in the notification target ("the build goes green").
# `(?:know\s+)?` covers "let me know when X" — without it the regex
# only matched "let me when" (broken English).
_NOTIFICATION_RE = re.compile(
    r"\b(?:let|tell|notify|ping|alert|message|email|page)\s+"
    r"(?:me|us)\s+(?:know\s+)?(?:when|once|after|if)\b",
    re.IGNORECASE,
)


# Status / show / list questions ABOUT existing prose work. These look
# like writer prompts to ``_PROSE_RE`` (they mention "article",
# "publish", etc.) but the user is asking about PUBLISHED OUTPUT, not
# requesting a new draft. Triggering WRITER_GUIDANCE on these biases
# the LLM into spawning a writer task and inventing a fictional
# in-progress draft — the failure mode that produced the "Skadi is
# reviewing it" reply (session c9553c93, 2026-05-04). Consumers route
# to OWN_WORK_INQUIRY_GUIDANCE instead, which points the LLM at
# loki-site/articles/news/ and tells it to look before speaking.
#
# Three alternation arms:
#   1. Status verbs near a prose noun ("how are the articles", "progress
#      on the op-eds", "update on those drafts").
#   2. Show / list / share verbs against existing prose ("show me your
#      most recent article", "list your op-eds").
#   3. "what did/have you write|publish|draft|post" + "which article…"
#      — direct interrogatives about published output.
_OWN_WORK_INQUIRY_RE = re.compile(
    # Arm 1: status questions about prose work.
    r"\b(how(?:'s|\s+(?:is|are|did|does|have|has|have you been|"
    r"are you|is your|are your|are the|is the))|coming along|"
    r"going(?:\s+(?:with|on))?|progress\s+(?:on|with)|update\s+(?:on|"
    r"about|me on)|status\s+(?:of|on))\b.{0,80}\b(article|articles|"
    r"op[-\s]?eds?|essay|essays|post|posts|piece|pieces|dispatch|"
    r"dispatches|editorial|editorials|showcase|showcases|writing|prose|"
    r"draft|drafts|publication|publications|publishing)\b"
    # Arm 2: show / list / give / fetch / open / display ... <noun>.
    # Noun set widened to include content-of-prose nouns (text, body,
    # content, words, copy) so follow-ups like "show me the text" or
    # "give me the body" hit the same routing as "show me the article".
    # Verb set widened to include give/fetch/open/display/print/output/
    # paste/cat which are the natural follow-ups in a chat session.
    r"|\b(show|list|share|see|read|view|find|give|fetch|open|display|"
    r"print|output|paste|cat|dump)\s+(?:me\s+|us\s+)?(?:the\s+|"
    r"your\s+|my\s+|our\s+|loki'?s?\s+|that\s+|some\s+|any\s+|a\s+)?"
    r"(?:recent\s+|latest\s+|last\s+|newest\s+|most\s+recent\s+|"
    r"published\s+|full\s+|whole\s+)?(article|articles|op[-\s]?ed|"
    r"op[-\s]?eds|essay|essays|post|posts|piece|pieces|dispatch|"
    r"dispatches|editorial|editorials|showcase|showcases|draft|drafts|"
    r"publication|publications|writing|text|body|content|contents|"
    r"copy|words)\b"
    # Arm 3: what did/have you write|publish|draft|post|produce|put out
    r"|\bwhat\s+(?:did|have)\s+you\s+(?:write|publish|draft|post|"
    r"produce|put\s+out)\b"
    # Arm 4: which <noun>
    r"|\bwhich\s+(?:article|articles|op[-\s]?ed|op[-\s]?eds|essay|"
    r"essays|post|posts|piece|pieces|dispatch|dispatches|editorial|"
    r"editorials|showcase|showcases|draft|drafts)\b"
    # Arm 5: what does '<title>' say|read|contain — interrogative
    # about content of a named/quoted piece. The quotes mark it as a
    # specific titled thing rather than a generic question.
    r"|\bwhat(?:'s|\s+(?:is|does))\s+(?:in\s+)?['\"][^'\"\n]{2,120}['\"]"
    r"\s*(?:say(?:s|ing)?|read|contain|about)?"
    # Arm 6: <content-noun> of <something> — "text of 'X'", "body of
    # the post", "contents of that draft". Strong signal that the user
    # is asking for the bytes of a named piece.
    r"|\b(text|body|content|contents|words|copy|full\s+text|"
    r"whole\s+text)\s+of\b",
    re.IGNORECASE,
)


# Suggestion-seeking phrasing — the user is asking what to build, not
# describing what to build. Vetoes runtime force-dispatch.
_SUGGESTION_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bwhat'?s\s+a\s+(fun|cool|good|nice|neat|interesting|simple|quick)\b"),
    re.compile(
        r"\bwhat\s+(should|could|can|would|do|shall)\s+"
        r"(i|we|you|us|ya)\b.*\b"
        r"(build|make|create|do|develop|code|produce|generate)\b"
    ),
    re.compile(r"\bwhat\s+to\s+(build|make|create|develop|code|produce|generate)\b"),
    re.compile(r"\b(got|have|any)\s+(any\s+)?ideas?\b"),
    # "give me ... ideas" / "gimme ... ideas" — imperative-shaped but
    # asking for brainstorming, not a build. "gimme" is a contraction
    # of "give me" (no separate "me"/"us" required); "give" must be
    # followed by an explicit "me"/"us" pronoun. Mirrors the existing
    # `got any ideas` shape; the {0,5} word window keeps it from
    # matching across long paragraphs.
    re.compile(
        r"\b(?:give\s+(?:me|us)|gimme)\s+"
        r"(?:\w+\s+){0,5}"
        r"(?:ideas?|suggestions?|recommendations?)\b"
    ),
    re.compile(r"\bany\s+suggestions?\b"),
    re.compile(r"\bsuggest\s+(something|anything|a|an)\b"),
    re.compile(r"\brecommend\s+(something|anything|a|an)\b"),
    re.compile(r"\bwhat\s+(kind|sort|type)\s+of\b"),
)


# Vague targets — no concrete noun phrase behind a build verb. Vetoes
# runtime force-dispatch.
_VAGUE_TARGETS: Tuple[re.Pattern, ...] = (
    re.compile(r"\b(something|anything)\s+(fun|cool|interesting|nice|simple|random|neat|quick)\b"),
    re.compile(r"\bwhatever\s+(you|ya)\s+(think|want|like|prefer)\b"),
)


# Greeting opener — a build request without a concrete target attached
# is just a greeting ("hi loki" alone). Vetoes runtime force-dispatch
# when no concrete target follows.
_GREETING_OPENER = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|howdy|greetings|"
    r"good\s+(?:morning|afternoon|evening))\b",
    re.IGNORECASE,
)


# Concrete target detector — used together with _GREETING_OPENER to
# distinguish "hey, build me a tetris clone" (build) from
# "hi loki, what's a fun app to build?" (chat).
_CONCRETE_TARGET = re.compile(
    r"\b(build|make|create|generate|produce|write|develop|code|implement)\s+"
    r"(?:me\s+|us\s+|you\s+)?"
    r"(?:a|an|the|some|my|our|another|yet\s+another)?\s*"
    r"[\w\-]{2,}",
    re.IGNORECASE,
)


# Polite-imperative build — "can you build me a tetris?" is a build
# request despite ending with "?". Overrides the discussion-question
# gate so polite imperatives still dispatch.
_POLITE_IMPERATIVE_BUILD = re.compile(
    r"\b(can|could|will|would)\s+(you|ya|u)\s+"
    r"(please\s+)?"
    r"(build|make|create|generate|produce|write|develop|code|implement)\b",
    re.IGNORECASE,
)


# Discussion deferral — "before we start", "first quick question", etc.
# Combined with a "?" anywhere in the prompt, vetoes runtime dispatch.
_DEFERRAL_PHRASES: Tuple[str, ...] = (
    "before we start",
    "before we build",
    "before we begin",
    "before we dive",
    "before we jump",
    "before we code",
    "before we move on",
    "before starting",
    "before building",
    "before you start",
    "before you build",
    "before jumping in",
    "before diving in",
    "first though,",
    "first, though",
    # "but first" / "first do you" — substring matches, so "but first
    # — should it have multi-tenant?" and "could you build X, but
    # first do you think we need Y?" both register as deferrals when
    # paired with a "?". Doesn't fire on bare "build it first" (no
    # leading "but"/"do you" context, no "?").
    "but first",
    "first do you",
    "quick question",
    "one quick question",
    "one question first",
    "couple of questions",
    "few questions first",
)


# Discussion interrogatives — sentences that open with these are
# scope/planning questions, not directives. Vetoes runtime dispatch.
_DISCUSSION_INTERROGATIVES: Tuple[re.Pattern, ...] = (
    re.compile(r"^\s*what\s+(features|options|colors|colours|names|things|parts|fields|pieces)\b"),
    re.compile(r"^\s*what\s+(should|could|would|might)\s+"),
    re.compile(r"^\s*what(?:['’]?s|\s+is)\s+(a\s+)?(sensible|reasonable|sane|good|smart|the)\b"),
    re.compile(r"^\s*which\s+"),
    re.compile(r"^\s*how\s+about\s+"),
    re.compile(r"^\s*should\s+we\s+"),
    re.compile(r"^\s*could\s+we\s+"),
    re.compile(r"^\s*would\s+(you|we)\s+"),
    re.compile(r"^\s*do\s+you\s+think\s+"),
    re.compile(r"^\s*what\s+do\s+you\s+think\b"),
    re.compile(r"^\s*thoughts\s+on\s+"),
    re.compile(r"^\s*any\s+thoughts\b"),
)


# ──────────────────────────────────────────────────────────────────────────
# IntentResult — the public contract
# ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class IntentResult:
    """Snapshot of what a user prompt means, before any LLM call.

    Atomic signals are pure regex matches (no policy). Computed
    predicates (``planner_wants_build``, ``runtime_wants_build``) layer
    policy on top — different callers want different precision/recall
    tradeoffs.

    Frozen so the result is hashable and safe to pass around.
    """
    # ── Atomic phrase signals (regex matches, no policy) ──────────────
    has_writer_verb: bool
    has_build_phrase: bool        # broad — planner section gate
    has_build_keyword: bool       # strict — runtime force-dispatch
    has_iterative_keyword: bool   # contextual on has_prior_build
    has_affirmation: bool         # bare yes/go/etc.
    has_schedule_phrase: bool
    has_audit_phrase: bool
    has_diagnostic_phrase: bool
    has_notification_phrase: bool
    # Status / show / list questions ABOUT existing prose work — see
    # ``_OWN_WORK_INQUIRY_RE``. When True, ``has_writer_verb`` may also
    # be True (the prompt mentions "article", "publish", etc.) but
    # consumers should route to OWN_WORK_INQUIRY_GUIDANCE instead of
    # WRITER_GUIDANCE: the user wants to inspect existing output, not
    # generate new prose.
    is_about_existing_prose: bool
    # ── Shape modifiers (about prompt structure) ──────────────────────
    is_lone_greeting: bool        # greeting opener with no concrete target
    is_polite_imperative: bool
    # ── Discourse modifiers (about user stance) ───────────────────────
    is_discussion_question: bool
    is_suggestion_seeking: bool
    is_vague_target: bool

    @property
    def planner_wants_build(self) -> bool:
        """Permissive: the BUILD_GUIDANCE prompt section should fire.

        Used when over-include is safe (the L1 LLM sees both BUILD and
        WRITER guidance and picks). Matches the legacy
        ``loki_planner._wants_build`` behavior.
        """
        return self.has_build_phrase or self.has_affirmation

    def runtime_wants_build(self, *, has_prior_build: bool = False) -> bool:
        """Conservative: should the runtime force-dispatch the code
        pipeline?

        Used when a false positive wastes a full pipeline run on chat.
        Matches the legacy ``runtime_wrapper._wants_build`` behavior:

          * Iterative keywords only count when ``has_prior_build`` —
            a bare "fix" on a fresh session is usually conversational.
          * Vetoes: suggestion-seeking, vague target, lone greeting,
            discussion question, audit, notification, prose-only.
        """
        has_kw = self.has_build_keyword
        if not has_kw and has_prior_build:
            has_kw = self.has_iterative_keyword
        if not has_kw:
            return False
        if self.is_suggestion_seeking or self.is_vague_target:
            return False
        if self.is_lone_greeting:
            return False
        if self.is_discussion_question:
            return False
        if self.has_audit_phrase:
            return False
        if self.has_notification_phrase:
            return False
        # Prose-only veto: planner sees writer intent AND no build
        # intent at all. Crucial divergence from the strict keyword
        # check — `write` is in the strict keyword set (so
        # has_build_keyword is True for "write a release note") but
        # NOT in the broader planner regex (so planner_wants_build is
        # False). The legacy runtime check used the planner's view to
        # decide; preserve that.
        if self.has_writer_verb and not self.planner_wants_build:
            return False
        return True


# ──────────────────────────────────────────────────────────────────────────
# Discussion-question gate (composite signal)
# ──────────────────────────────────────────────────────────────────────────


def _last_sentence(lower: str) -> str:
    """Return the last non-empty sentence/clause of ``lower``.

    Split on ., !, ? and em/en dashes so "Let's build X. Before we
    start, what features...?" returns "what features...?" for
    interrogative matching. The trailing "?" is preserved.
    """
    parts = re.split(r"(?<=[.!?])\s+|\s+[—–-]{1,2}\s+", lower.strip())
    for p in reversed(parts):
        s = p.strip()
        if s:
            return s
    return lower.strip()


def _last_clause(lower: str) -> str:
    """Return the last clause — comma-aware variant of ``_last_sentence``.

    Splits on .!? + whitespace, em/en dashes, AND ", " so a trailing
    scope question after a leading polite imperative ("Could you build
    me X, but first do you think we need Y?") returns the trailing
    clause. The polite-imperative suppression in
    :func:`_is_discussion_question` uses this — without comma
    splitting, the suppression silently swallows the trailing question.
    """
    parts = re.split(r"(?<=[.!?])\s+|\s+[—–-]{1,2}\s+|,\s+", lower.strip())
    for p in reversed(parts):
        s = p.strip()
        if s:
            return s
    return lower.strip()


def _is_discussion_question(lower: str) -> bool:
    """Composite: deferral-marker + question OR pure interrogative.

    Returns True when the user is asking about scope rather than
    directing a build. Polite-imperative builds ("can you build me X?")
    short-circuit to False even though they end with "?" — but ONLY
    when the polite imperative is the LAST clause. A trailing scope
    question after a polite imperative ("could you build X, but first
    do you think Y?") still triggers discussion.

    Sibling tests in ``test_loki_discussion_gate.py`` enumerate the
    accepted shapes — see that file for the full corpus.
    """
    if not lower:
        return False
    lower = lower.strip()
    if not lower:
        return False

    # Polite imperatives in the LAST clause route to build, never
    # discussion. Earlier-clause polite imperatives ("could you build
    # me X, but first do you think Y?") fall through so the trailing
    # scope question still gets caught.
    last = _last_clause(lower)
    if _POLITE_IMPERATIVE_BUILD.search(last):
        return False

    contains_q = "?" in lower
    has_deferral = any(p in lower for p in _DEFERRAL_PHRASES)

    # Deferral phrase + a question anywhere → discussion.
    if has_deferral and contains_q:
        return True

    if not contains_q:
        return False

    # Pure discussion: any sentence opens with a discussion
    # interrogative. Scanning ALL sentences (not only the last) catches
    # prompts that pin a length/format directive after the actual
    # question ("...what should v1 include? Two short paragraphs.").
    sentences = re.split(r"(?<=[.!?])\s+|\s+[—–-]{1,2}\s+", lower)
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if any(pat.match(s) for pat in _DISCUSSION_INTERROGATIVES):
            return True

    return False


# ──────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────


def classify(prompt: str) -> IntentResult:
    """Classify ``prompt`` into atomic intent signals + modifiers.

    Pure regex — no LLM, no I/O. Idempotent and side-effect-free.

    The returned :class:`IntentResult` is frozen; callers either read
    atomic fields directly or use the computed predicates
    (``planner_wants_build`` / ``runtime_wants_build``) for the
    layered policy decisions.
    """
    if not prompt:
        return _empty_result()
    lower = prompt.lower().strip()
    if not lower:
        return _empty_result()

    is_greeting = bool(_GREETING_OPENER.search(lower))
    has_concrete = bool(_CONCRETE_TARGET.search(lower))

    return IntentResult(
        has_writer_verb=bool(_PROSE_RE.search(lower)),
        has_build_phrase=bool(_BUILD_PHRASE_RE.search(lower)),
        has_build_keyword=bool(_BUILD_KEYWORD_RE.search(lower)),
        has_iterative_keyword=bool(_ITERATIVE_KEYWORD_RE.search(lower)),
        has_affirmation=bool(_AFFIRMATION_RE.match(lower)),
        has_schedule_phrase=bool(_TEMPORAL_RE.search(lower)),
        has_audit_phrase=bool(_AUDIT_RE.search(lower)),
        has_diagnostic_phrase=bool(_DIAGNOSTIC_RE.search(lower)),
        has_notification_phrase=bool(_NOTIFICATION_RE.search(lower)),
        is_about_existing_prose=bool(_OWN_WORK_INQUIRY_RE.search(lower)),
        is_lone_greeting=is_greeting and not has_concrete,
        is_polite_imperative=bool(_POLITE_IMPERATIVE_BUILD.search(lower)),
        is_discussion_question=_is_discussion_question(lower),
        is_suggestion_seeking=any(p.search(lower) for p in _SUGGESTION_PATTERNS),
        is_vague_target=any(p.search(lower) for p in _VAGUE_TARGETS),
    )


def _empty_result() -> IntentResult:
    """Result for empty / whitespace-only input — every field False."""
    return IntentResult(
        has_writer_verb=False,
        has_build_phrase=False,
        has_build_keyword=False,
        has_iterative_keyword=False,
        has_affirmation=False,
        has_schedule_phrase=False,
        has_audit_phrase=False,
        has_diagnostic_phrase=False,
        has_notification_phrase=False,
        is_about_existing_prose=False,
        is_lone_greeting=False,
        is_polite_imperative=False,
        is_discussion_question=False,
        is_suggestion_seeking=False,
        is_vague_target=False,
    )


# ──────────────────────────────────────────────────────────────────────────
# Path A — LLM escalation on regex-ambiguous prompts
# ──────────────────────────────────────────────────────────────────────────
#
# Ships the hybrid direction recorded in
# project_intent_hybrid_direction.md: regex encodes policy and handles
# the unambiguous 80%; the LLM (with the same policy spelled out)
# resolves the ambiguous 20%. Validated by PR #495's benchmark on
# Cerebras llama3.1-8b — the biased-prompt LLM scored 97.6% vs the
# regex's 80.5% on hand-picked ambiguous prompts.
#
# Implementation contract: this function is DEFENSIVE. Any LLM
# failure (timeout, parse error, network) falls back silently to the
# regex result. The chat path must never break because the
# escalation layer hiccupped.


# Canonical LLM prompt for the runtime dispatch decision. Identical
# in shape to the BIASED variant in src.api.intent_benchmark — names
# the policy categories that map to False so the LLM applies the
# existing policy rather than trying to derive it. This module is
# the source of truth; the benchmark imports from here.
LLM_DISPATCH_PROMPT = """\
Decide if a single user message is a CONCRETE CODE-BUILD REQUEST that \
should immediately run a multi-stage code-build pipeline (architect \
→ coder → tester).

Be conservative: a false positive wastes a full pipeline run on prose, \
audit, discussion, schedule, or chat. A false negative just leaves the \
turn in chat — recoverable.

Force dispatch (true) when the user is directing a code/file deliverable \
to be produced now. Don't force dispatch (false) for prose, audit/inspection \
of past output, scope/discussion questions, schedule notifications, \
suggestion-seeking, or vague targets.

If `has_prior_build=true`, iterative edits ("fix the bug", "add a \
toggle") count as build directives. If `has_prior_build=false`, they \
don't — they're chat about something that doesn't exist yet.

has_prior_build={has_prior_build}
message: {prompt}

Return JSON only, no prose: \
{{"force_dispatch": true|false, "confidence": 0-100, "reason": "<≤15 words>"}}\
"""


def llm_escalation_enabled() -> bool:
    """Read ``runtime.intent_llm_escalation`` from config.yaml.

    Default False — Path A is an opt-in enhancement until cross-model
    benchmark data lands. Mirrors the pattern in
    ``loki_planner._streaming_enabled``: failure to load config falls
    back to the safe disabled state.
    """
    try:
        import yaml
        from pathlib import Path
        p = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        if not p.exists():
            return False
        data = yaml.safe_load(p.read_text()) or {}
        runtime_cfg = data.get("runtime") or {}
        return bool(runtime_cfg.get("intent_llm_escalation", False))
    except Exception:
        return False


def _is_ambiguous(intent: IntentResult) -> bool:
    """Decide whether the regex's verdict on this prompt is uncertain
    enough to escalate to the LLM.

    Two signals trigger escalation:

      1. Multiple top-level phrase intents fire simultaneously —
         writer + build, audit + build, notification + build,
         schedule + build, etc. The regex picks one based on veto
         order; the LLM can read the actual deliverable.

      2. Build keyword co-occurs with suggestion-seeking phrasing
         ("got any ideas for an app to build"). The regex's
         suggestion veto handles the obvious cases; this rule
         catches edge ones where build keyword fires without the
         suggestion regex's full set of phrasings.

    Lean toward over-escalation: a wrongly-flagged ambiguous prompt
    just costs an LLM call (~600ms). A wrongly-confident regex
    result wastes a full pipeline run (many seconds, many tokens).
    Cost asymmetry favors more LLM calls.

    Five gaps from PR #498's benchmark were closed in the follow-up
    by loosening atomic regexes rather than adding text awareness
    here: "give me ... ideas" joined ``_SUGGESTION_PATTERNS``,
    "but first" / "first do you" joined ``_DEFERRAL_PHRASES``,
    polite-imperative suppression in ``_is_discussion_question``
    moved to a last-clause check, and "yesterday's runs" joined
    ``_AUDIT_RE``. Those rows now resolve to the correct verdict
    via the regex's own vetoes — no LLM escalation needed.
    """
    phrase_signals = sum([
        intent.has_writer_verb,
        intent.has_build_keyword,
        intent.has_audit_phrase,
        intent.has_notification_phrase,
        intent.has_schedule_phrase,
    ])
    if phrase_signals >= 2:
        return True
    # Build keyword + suggestion phrasing the regex's veto might miss.
    if intent.has_build_keyword and intent.is_suggestion_seeking:
        return True
    return False


# Tolerant JSON extraction — duplicated narrowly from
# intent_benchmark._JSON_RE so production code doesn't depend on a
# benchmark module. If a third caller emerges, lift to a shared
# `_parse_dispatch_json` helper.
import re as _re_local
_DISPATCH_JSON_RE = _re_local.compile(
    r'\{[^{}]*"force_dispatch"\s*:\s*(?:true|false)[^{}]*\}',
    _re_local.DOTALL | _re_local.IGNORECASE,
)


def _parse_dispatch_response(text: str) -> Optional[bool]:
    """Extract the LLM's dispatch verdict. Returns None on any parse
    failure — defensive by design."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _re_local.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = _re_local.sub(r"\s*```\s*$", "", cleaned)
    import json as _json
    try:
        data = _json.loads(cleaned)
    except (ValueError, TypeError):
        match = _DISPATCH_JSON_RE.search(cleaned)
        if not match:
            return None
        try:
            data = _json.loads(match.group())
        except (ValueError, TypeError):
            return None
    if not isinstance(data, dict):
        return None
    fd = data.get("force_dispatch")
    return fd if isinstance(fd, bool) else None


def escalate_runtime_wants_build(
    intent: IntentResult,
    prompt: str,
    *,
    llm,
    has_prior_build: bool = False,
    timeout_s: float = 5.0,
) -> bool:
    """Path A: regex when confident, LLM (policy-aware) on ambiguous.

    Wraps :meth:`IntentResult.runtime_wants_build` with an LLM
    escalation step that fires only when :func:`_is_ambiguous`
    detects conflicting or marginal signals. The LLM sees the
    canonical :data:`LLM_DISPATCH_PROMPT` (the same biased prompt
    that scored 97.6% on the PR #495 benchmark).

    Defensive on failure:
      * LLM call raises → log + return regex verdict
      * LLM call exceeds ``timeout_s`` → log + return regex verdict
      * LLM response is unparseable → return regex verdict

    The chat path must never break because the escalation layer
    hiccupped — the regex result is always a usable fallback.
    """
    base = intent.runtime_wants_build(has_prior_build=has_prior_build)
    if not _is_ambiguous(intent):
        return base
    rendered = LLM_DISPATCH_PROMPT.format(
        has_prior_build=str(has_prior_build).lower(),
        prompt=prompt,
    )
    # Timeout handling: ChatOpenAI / ChatOllama / ChatAnthropic all
    # accept a `timeout` kwarg at construction time, but we can't
    # mutate the caller's llm. Wrap the invoke in a soft watchdog
    # via signal — but signal-based timeouts don't work off the main
    # thread, so use threading.Thread with a join-with-timeout.
    import threading
    result_box: list = [None]
    error_box: list = [None]

    def _invoke() -> None:
        try:
            result_box[0] = llm.invoke(rendered)
        except Exception as exc:
            error_box[0] = exc

    t = threading.Thread(target=_invoke, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        print(
            f"⚠️ [intent] LLM dispatch escalation timed out after "
            f"{timeout_s:.1f}s; falling back to regex"
        )
        return base
    if error_box[0] is not None:
        print(
            f"⚠️ [intent] LLM dispatch escalation failed "
            f"({type(error_box[0]).__name__}); falling back to regex"
        )
        return base
    response = result_box[0]
    raw = (getattr(response, "content", None) or str(response)).strip()
    verdict = _parse_dispatch_response(raw)
    if verdict is None:
        print(
            "⚠️ [intent] LLM dispatch escalation returned unparseable "
            "JSON; falling back to regex"
        )
        return base
    return verdict
