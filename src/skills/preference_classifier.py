"""Implicit preference recognition from chat (design §2.7).

One classifier pass per user message extracts structured preference
signals and auto-applies them to the project's reactions/preferences
sidecars. Zero-friction: no confirm dialog; attribution surfaces in
the status line; one-click undo rewinds.

Signal classes:

- ``version_pin``  — "v1 was better" → ``set_reaction(kind='like')``
- ``negative``     — "get rid of the Solve button" → ``add_preference(avoid)``
                    or, when anchored on a version, ``set_reaction(kind='dislike')``
- ``feature_preference`` — "keep the dark theme" → ``add_preference(preserve)``
- ``none``         — not a preference utterance; no side effect

The classifier is invoked from the L1 planner after the planner's
main response. Failures are silent — a misread returns ``none`` and
the planner continues unchanged. The user's explicit heart/dislike
clicks remain the authoritative path.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from src.utils.llm_utils import safe_invoke


# Cheap regex prefilter (review finding: classifier ran on every user
# message and added ~300ms to plain chat turns). If the message has
# none of these signal words, the LLM call is skipped — roughly 80% of
# casual turns never reach the classifier. False-negatives (a
# preference expressed without any of these words) are rare enough to
# accept; the user's explicit heart/dislike click remains the
# authoritative path.
_PREFILTER_RE = re.compile(
    r"""(?ix)
    \b(?:
        better | worse | best | worst | prefer | preferred |
        keep | kept | keeping | preserve |
        like | liked | love | loved | nice |
        hate | hated | awful | ugly | bad |
        avoid | remove | drop | lose | dropped |
        revert | rollback | back\s*to |
        don'?t\s+(?:want|like) | get\s+rid |
        v\d+ | version\s*\d+
    )\b
    """
)


def _looks_like_preference(message: str) -> bool:
    """Cheap keyword prefilter. Returns True when the message is
    plausibly a preference utterance worth running the classifier on.
    """
    if not message:
        return False
    return bool(_PREFILTER_RE.search(message))


_CLASSIFY_PROMPT = """\
You classify a single user message for preference signals about a
software project the user is iterating on. Decide one of:

- "version_pin": the user prefers a specific prior version as the base.
  Extract a version number when the user names one ("v1 was better" → 1).
- "negative": the user rejects something — a version, a feature, or a
  stylistic choice. Extract a version number when the user names one
  ("hated v3") or a short feature description when they don't
  ("get rid of the Solve button").
- "feature_preference": the user wants something preserved across
  iterations ("keep the dark theme", "I liked the warmer palette").
  Extract a short feature description.
- "none": the message expresses no persistent preference.

Reply with strict JSON only, no prose. Schema:

{{"class": "version_pin"|"negative"|"feature_preference"|"none",
  "version": <int|null>,
  "feature": "<short noun phrase or null>",
  "confidence": <0.0-1.0>}}

Examples:

User: "v1 was better than what we have now"
Output: {{"class":"version_pin","version":1,"feature":null,"confidence":0.95}}

User: "keep the dark theme, I like it"
Output: {{"class":"feature_preference","version":null,"feature":"dark theme","confidence":0.9}}

User: "get rid of the Solve button"
Output: {{"class":"negative","version":null,"feature":"Solve button","confidence":0.9}}

User: "v3 was awful, don't go back to it"
Output: {{"class":"negative","version":3,"feature":null,"confidence":0.95}}

User: "what time is it?"
Output: {{"class":"none","version":null,"feature":null,"confidence":0.99}}

User message:
{query}

Output:"""


@dataclass
class PreferenceSignal:
    kind: str                       # "version_pin" | "negative" | "feature_preference" | "none"
    version: Optional[int]
    feature: Optional[str]
    confidence: float
    raw_message: str                # stored for status-line attribution


_JSON_FENCE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _parse_classifier_output(raw: str) -> Optional[dict]:
    """Extract a single JSON object from the model's reply.

    The prompt asks for strict JSON but models sometimes wrap it in a
    code fence or prose. We pull the first ``{...}`` span and try that.
    Returns None when the output is unparseable.
    """
    if not raw:
        return None
    raw = raw.strip()
    for candidate in [raw] + _JSON_FENCE.findall(raw):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "class" in parsed:
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def classify_preference(llm,
                        user_message: str,
                        timeout_seconds: int = 8,
                        confidence_threshold: float = 0.6
                        ) -> Optional[PreferenceSignal]:
    """Run the preference classifier over ``user_message``.

    Returns a ``PreferenceSignal`` when the model emits a valid JSON
    response above the confidence threshold; returns ``None`` on
    timeout, parse failure, or low-confidence classification.
    """
    if not user_message or len(user_message.strip()) < 3:
        return None
    if not _looks_like_preference(user_message):
        # Prefilter skipped it — no LLM call at all.
        return None
    prompt = _CLASSIFY_PROMPT.format(query=user_message[:500])
    try:
        response = safe_invoke(llm, prompt, timeout_seconds=timeout_seconds)
    except Exception:
        return None
    parsed = _parse_classifier_output(
        getattr(response, "content", str(response)))
    if parsed is None:
        return None
    kind = parsed.get("class")
    if kind not in ("version_pin", "negative",
                    "feature_preference", "none"):
        return None
    if kind == "none":
        return None
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < confidence_threshold:
        return None
    version = parsed.get("version")
    if version is not None:
        try:
            version = int(version)
        except (TypeError, ValueError):
            version = None
    feature = parsed.get("feature")
    if feature is not None:
        feature = str(feature).strip() or None
    return PreferenceSignal(
        kind=kind,
        version=version,
        feature=feature,
        confidence=confidence,
        raw_message=user_message,
    )


def apply_signal(signal: PreferenceSignal,
                 slug: Optional[str],
                 sub_project: Optional[str] = None,
                 out_root: str = "out") -> Optional[dict]:
    """Auto-apply a recognised signal to the sidecar state.

    Returns a dict describing what was applied (for the status-line
    attribution / undo affordance), or None when no slug was in scope
    or the signal couldn't be applied.

    Result shapes:

    - version_pin:   ``{"action": "like", "version": N, "slug": ...}``
    - negative (v):  ``{"action": "dislike", "version": N, "slug": ...}``
    - negative (feat): ``{"action": "avoid", "feature": ..., "slug": ...}``
    - feature_preference: ``{"action": "preserve", "feature": ..., "slug": ...}``
    """
    if signal is None or signal.kind == "none":
        return None
    if not slug:
        return None
    from src.skills.likes import (add_preference, set_reaction, LIKE, DISLIKE)

    if signal.kind == "version_pin" and signal.version:
        try:
            set_reaction(slug, signal.version, LIKE,
                         sub_project=sub_project,
                         reason=signal.raw_message,
                         out_root=out_root)
            return {"action": "like", "version": signal.version,
                    "slug": slug, "sub_project": sub_project,
                    "reason": signal.raw_message}
        except Exception:
            return None

    if signal.kind == "negative":
        if signal.version:
            try:
                set_reaction(slug, signal.version, DISLIKE,
                             sub_project=sub_project,
                             reason=signal.raw_message,
                             out_root=out_root)
                return {"action": "dislike", "version": signal.version,
                        "slug": slug, "sub_project": sub_project,
                        "reason": signal.raw_message}
            except Exception:
                return None
        if signal.feature:
            add_preference(slug, signal.feature, kind="avoid",
                           sub_project=sub_project, out_root=out_root)
            return {"action": "avoid", "feature": signal.feature,
                    "slug": slug, "sub_project": sub_project}
        return None

    if signal.kind == "feature_preference" and signal.feature:
        add_preference(slug, signal.feature, kind="preserve",
                       sub_project=sub_project, out_root=out_root)
        return {"action": "preserve", "feature": signal.feature,
                "slug": slug, "sub_project": sub_project}

    return None
