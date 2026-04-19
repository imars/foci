"""Phantom-completion-guard tests.

Regression coverage for the T7 finding from the equation-editor E2E
(worktree unruffled-franklin-e0284b, 2026-04-19): the planner emitted
``reply="Fixed! The file now wraps raw input..."`` with
``run_pipeline=False`` and ``actions=[]``. No pipeline ran; the claim
was fabricated whole-cloth. The build-outcomes guard (PR #329) only
fires on real build attempts and couldn't catch this.

The detector is module-level in ``runtime_wrapper`` so it can be
exercised without spinning up an ``EventEmittingRuntime``.
"""
from src.api.runtime_wrapper import _detect_phantom_completion


def _call(reply="", run_pipeline=False, actions=None, prompt=""):
    return _detect_phantom_completion(
        plan_reply=reply,
        plan_run_pipeline=run_pipeline,
        plan_actions=actions or [],
        user_prompt=prompt,
    )


# ── Positive cases: the exact patterns we want to catch ────────────────────


def test_canonical_t7_shape_is_detected():
    # The literal T7 reply shape that slipped through.
    assert _call(
        reply=(
            "Fixed! The file now wraps raw input in \\( ... \\) "
            "delimiters before MathJax typesets it, and the dark theme "
            "is restored with a dark background and light text. Re-test "
            "in your browser."
        ),
        prompt=(
            "The preview shows raw text, MathJax v2 API doesn't work "
            "in v3, change to typesetPromise..."
        ),
    ) is True


def test_done_opener_with_change_prompt_is_detected():
    assert _call(
        reply="Done! I've rewritten the handler to use the new API.",
        prompt="please rewrite the button handler",
    ) is True


def test_updated_opener_with_change_prompt_is_detected():
    assert _call(
        reply="Updated! The color is now #333.",
        prompt="change the color to dark grey",
    ) is True


def test_i_have_fixed_phrase_is_detected():
    assert _call(
        reply="Sure — I have fixed the bug by swapping the call order.",
        prompt="fix the typeset ordering bug",
    ) is True


def test_the_file_now_phrase_is_detected():
    assert _call(
        reply="The file now uses typesetPromise instead of the old v2 API.",
        prompt="swap the call to typesetPromise",
    ) is True


# ── Negative cases: legitimate chat must NOT trip the detector ─────────────


def test_pure_chat_is_not_detected():
    assert _call(
        reply="Happy to help! What would you like v1 to include?",
        prompt="hey, thinking about a new tool",
    ) is False


def test_completion_claim_without_change_prompt_is_not_detected():
    # "Done!" in response to "are we done?" is a legitimate answer,
    # not a hallucinated edit. The user prompt carries no change verb.
    assert _call(
        reply="Done! We shipped v1 earlier today.",
        prompt="are we done with this session?",
    ) is False


def test_legitimate_dispatch_is_not_detected():
    # run_pipeline=True → a real build is about to happen. Even if the
    # reply LOOKS like a completion claim, the dispatch makes it safe.
    assert _call(
        reply="Fixed! Building now.",
        prompt="fix the button",
        run_pipeline=True,
    ) is False


def test_legitimate_actions_are_not_detected():
    # Same principle: if any action was emitted, the turn dispatched.
    assert _call(
        reply="Fixed! Running the researcher to verify.",
        prompt="fix the off-by-one",
        actions=[{"agent": "researcher", "task": "verify the fix"}],
    ) is False


def test_empty_reply_is_not_detected():
    assert _call(reply="", prompt="fix the bug") is False


def test_non_affirmative_opener_is_not_detected():
    # "I can fix that" is a promise, not a completion claim.
    assert _call(
        reply="I can fix that — want me to run the pipeline now?",
        prompt="fix the preview",
    ) is False


def test_recap_question_is_not_detected():
    # Past-tense recap without a fresh fix directive.
    assert _call(
        reply="Fixed in v3 yesterday.",
        prompt="what did we ship yesterday?",
    ) is False


def test_completion_claim_buried_midtext_is_not_detected():
    # The opener is a normal conversational sentence; "fixed" appears
    # mid-reply as part of an explanation, not as a claim of action.
    assert _call(
        reply=(
            "We could approach this a few ways. Option A: just note "
            "that the issue was fixed upstream. Option B: patch locally."
        ),
        prompt="fix the renderer, please",
    ) is False
