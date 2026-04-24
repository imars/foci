"""Regression tests for the Lisp coder-prompt variant.

Failure mode this test guards against: the coder has a new target-
language toggle (AgentState.language). When set to "lisp", the
coder is supposed to prepend the bottom-up Lisp guidance block from
coder.yaml:lisp_prompt to the initial and incremental prompts. The
block is experimental — Loki keeps the default pipeline alongside
it — but the whole experiment only earns its keep if we can prove
the Lisp prompt actually reaches the LLM when requested, AND that
language-unspecified tasks remain exactly as they were.

These are pure-Python assertions on the prompt-builder output; no
LLM calls. They mirror the regression shape used in
tests/test_loki_planner_voice.py for the voice persona.
"""
import pytest


# ── pure helpers ──────────────────────────────────────────────────


def test_lisp_prompt_is_loaded_from_coder_yaml():
    """coder.py must load the lisp_prompt key from coder.yaml into a
    module-level LISP_PROMPT constant. If coder.yaml is refactored
    or the key renamed, this fails loud — otherwise a broken
    pipeline would silently degrade to no language guidance."""
    from src.agents import coder as coder_mod
    assert hasattr(coder_mod, "LISP_PROMPT"), (
        "coder module missing LISP_PROMPT constant — lisp_prompt "
        "key in coder.yaml was not loaded"
    )
    block = coder_mod.LISP_PROMPT
    assert block, "LISP_PROMPT is empty — coder.yaml:lisp_prompt absent or empty"
    # Distinctive markers from the prompt body.
    assert "Lisp" in block
    assert "Common Lisp" in block
    assert "bottom-up" in block.lower() or "build from primitives" in block.lower()


def test_language_guidance_returns_lisp_block_for_lisp():
    """_language_guidance is the single switch point: language="lisp"
    gets the Lisp block; anything else gets empty string. This is the
    contract every prompt builder depends on."""
    from src.agents.coder import _language_guidance, LISP_PROMPT
    assert _language_guidance("lisp") == LISP_PROMPT
    # Case-insensitive — user might phrase it "Lisp" or "LISP".
    assert _language_guidance("Lisp") == LISP_PROMPT
    assert _language_guidance("LISP") == LISP_PROMPT


def test_language_guidance_returns_empty_for_none_and_unknown():
    """Default path: language=None means no language guidance — the
    coder's existing file-extension-based detection takes over,
    unchanged from pre-upgrade behaviour. Unknown languages also
    return empty; we add them one at a time if/when the Lisp
    experiment proves itself."""
    from src.agents.coder import _language_guidance
    assert _language_guidance(None) == ""
    assert _language_guidance("") == ""
    # Unknown language — no silent crash, just no guidance.
    assert _language_guidance("python") == ""
    assert _language_guidance("rust") == ""
    assert _language_guidance("klingon") == ""


# ── prompt builder integration ────────────────────────────────────
# The builders are instance methods but don't depend on LLM wiring.
# A bare __new__'d CoderAgent avoids the full __init__ side effects.


@pytest.fixture
def bare_coder():
    from src.agents import coder as coder_mod
    return coder_mod.CoderAgent.__new__(coder_mod.CoderAgent)


def test_initial_prompt_includes_lisp_block_when_language_is_lisp(bare_coder):
    """_build_initial_prompt(..., language="lisp") must weave the
    Lisp block into the prompt the LLM sees. Anchor on multiple
    distinctive fragments so a broken-but-still-substring-y refactor
    fails visibly."""
    prompt = bare_coder._build_initial_prompt(
        user_request="solve tic-tac-toe",
        target_filename="game.lisp",
        current_step=None,
        research_context="",
        language="lisp",
    )
    # Distinctive fragments from the lisp_prompt body.
    assert "TARGET LANGUAGE: Lisp family" in prompt, (
        "initial prompt missing the Lisp target-language header — "
        "language routing regressed"
    )
    assert "Common Lisp" in prompt
    assert "bottom-up" in prompt.lower() or "build from primitives" in prompt.lower()
    # And the original task content is still there — the block is
    # additive, not substitutive.
    assert "solve tic-tac-toe" in prompt
    assert "game.lisp" in prompt


def test_initial_prompt_omits_lisp_block_when_language_is_none(bare_coder):
    """Default path regression — language=None (or omitted) must
    produce a prompt byte-identical in content to the pre-upgrade
    behaviour. Specifically, NONE of the Lisp block's distinctive
    fragments may appear. Protects every existing Python/HTML/LaTeX
    task from persona bleed."""
    prompt = bare_coder._build_initial_prompt(
        user_request="build a calculator",
        target_filename="calc.html",
        current_step=None,
        research_context="",
        language=None,
    )
    assert "TARGET LANGUAGE: Lisp family" not in prompt
    assert "Common Lisp" not in prompt
    # Task content still there.
    assert "build a calculator" in prompt
    assert "calc.html" in prompt


def test_initial_prompt_default_argument_omits_lisp(bare_coder):
    """Belt-and-braces: callers that don't pass `language` at all
    must behave identically to callers that pass language=None.
    Guards against a future refactor that defaults language to
    something other than None."""
    prompt = bare_coder._build_initial_prompt(
        user_request="parse csv",
        target_filename="parser.py",
        current_step=None,
        research_context="",
        # no language kwarg
    )
    assert "TARGET LANGUAGE: Lisp family" not in prompt


def test_incremental_prompt_includes_lisp_block_when_language_is_lisp(bare_coder):
    """Same guarantee as the initial-prompt path, but for the
    feedback-driven refinement loop. Without this, a Lisp build
    would get the bottom-up guidance on turn 1 and lose it on
    every tester-feedback retry — tester would converge the
    output back toward the coder's default style, silently."""
    prompt = bare_coder._build_incremental_prompt(
        user_request="fix edge cases",
        target_filename="game.lisp",
        existing_code="(defun win? (board) ...)",
        tester_feedback="missing draw detection",
        current_step=None,
        research_context="",
        language="lisp",
    )
    assert "TARGET LANGUAGE: Lisp family" in prompt
    assert "Common Lisp" in prompt
    # Tester feedback still flows through unchanged.
    assert "missing draw detection" in prompt
    assert "(defun win? (board)" in prompt


def test_language_is_strictly_per_task_no_simplememory_fallback():
    """Observed during PR #371 live test (2026-04-20): an HTML build
    submitted right after a Lisp build inherited `language=lisp` via
    a SimpleMemory fallback (copied from the model_preference /
    coding_mode pattern). File-extension detection rescued the
    output, but the leak is real — smaller models would follow the
    inherited Lisp block and produce broken HTML. The fix: language
    reads state.get("language") DIRECTLY, with no singleton-memory
    fallback. This test asserts that even when SimpleMemory holds a
    stale `task_language`, a fresh task with no state.language is
    NOT contaminated."""
    from src.memory.simple_memory import SimpleMemory
    from src.agents import coder as coder_mod
    import inspect
    # Stale memory: previous task set language=lisp.
    mem = SimpleMemory()
    mem.set("task_language", "lisp")
    try:
        # Read the coder source and check the resolution site. A
        # refactor that re-introduces `_mem.get("task_language")`
        # brings the bug back — fail loud if that string appears in
        # the source anywhere after the preferences-resolution
        # comment.
        src = inspect.getsource(coder_mod)
        assert 'mem.get("task_language")' not in src, (
            "coder.py re-introduced SimpleMemory fallback for "
            "language — this will cause cross-task leak where an "
            "HTML build after a Lisp build inherits language=lisp"
        )
        assert '_mem.get("task_language")' not in src, (
            "coder.py re-introduced SimpleMemory fallback for "
            "language (under _mem alias)"
        )
    finally:
        # Leave memory clean for subsequent tests.
        mem.set("task_language", None)


def test_runtime_wrapper_does_not_persist_language_to_singleton_memory():
    """Mirror of the no-cross-task invariant on the write side:
    runtime_wrapper must NOT call self.memory.set("task_language",
    ...) — that write is what made the fallback dangerous in the
    first place. Belt-and-braces: even if the coder.py read site
    regrows the fallback, the write side being absent means the key
    stays unset and the fallback returns None. Both sites need to
    regress for the bug to come back."""
    from src.api import runtime_wrapper as rw
    import inspect
    src = inspect.getsource(rw)
    # Deliberately-not-persisted guard: the string must not appear.
    assert 'memory.set("task_language"' not in src, (
        "runtime_wrapper.py is persisting language to the singleton "
        "memory — this reintroduces the cross-task leak bug from "
        "PR #371 live testing"
    )


def test_incremental_prompt_omits_lisp_block_when_language_is_none(bare_coder):
    """Regression mirror of the initial-prompt default path."""
    prompt = bare_coder._build_incremental_prompt(
        user_request="fix typo",
        target_filename="app.py",
        existing_code="def foo(): pass",
        tester_feedback="rename foo to bar",
        current_step=None,
        research_context="",
        language=None,
    )
    assert "TARGET LANGUAGE: Lisp family" not in prompt
    assert "rename foo to bar" in prompt
