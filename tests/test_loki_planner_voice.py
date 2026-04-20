"""Tests locking in the trickster-voice injection into Loki's planner
prompt.

Failure mode this test guards against: the Heimdall M0 live smoke
produced replies like "Welcome to Loki! What would you like to do
today?" — flat, generic-bot register, directly contradicting
Loki.yaml's `voice.never` list. The writer path loads voice.yaml
identity files into its prompt; the planner (which generates the
conversational reply string on every user turn) did not. This test
asserts the planner now prepends the active voice's identity block
to the system prompt so the LLM has the same voice context the
writer has.

The LLM itself is mocked — we can't deterministically assert on
generated natural language. What we CAN lock in is that the prompt
sent to the LLM contains voice markers drawn from
voices/loki/voice.yaml → identity_files, and that it carries an
explicit don't-use-corporate-filler instruction. If a future change
drops that injection, this test fails loud.
"""
import pytest


class _StubResponse:
    def __init__(self, text: str):
        self.content = text
        self.usage_metadata = {}


class _CapturingLLM:
    """LLM stub that records the prompt passed to invoke()."""
    model_name = "test"

    def __init__(self, reply_json: str = '{"reply": "hi"}'):
        self._reply = reply_json
        self.last_prompt: str = ""

    def invoke(self, prompt):
        self.last_prompt = prompt
        return _StubResponse(self._reply)


@pytest.fixture(autouse=True)
def _clear_persona_cache():
    """Planner caches the persona block by mtime — drop it between
    tests so one test's voice load doesn't mask another test's path."""
    from src.api import loki_planner as lp
    lp._persona_cache.clear()
    yield
    lp._persona_cache.clear()


def _run_plan(user_prompt: str = "hi",
              voice: str | None = "loki") -> _CapturingLLM:
    """Run plan() with persona injection opted in by default. Tests
    that want the bare SYSTEM_PROMPT pass voice=None explicitly."""
    from src.api import loki_planner as lp
    llm = _CapturingLLM()
    lp.plan(
        user_prompt=user_prompt, conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm, voice=voice,
    )
    return llm


# ── the strict lock-in ──────────────────────────────────────────────

def test_planner_prompt_includes_voice_identity_markers():
    """Prompt must carry distinctive tokens from Loki.yaml + önd.yaml.

    These are specific enough that a planner that skipped voice
    injection couldn't plausibly contain them. "trickster" is from
    Loki.yaml archetype; "dry wit" is from önd.yaml humor.style.
    """
    llm = _run_plan()
    assert llm.last_prompt, "plan() didn't invoke the LLM"
    prompt = llm.last_prompt
    # Loki.yaml markers — archetype + origin.
    assert "trickster" in prompt.lower(), (
        "planner prompt is missing the trickster archetype from "
        "Loki.yaml — voice injection probably regressed"
    )
    # önd.yaml markers — the humor block uses this phrase verbatim.
    assert "dry wit" in prompt.lower(), (
        "planner prompt is missing önd.yaml's humor register"
    )


def test_planner_prompt_carries_never_list_guidance():
    """The voice.never list (Loki.yaml) calls out "sycophantic
    openers" and "corporate filler" — the preamble must either
    surface that list or explicitly steer away from bot-register
    greetings so the LLM has instruction-level grounding, not just
    tone examples."""
    llm = _run_plan()
    p = llm.last_prompt.lower()
    # The raw never-list entry from Loki.yaml.
    assert "sycophantic openers" in p
    # The preamble's explicit anti-bot-filler guidance — this is
    # the sentence that tells the LLM NOT to emit
    # "What would you like to do today?".
    assert "corporate-bot filler" in p or "what would you like to do" in p


def test_planner_prompt_rejects_welcome_boilerplate_explicitly():
    """Regression for the Heimdall M0 smoke: "Welcome to Loki!" was
    emitted on /start. The preamble must name this specific phrase
    as a don't so future LLMs can't claim they weren't told."""
    llm = _run_plan(user_prompt="/start")
    assert "Welcome to" in llm.last_prompt, (
        "preamble should mention the exact boilerplate to avoid — "
        "naming it is what distinguishes 'don't be generic' from "
        "'here's what generic looks like, don't do that'"
    )


def test_planner_prompt_bans_help_desk_question_tail():
    """Follow-up smoke (post-voice-injection iteration): the first
    live reply landed the mythic register but still ended with
    "What task should I tackle first?" — a support-ticket tail that
    begs for work instead of inviting it. The preamble names this
    specific phrase and the don't-end-with-a-help-desk-question rule
    so the LLM can't fall back into it."""
    p = _run_plan().last_prompt
    assert "What task should I tackle first?" in p
    assert "help-desk question" in p


def test_planner_prompt_bans_self_declared_mythology():
    """Second-smoke calibration: "I'm a master of chaos" appeared in
    a live reply — the LLM announcing the archetype instead of
    embodying it. The preamble now names this specific costume-y
    phrase and the show-don't-announce rule so the LLM lets the
    reply DO the trickery instead of labelling itself."""
    p = _run_plan().last_prompt
    assert "master of chaos" in p
    assert "Show, don't announce" in p or "show, don't announce" in p.lower()


def test_planner_prompt_teaches_banter_detection():
    """Third-smoke regression: Ian teased ("your mother is a
    Giant") and Loki responded with security-ops procedural
    ("I've noted your concern, I'll keep an eye out for any
    signs of Giant interest") — the LLM took the jab sincerely
    instead of parrying it. The preamble now names task-receipt
    register as the specific anti-pattern and names playful-jab
    examples the LLM should recognise."""
    p = _run_plan().last_prompt
    # The specific banned phrase from the live regression.
    assert "I've noted your concern" in p
    # The positive direction — "parry" is the instruction word.
    assert "parry" in p.lower()
    # Biographical-not-decoration rule, so Loki owns Laufey as kin.
    assert "Laufey" in p


# ── orchestration must still work ──────────────────────────────────

def test_voice_injection_does_not_break_orchestration_rules():
    """The entire SYSTEM_PROMPT — agent list, proactivity rules,
    run_pipeline guidance — must still be in the prompt. A
    well-meaning refactor that prepended persona but truncated
    SYSTEM_PROMPT would pass the voice checks above while silently
    breaking routing."""
    llm = _run_plan()
    p = llm.last_prompt
    # Anchors from the orchestration half of the prompt.
    assert "Available agents you can dispatch" in p
    assert "run_pipeline" in p
    assert "Proactivity levels" in p


def test_planner_degrades_gracefully_when_voice_unloadable(monkeypatch):
    """Voice load failure must NOT break the planner — fall back to
    bare SYSTEM_PROMPT. Guards against a future voices/ refactor
    taking conversational replies offline entirely."""
    from src.api import loki_planner as lp

    def _boom(_name: str = "loki") -> str:
        return ""  # simulate load failure → empty block

    monkeypatch.setattr(lp, "_load_voice_persona", _boom)
    llm = _CapturingLLM()
    plan_obj = lp.plan(
        user_prompt="hi", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm, voice="loki",
    )
    # Planner still ran, returned a plan, and the prompt is the bare
    # SYSTEM_PROMPT (no persona markers, but orchestration intact).
    assert plan_obj.reply == "hi"
    assert "Available agents you can dispatch" in llm.last_prompt
    assert "trickster" not in llm.last_prompt.lower()


# ── caller opt-in semantics ─────────────────────────────────────────

def test_voice_injection_is_opt_in_default_off():
    """Default voice=None means NO persona injection. Callers that
    don't render the reply to a human (background introspection,
    tests, future non-conversational uses) shouldn't pay the token
    cost or risk the persona bleeding into orchestration decisions.
    """
    llm = _run_plan(voice=None)
    p = llm.last_prompt.lower()
    # Orchestration prompt still present.
    assert "available agents you can dispatch" in p
    # No persona markers — bare prompt.
    assert "trickster" not in p
    assert "dry wit" not in p
    assert "corporate-bot filler" not in p


def test_voice_parameter_selects_voice_by_name(monkeypatch):
    """The voice string is passed through verbatim to the loader, so
    alternate voices (a user's custom persona, future personas for
    other channels) can be selected per-call."""
    from src.api import loki_planner as lp
    seen: dict[str, str] = {}

    def _spy(name: str = "loki") -> str:
        seen["name"] = name
        return f"[PERSONA:{name}]\n"

    monkeypatch.setattr(lp, "_load_voice_persona", _spy)
    llm = _CapturingLLM()
    lp.plan(
        user_prompt="hi", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm, voice="some-other-voice",
    )
    assert seen.get("name") == "some-other-voice"
    assert "[PERSONA:some-other-voice]" in llm.last_prompt
