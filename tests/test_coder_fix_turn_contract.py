"""P1 regression tests: fix-turn tool-layer contract.

Covers the three guarantees from
``docs/design/per_concept_sub_projects.md §6.5`` Priority 1:

1. In fix turns (tester feedback or conversational user-directive with
   an existing file), the coder emits surgical ``edit_file``-style
   edits rather than a full-file rewrite.
2. The uniqueness error from ``EditingSkill.edit_file`` is raised when
   ``old_string`` appears more than once and ``replace_all`` is not set.
3. Read-before-Edit is enforced: ``edit_file`` refuses to mutate a path
   the current turn has not read via ``read_file`` / ``mark_read``.

These tests are pure unit tests — no LLM is invoked; stubs stand in so
we can assert the coder's control flow directly.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents import coder as coder_mod
from src.agents.coder import CoderAgent
from src.skills.editing_skill import EditingSkill, EditError, EditMatchError


# ---------------------------------------------------------------------------
# Stubs — minimal LLM + coder construction that skips network / config
# ---------------------------------------------------------------------------


class _StubResponse:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


class _StubLLM:
    def __init__(self, payload: str):
        self._payload = payload
        self.calls: list[str] = []

    def invoke(self, prompt, **kw):
        self.calls.append(prompt)
        return _StubResponse(self._payload)

    def bind_tools(self, _tools):
        return self


def _make_coder(payload: str = '{"edits": []}') -> CoderAgent:
    """Construct a CoderAgent without touching the real LLM factory."""
    class _FakeCoder(CoderAgent):
        def __init__(self_inner):
            self_inner.llm = _StubLLM(payload)
            from src.skills.file_skill import get_file_skill
            self_inner.file_skill = get_file_skill()
            self_inner.config = coder_mod._BOOTSTRAP
            self_inner.model_selector = None
            self_inner.signal_bus = None
            self_inner.max_attempts = 1
            self_inner.memory = None
            self_inner.chain = None
            self_inner.tools = []

    return _FakeCoder()


# ---------------------------------------------------------------------------
# 1. Fix-turn emits Edit, not Write
# ---------------------------------------------------------------------------


def test_fix_turn_applies_surgical_edit_and_does_not_rewrite_file(tmp_path):
    """Conversational fix turn: the coder's in-memory edit splice produces
    a narrowly-scoped change. We assert adjacent bytes are untouched —
    the conv2/3/4 regression pathology was "every byte rewritten" even
    on a one-line fix.
    """
    coder = _make_coder(payload=json.dumps({"edits": [
        {"old_string": "MathJax.typeset()",
         "new_string": "MathJax.typesetPromise([preview])"}
    ]}))
    original = (
        "<!doctype html><html><head><style>body{background:#111;color:#eee;}"
        "</style></head><body><textarea id=src></textarea>"
        "<div id=preview></div><script>const input=document.getElementById('src');"
        "const preview=document.getElementById('preview');"
        "input.addEventListener('input',()=>{preview.innerHTML=input.value;"
        "MathJax.typeset();});</script></body></html>"
    )

    edited, applied, err = coder._apply_edits_in_memory(
        existing_code=original,
        target_filename="equation-solver.html",
        instruction="user directive",
        llm=coder.llm,
    )

    assert err is None, f"unexpected error: {err}"
    assert edited is not None
    # Dark theme, textarea wiring, and preview.innerHTML line MUST still
    # be present after the surgical edit — these are the bits conv2/3/4
    # saw dropped by full-file rewrites.
    assert "background:#111" in edited
    assert "<textarea id=src>" in edited
    assert "preview.innerHTML=input.value" in edited
    # The requested change landed.
    assert "MathJax.typesetPromise([preview])" in edited
    assert "MathJax.typeset()" not in edited
    # The byte delta is small relative to the file — i.e. this is an
    # edit, not a rewrite.
    assert abs(len(edited) - len(original)) < 80


def test_fix_turn_rejects_ambiguous_old_string_uniqueness(tmp_path):
    """When the model asks to replace a non-unique snippet without
    ``replace_all``, ``_apply_edits_in_memory`` aborts and preserves
    the file. This mirrors Claude Code's Edit tool contract.
    """
    coder = _make_coder(payload=json.dumps({"edits": [
        {"old_string": "const x", "new_string": "let x"}
    ]}))
    code = "const x = 1;\nconst x = 2;\n"

    edited, applied, err = coder._apply_edits_in_memory(
        existing_code=code,
        target_filename="ambiguous.js",
        instruction="rename",
        llm=coder.llm,
    )
    assert edited is None
    assert applied == []
    assert err is not None
    assert "2 times" in err or "appears 2" in err


# ---------------------------------------------------------------------------
# 2. EditingSkill Read-before-Edit gate
# ---------------------------------------------------------------------------


def test_read_before_edit_gate_refuses_unread_file(tmp_path):
    skill = EditingSkill()
    p = tmp_path / "a.py"
    p.write_text("return 1\n")

    skill.begin_turn(require_read=True)
    try:
        with pytest.raises(EditError) as exc:
            skill.edit_file(str(p), "return 1", "return 2")
        assert "Read-before-Edit" in str(exc.value)
    finally:
        skill.end_turn()
    # File untouched.
    assert p.read_text() == "return 1\n"


def test_read_before_edit_gate_allows_edit_after_read(tmp_path):
    skill = EditingSkill()
    p = tmp_path / "a.py"
    p.write_text("return 1\n")

    skill.begin_turn(require_read=True)
    try:
        # read_file auto-marks.
        out = skill.read_file(str(p))
        assert "return 1" in out
        res = skill.edit_file(str(p), "return 1", "return 2")
        assert res["ok"] is True
        assert p.read_text() == "return 2\n"
    finally:
        skill.end_turn()


def test_read_before_edit_gate_off_by_default(tmp_path):
    """Callers outside fix-turn mode don't pay any Read-before-Edit
    cost — the gate must be opt-in via ``begin_turn`` so existing
    pipeline code and tests retain historical behaviour.
    """
    skill = EditingSkill()
    p = tmp_path / "a.py"
    p.write_text("return 1\n")

    # No begin_turn call — gate is off.
    res = skill.edit_file(str(p), "return 1", "return 2")
    assert res["ok"] is True
    assert p.read_text() == "return 2\n"


def test_mark_read_satisfies_gate_without_reading_from_disk(tmp_path):
    """The coder runtime already holds the file contents in memory via
    ``_read_existing_file``. It calls ``mark_read`` to symbolically
    register the read for the gate — that must be sufficient so we
    don't double-read on every fix turn.
    """
    skill = EditingSkill()
    p = tmp_path / "a.py"
    p.write_text("return 1\n")

    skill.begin_turn(require_read=True)
    try:
        skill.mark_read(p)
        res = skill.edit_file(str(p), "return 1", "return 2")
        assert res["ok"] is True
    finally:
        skill.end_turn()


# ---------------------------------------------------------------------------
# 3. _apply_edits_in_memory honours the gate when a skill is passed
# ---------------------------------------------------------------------------


def test_apply_edits_in_memory_honours_read_before_edit_gate(tmp_path):
    coder = _make_coder(payload=json.dumps({"edits": [
        {"old_string": "A", "new_string": "B"}
    ]}))
    skill = EditingSkill()
    skill.begin_turn(require_read=True)
    try:
        # Gate active but no read recorded → must refuse before any LLM call.
        edited, applied, err = coder._apply_edits_in_memory(
            existing_code="A",
            target_filename=str(tmp_path / "unread.txt"),
            instruction="swap",
            llm=coder.llm,
            editing_skill=skill,
            read_path=str(tmp_path / "unread.txt"),
        )
        assert edited is None
        assert applied == []
        assert err is not None
        assert "Read-before-Edit" in err
        # The LLM must not have been called — the gate fails closed
        # before we burn a model round-trip on a doomed edit.
        assert coder.llm.calls == []
    finally:
        skill.end_turn()


def test_fix_turn_tool_mode_exhaustion_preserves_file_no_rewrite(
    tmp_path, monkeypatch
):
    """End-to-end fix-turn contract: when tool mode exhausts its attempts,
    the coder must return without rewriting the file. Previously this
    fell through to ``_build_incremental_prompt`` and produced a
    full-file replacement that dropped adjacent code (the exact conv2/3/4
    pathology).
    """
    import asyncio
    from langchain_core.messages import HumanMessage

    coder = _make_coder(payload="not-json — tool mode will always fail")

    # Chain.ainvoke is called first; make it a no-op that returns no
    # tool_calls so the flow proceeds to the Mode-2/Mode-3 selection.
    async def _chain_noop(*args, **kwargs):
        return _StubResponse("ignored")

    coder.chain = type("C", (), {"ainvoke": staticmethod(_chain_noop)})()

    # Seed the "existing file" the coder will find via _read_existing_file.
    # Redirect file reads to a tmp_path-backed out tree.
    original_slug = "eqed"
    version = 1
    out_dir = tmp_path / "out" / original_slug / f"v{version}"
    out_dir.mkdir(parents=True)
    existing = (
        "<!doctype html><html><head><style>body{background:#111;}"
        "</style></head><body><textarea id=src></textarea>"
        "<div id=preview></div><script>/*wiring*/</script></body></html>"
    )
    target = "equation-solver.html"
    (out_dir / target).write_text(existing)

    monkeypatch.chdir(tmp_path)

    # Force tool-mode attempts to fail deterministically so the
    # exhaustion branch fires.
    def _always_fail(*_a, **_kw):
        return None, [], "forced-failure: tool mode could not converge"

    monkeypatch.setattr(coder, "_apply_edits_in_memory", _always_fail)

    # Capture any attempt to write through file_skill — if full-file
    # rewrite fall-through fires, write_file would be called.
    writes: list[tuple[str, str]] = []
    original_write = coder.file_skill.write_file

    def _spy_write(filename, content, directory="out"):
        writes.append((filename, content))
        return original_write(filename=filename, content=content, directory=directory)

    monkeypatch.setattr(coder.file_skill, "write_file", _spy_write)

    state = {
        "messages": [HumanMessage(content=(
            f"Target filename: {target}\n"
            f"USER REQUEST: fix MathJax typesetting\n"
            f"Task: fix MathJax typesetting"
        ))],
        "task_slug": original_slug,
        "output_version": version,
        "iterative_refinement": True,
        "current_model": "__cerebras__",
    }

    result = asyncio.run(coder.code(state))

    # Contract: fix-turn exhaustion preserves the file. No write.
    assert writes == [], (
        f"fix-turn contract violated — a full-file rewrite was attempted "
        f"despite tool mode exhaustion: {writes}"
    )
    # File on disk is byte-identical to what we seeded.
    assert (out_dir / target).read_text() == existing
    # Tester handoff still happens so the loop progresses.
    assert result.get("next") == "tester"
    summary = result["messages"][-1].content
    assert "surgical edit failed" in summary
    assert "preserved" in summary


def test_apply_edits_in_memory_proceeds_after_mark_read(tmp_path):
    coder = _make_coder(payload=json.dumps({"edits": [
        {"old_string": "A", "new_string": "B"}
    ]}))
    skill = EditingSkill()
    path = str(tmp_path / "read.txt")
    skill.begin_turn(require_read=True)
    try:
        skill.mark_read(path)
        edited, applied, err = coder._apply_edits_in_memory(
            existing_code="A",
            target_filename=path,
            instruction="swap",
            llm=coder.llm,
            editing_skill=skill,
            read_path=path,
        )
        assert err is None
        assert edited == "B"
        assert applied and applied[0]["old"] == "A"
    finally:
        skill.end_turn()
