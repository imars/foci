"""Sub-project routing (M3) — end-to-end field plumbing tests.

Regression coverage for the M0 post-P1 finding
(docs/design/m0_findings.md §Post-P1): when a prompt names
``out/<app>/<sub>/v<N>/<file>``, the runtime must route the coder at
the nested path so the fix-turn contract (PR #337) sees
``existing_code`` non-empty. Before M3 the runtime pinned only
``task_slug`` to the top-level app and the coder rebuilt
``<app>.html`` from scratch.

Tests here exercise:

1. ``PARuntime.add_task`` pins ``task_slug`` / ``sub_project`` /
   ``target_filename`` / ``output_version`` from the prompt's nested
   path.
2. ``CoderAgent._read_existing_file`` honours ``sub_project`` and
   reads the fixture at MD5 parity with the reference file.
3. ``CoderAgent._resolve_existing_path`` returns the nested path so
   the Read-before-Edit gate registers it correctly.

The tests stub out the LLM provider and the slug-picking LLM so they
run in <1s with no network.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


M0_FIXTURE_SOURCE = Path(__file__).resolve().parent.parent / (
    "docs/design/m0_fixtures/display-tex.html")


@pytest.fixture
def m0_fixture(tmp_path, monkeypatch):
    """Stage the M0 fixture at out/equation-solver/display-tex/v1/."""
    monkeypatch.chdir(tmp_path)
    target_dir = tmp_path / "out" / "equation-solver" / "display-tex" / "v1"
    target_dir.mkdir(parents=True)
    target = target_dir / "display-tex.html"
    target.write_bytes(M0_FIXTURE_SOURCE.read_bytes())
    return tmp_path


def _fixture_md5() -> str:
    return hashlib.md5(M0_FIXTURE_SOURCE.read_bytes()).hexdigest()


@pytest.fixture
def runtime(m0_fixture, monkeypatch):
    """Build a PARuntime whose heavy deps are stubbed.

    We only exercise ``add_task`` (pure state construction) so the
    LLM slug picker, knowledge base, and graph are all stubbed.
    """
    from src.runtime.pa_runtime import PARuntime

    # Short-circuit the slug picker so it can't reach the network.
    # With the sub-project extractor firing first, the slug picker's
    # return value is overwritten — but we still need the method not
    # to error out on missing credentials.
    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: slug_hint or "stub-slug")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension", lambda self, slug: None)
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    # PARuntime's __init__ is heavy; build a plain instance bypass via
    # __new__ and wire only the fields add_task reads.
    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = m0_fixture / "out"
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(return_value={"calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"
    return rt


def test_add_task_pins_sub_project_from_prompt(runtime):
    prompt = (
        "In `out/equation-solver/display-tex/v1/display-tex.html`, "
        "change the displayed LaTeX formula from `E=mc^2` to `a^2+b^2=c^2`. "
        "Leave everything else exactly as-is."
    )
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(prompt)

    assert init_state["task_slug"] == "equation-solver"
    assert init_state["sub_project"] == "display-tex"
    assert init_state["target_filename"] == "display-tex.html"
    # Pinned to the named version so _read_existing_file reads v1 and
    # _write_and_return emits v2 next.
    assert init_state["output_version"] == 1


def test_add_task_without_nested_path_leaves_sub_project_none(runtime):
    # A plain build prompt should not trip sub-project routing.
    prompt = "build me a pomodoro timer in HTML"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(prompt)
    assert init_state["sub_project"] is None
    assert init_state["output_version"] == 0


def test_add_task_pins_explicit_filename_from_prompt(runtime):
    # M2 smoke-test regression (2026-04-20): prompt named display-tex.html
    # but pipeline wrote mathjax-formula-display.html (slug-derived).
    # Expectation: target_filename comes from the user's explicit mention,
    # sub_project stays None (no nested path), and the slug is still
    # whatever _generate_task_slug returns — only the basename overrides.
    prompt = (
        "Build a tiny HTML file named display-tex.html that renders "
        "the LaTeX formula $E=mc^2$ using MathJax."
    )
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(prompt)

    assert init_state["target_filename"] == "display-tex.html"
    # Explicit-filename pin is NOT a sub-project pin and NOT a fix-turn.
    assert init_state["sub_project"] is None
    assert init_state["output_version"] == 0
    assert init_state["iterative_refinement"] is False


def test_add_task_explicit_filename_does_not_fire_for_plain_prompt(runtime):
    # Marker-required: a prompt without "named"/"called"/etc. uses the
    # slug-derived default. Slug stub returns "stub-slug"; ext stub
    # returns ".html" → "stub-slug.html".
    prompt = "make a page that shows the weather"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(prompt)
    assert init_state["target_filename"] == "stub-slug.html"


def test_add_task_explicit_filename_yields_to_nested_path(runtime):
    # Nested-path pin (M3) wins over explicit-filename pin when both
    # appear, because a nested path on disk is a fix-turn signal.
    prompt = (
        "In `out/equation-solver/display-tex/v1/display-tex.html`, "
        "change to a file named OTHER.html"
    )
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(prompt)
    assert init_state["task_slug"] == "equation-solver"
    assert init_state["sub_project"] == "display-tex"
    assert init_state["target_filename"] == "display-tex.html"


def test_add_task_explicit_filename_yields_to_override_param(runtime):
    # sub_project_override / target_filename_override (M1 fan-out)
    # are set by orchestrator callers who already know the target;
    # the prompt-side extractor must not clobber them.
    prompt = "Build an HTML file named whatever.html that does X"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        task_id, init_state = runtime.add_task(
            prompt,
            sub_project_override="home",
            target_filename_override="home.html",
        )
    assert init_state["sub_project"] == "home"
    assert init_state["target_filename"] == "home.html"


def test_coder_read_existing_file_honours_sub_project(m0_fixture):
    """The coder's read path must reach the nested fixture."""
    from src.agents.coder import CoderAgent

    # Build a minimal coder; avoid heavy __init__.
    coder = CoderAgent.__new__(CoderAgent)
    from src.skills.file_skill import FileSkill
    coder.file_skill = FileSkill()

    state = {
        "task_slug": "equation-solver",
        "sub_project": "display-tex",
        "output_version": 1,
    }
    content = coder._read_existing_file("display-tex.html", state)
    assert content is not None
    md5 = hashlib.md5(content.encode("utf-8")).hexdigest()
    assert md5 == _fixture_md5(), (
        "coder read should return the fixture byte-for-byte so the "
        "fix-turn contract's `existing_code` check sees the real file")


def test_coder_resolve_existing_path_honours_sub_project(m0_fixture):
    from src.agents.coder import CoderAgent

    coder = CoderAgent.__new__(CoderAgent)
    state = {
        "task_slug": "equation-solver",
        "sub_project": "display-tex",
        "output_version": 1,
    }
    resolved = coder._resolve_existing_path("display-tex.html", state)
    assert resolved is not None
    # Must end with the nested segment, not the top-level layout.
    parts = resolved.parts
    # Find the "out" anchor so the assertion is cwd-independent.
    out_idx = parts.index("out")
    assert parts[out_idx:out_idx + 5] == (
        "out", "equation-solver", "display-tex", "v1", "display-tex.html")


def test_coder_prefers_state_target_filename_over_message_parsing():
    """M3.1 regression: coder must honour the pinned basename from state.

    Before this fix, ``CoderAgent.code`` derived ``target_filename`` from
    parsing the executor's task_msg (``"Target filename: …"``). In the M0
    scenario the pinned basename was ``display-tex.html`` but the coder
    ended up reading ``equation-solver.html`` (the slug-default) inside
    the sub-project dir — INITIAL BUILD fired, fixture-less, and the
    fix-turn contract couldn't find the right file.

    State is the authoritative source (set by ``add_task``'s sub-project
    routing, by in_place's ``target_files[0]``, or by tester extension
    override). Message parsing stays as a fallback for orchestrators
    that don't populate state.

    We verify the preference logic at the source level — spinning up the
    full async ``code()`` pathway requires an LLM, tools, config, etc.,
    and the leak is a single expression in the function's prologue that
    is trivially regex-grepable.
    """
    import re
    from pathlib import Path as _P
    source = (_P(__file__).resolve().parent.parent
              / "src/agents/coder.py").read_text(encoding="utf-8")
    # Find the target_filename resolution block inside `async def code`.
    in_code_fn = source.split("async def code(self, state:", 1)[-1]
    prologue = in_code_fn[:2000]
    # The pinned-basename win must not be gated on in_place mode.
    assert re.search(
        r"state_filename\s*=\s*state\.get\(['\"]target_filename['\"]\)",
        prologue), (
            "code() must fetch state['target_filename'] unconditionally")
    # And it must be preferred over the ctx value — either via `or`
    # coalesce or an explicit if-set override that isn't gated on mode.
    # (We check "not gated on in_place" by confirming the assignment
    # is not nested in an `if state.get("target_mode") == "in_place"` block.)
    gated = re.search(
        r'if\s+state\.get\(["\']target_mode["\']\)\s*==\s*["\']in_place["\']:'
        r'[\s\S]{0,120}target_filename\s*=\s*state_filename',
        prologue)
    assert not gated, (
        "pinned-basename win must apply in sandbox mode too — "
        "M3.1 scenario has target_mode=None and needs the pinned "
        "display-tex.html from add_task, not the slug default")


def test_coder_read_missing_sub_project_fallback(m0_fixture):
    """Without sub_project set, the coder reads from the top-level layout.

    Regression guard: the M3 helper must NOT change the behaviour of
    unsplit top-level projects. A state without sub_project has to
    read from out/<slug>/v<N>/<file> exactly as before.
    """
    from src.agents.coder import CoderAgent

    coder = CoderAgent.__new__(CoderAgent)
    from src.skills.file_skill import FileSkill
    coder.file_skill = FileSkill()

    # Stage a top-level file.
    top = m0_fixture / "out" / "flat-app" / "v1"
    top.mkdir(parents=True)
    (top / "flat-app.html").write_text(
        "<html>" + "x" * 80 + "</html>", encoding="utf-8")

    state = {
        "task_slug": "flat-app",
        "sub_project": None,
        "output_version": 1,
    }
    content = coder._read_existing_file("flat-app.html", state)
    assert content is not None
    assert "xxx" in content


def test_tester_honours_sub_project(m0_fixture):
    """Routing audit row 1: tester path construction must honour sub_project.

    Before the fix, TesterAgent built ``out/<task_slug>/v<N>/`` with
    no sub-project segment, so every sub-project run's tester said
    "file does not exist" and looped the coder back with a
    false-negative verdict. The M0 post-M3.1 re-read "worked" only
    because the coder's surgical edit had already landed — the
    tester's verdict was incidental.
    """
    from src.agents.tester import TesterAgent

    tester = TesterAgent.__new__(TesterAgent)
    tester.config = {
        "validation": {"supported_filetypes": [".html", ".htm", ".py"]}
    }
    tester.max_iterations = 5
    tester.signal_bus = None

    state = {
        "task_slug": "equation-solver",
        "sub_project": "display-tex",
        "output_version": 1,
        "target_filename": "display-tex.html",
        "user_query": "change E=mc^2 to a^2+b^2=c^2",
        "messages": [],
        "tester_attempts": 0,
    }
    response, next_role = tester.test(state, {})
    # We don't care whether the file passes validation — only that the
    # tester reached the nested fixture rather than reporting "file
    # does not exist" at the wrong path.
    assert "does not exist" not in response, (
        f"tester should have found out/equation-solver/display-tex/"
        f"v1/display-tex.html, got: {response[:200]}")


def test_iterative_session_restores_sub_project_from_memory(tmp_path, monkeypatch):
    """Routing audit rows 2+3: sub_project must survive session carry.

    Two-turn scenario: turn 1 names a nested path (sub_project pinned);
    turn 2 is a bare follow-up with no path mention. The iterative
    restore in ``_run_pipeline_background`` must rehydrate sub_project
    from session memory so the coder reads from the nested layout
    rather than the top-level one.

    We verify the two halves of the fix at the source level: the save
    site persists ``loki_last_sub_project`` and the restore site reads
    + applies it under the "not pinned_target" guard.
    """
    import re
    from pathlib import Path as _P
    src = (_P(__file__).resolve().parent.parent
           / "src/api/runtime_wrapper.py").read_text(encoding="utf-8")

    # 1. _save_pipeline_result persists sub_project.
    assert re.search(
        r'mem\.set\([\s\S]{0,120}loki_last_sub_project[\s\S]{0,120}'
        r'result\.get\(["\']sub_project["\']\)',
        src), (
        "_save_pipeline_result must persist sub_project so the next "
        "turn's iterative-mode block can restore it")

    # 2. _run_pipeline_background reads the prior value.
    assert re.search(
        r'prior_sub_project\s*=\s*mem\.get\([\s\S]{0,120}'
        r'loki_last_sub_project',
        src), (
        "iterative-mode block must read loki_last_sub_project from "
        "session memory")

    # 3. And applies it when the current turn hasn't already pinned one.
    assert re.search(
        r'if\s+prior_sub_project\s+and\s+not\s+init_state\.get\('
        r'["\']sub_project["\']\s*\)\s*:[\s\S]{0,120}'
        r'init_state\[["\']sub_project["\']\]\s*=\s*prior_sub_project',
        src), (
        "iterative-mode block must restore sub_project onto init_state "
        "when the current turn didn't re-name a nested path")


def test_iterative_pinned_guard_covers_in_place_and_workspace():
    """Routing audit row 10: the pinned_target guard must cover
    in_place and workspace-bound modes too.

    Before the fix, the guard at 4194 only checked sub_project. A
    ``!self_modify FILES: src/foo.py`` turn that followed a sandbox
    build in the same session got its pinned ``target_filename``
    (target_files[0]) clobbered by the prior sandbox filename,
    causing the in-place write to fail the allowlist check.
    """
    import re
    from pathlib import Path as _P
    src = (_P(__file__).resolve().parent.parent
           / "src/api/runtime_wrapper.py").read_text(encoding="utf-8")
    # Find the iterative-mode block and confirm the guard references
    # all three pinning reasons (sub_project / in_place / workspace_root).
    block_match = re.search(
        r"pinned_target\s*=[\s\S]{0,400}",
        src)
    assert block_match, (
        "iterative-mode guard should be named pinned_target (was "
        "pinned_sub_project before the routing audit fix)")
    block = block_match.group(0)
    assert 'sub_project' in block
    assert 'in_place' in block
    assert 'workspace_root' in block
