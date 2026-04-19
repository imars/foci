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


def test_add_task_skips_sub_project_routing_in_place_mode(runtime):
    """target_mode='in_place' (self-modify pipeline) must NOT trip
    sub-project routing — the allowlist is authoritative and the
    prompt's path mention is treated as a reference, not a target.
    """
    prompt = (
        "In `out/equation-solver/display-tex/v1/display-tex.html`, "
        "change E=mc^2 to a^2+b^2=c^2."
    )
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = runtime.add_task(
            prompt,
            target_mode="in_place",
            target_files=["src/some/file.py"],
        )
    # Sub-project must stay None; target_filename must come from the
    # allowlist, not from the prompt's path mention.
    assert init_state["sub_project"] is None
    assert init_state["target_filename"] == "src/some/file.py"
    assert init_state["iterative_refinement"] is False


def test_add_task_skips_sub_project_routing_workspace_mode(runtime):
    """workspace_root set → the session is bound to an external
    workspace, so out/<app>/<sub>/ extraction must no-op.
    """
    prompt = "edit out/equation-solver/display-tex/v1/display-tex.html"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = runtime.add_task(
            prompt,
            workspace_root="/tmp/some-workspace",
        )
    assert init_state["sub_project"] is None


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
