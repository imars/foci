"""Test the iterative_refinement flag wiring in PARuntime.add_task.

Conv3 conversational E2E (2026-04-19) found that CoderAgent reads
state["iterative_refinement"] but nothing ever set it. This test pins
the bridge: when a prior versioned file exists for a slug,
add_task must set iterative_refinement=True so the coder routes
through surgical tool-mode edits (preserves adjacent code) instead
of full rewrites that drop unrelated lines.
"""
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Build a PARuntime instance with out_dir pinned to tmp_path."""
    monkeypatch.chdir(tmp_path)
    # Stub heavy deps so PARuntime() doesn't try to spin up real agents.
    with patch("src.runtime.pa_runtime.PARuntime.__init__", return_value=None):
        from src.runtime.pa_runtime import PARuntime
        rt = PARuntime()
    rt.out_dir = tmp_path / "out"
    rt.out_dir.mkdir(exist_ok=True)
    rt.data_dir = tmp_path / "data"
    rt.data_dir.mkdir(exist_ok=True)
    rt.memory = MagicMock()
    rt.memory.get.return_value = {"calls": 0, "model": "test", "total_tokens": 0}
    rt.model_name = "test"
    return rt


def _stub_add_task(rt):
    """Patch add_task's external deps so we can inspect init_state directly."""
    return [
        patch("src.runtime.pa_runtime.git_create_focus_branch",
              return_value="branch ok"),
        patch.object(rt, "_generate_task_slug",
                     side_effect=lambda q, slug_hint=None: slug_hint or "test-slug"),
        patch.object(rt, "_infer_extension", return_value=".html"),
    ]


def test_iterative_refinement_false_when_no_prior_version(runtime):
    """Fresh build (no out/<slug>/v*/ exists) → flag is False."""
    with _stub_add_task(runtime)[0], _stub_add_task(runtime)[1], \
            _stub_add_task(runtime)[2]:
        task_id, init_state = runtime.add_task(
            "build me a tip calculator", slug_hint="tip-calc")
    assert init_state["iterative_refinement"] is False


def test_iterative_refinement_true_when_prior_version_exists(runtime):
    """A prior v1/file.html under out/<slug>/ → flag is True."""
    slug = "equation-solver"
    v1 = runtime.out_dir / slug / "v1"
    v1.mkdir(parents=True)
    (v1 / f"{slug}.html").write_text("<html></html>")
    with _stub_add_task(runtime)[0], _stub_add_task(runtime)[1], \
            _stub_add_task(runtime)[2]:
        task_id, init_state = runtime.add_task(
            "fix the MathJax typeset bug", slug_hint=slug)
    assert init_state["iterative_refinement"] is True


def test_iterative_refinement_picks_highest_version(runtime):
    """Many versions present → still True (uses _detect_prior_extension)."""
    slug = "pomodoro-timer"
    for v in (1, 2, 5, 9):
        vd = runtime.out_dir / slug / f"v{v}"
        vd.mkdir(parents=True)
        (vd / f"{slug}.html").write_text("<html></html>")
    with _stub_add_task(runtime)[0], _stub_add_task(runtime)[1], \
            _stub_add_task(runtime)[2]:
        task_id, init_state = runtime.add_task(
            "extend it", slug_hint=slug)
    assert init_state["iterative_refinement"] is True


def test_iterative_refinement_false_when_only_non_source_files(runtime):
    """Slug dir exists but only contains a research_reports/ subdir →
    no source file → flag stays False (consistent with
    _detect_prior_extension's behavior)."""
    slug = "report-only"
    rdir = runtime.out_dir / slug / "research_reports"
    rdir.mkdir(parents=True)
    (rdir / "summary.yaml").write_text("title: nope\n")
    with _stub_add_task(runtime)[0], _stub_add_task(runtime)[1], \
            _stub_add_task(runtime)[2]:
        task_id, init_state = runtime.add_task("anything", slug_hint=slug)
    assert init_state["iterative_refinement"] is False
