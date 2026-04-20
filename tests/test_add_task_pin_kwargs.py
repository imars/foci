"""`PARuntime.add_task` pin_* kwargs (M1 multi-page).

The multi-page orchestrator synthesises per-page prompts (e.g. "Build
the home page of the portfolio site. Target: out/portfolio/home/v1/
home.html."). Those prompts DO name the nested path, but the file
doesn't exist yet on a fresh build so ``extract_pinned_file`` returns
None (by design — the M3 extractor only pins when the file already
exists on disk to guard against prose false positives).

The pin_* kwargs let the orchestrator force-pin the routing tuple
without relying on prompt-inference. Tests here cover:
- pin_* kwargs override the derivation branches in add_task.
- pin_* reach init_state at graph.invoke time (same LangGraph-
  propagation contract as target_mode / target_files).
- Absent pin_*, behaviour is unchanged (no regression to single-
  pipeline / sub-project-extractor paths).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def stub_runtime(tmp_path, monkeypatch):
    """Build a minimal PARuntime with slug-picker + extension
    heuristics stubbed. Same pattern as test_sub_project_routing.py."""
    from src.runtime.pa_runtime import PARuntime

    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()

    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: slug_hint or "stub-slug")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension",
        lambda self, slug: None)
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = tmp_path / "out"
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(return_value={
        "calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"
    return rt


def _add(runtime, query, **pins):
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        return runtime.add_task(query, **pins)


def test_pin_sub_project_forces_sub_project_on_fresh_build(stub_runtime):
    """Multi-page: file doesn't exist yet so extract_pinned_file
    returns None, but the orchestrator knows the target."""
    _, init = _add(
        stub_runtime,
        "Build the home page for the portfolio site.",
        pin_task_slug="portfolio",
        pin_sub_project="home",
        pin_target_filename="home.html",
        pin_output_version=0,
        pin_iterative_refinement=False,
    )
    assert init["task_slug"] == "portfolio"
    assert init["sub_project"] == "home"
    assert init["target_filename"] == "home.html"
    assert init["output_version"] == 0
    assert init["iterative_refinement"] is False


def test_pin_creates_nested_output_dir(stub_runtime):
    """The sandbox dir creation must follow the pinned routing so
    the coder's first write doesn't hit a missing-parent error."""
    _add(
        stub_runtime, "build stuff",
        pin_task_slug="portfolio", pin_sub_project="about",
        pin_target_filename="about.html")
    nested = stub_runtime.out_dir / "portfolio" / "about"
    assert nested.is_dir()


def test_pin_composition_sub_project(stub_runtime):
    _, init = _add(
        stub_runtime,
        "Compose the portfolio landing page.",
        pin_task_slug="portfolio",
        pin_sub_project="composition",
        pin_target_filename="index.html",
    )
    assert init["sub_project"] == "composition"
    assert init["target_filename"] == "index.html"


def test_no_pin_leaves_extractor_path_intact(stub_runtime):
    """Regression guard — absent pin_*, add_task follows the
    original slug-picker + sub-project-extractor path and
    sub_project stays None for plain prompts."""
    _, init = _add(stub_runtime, "build a pomodoro timer")
    assert init["sub_project"] is None
    assert init["task_slug"] == "stub-slug"  # slug picker stub
    assert init["output_version"] == 0


def test_pin_beats_extractor_when_both_fire(stub_runtime, tmp_path):
    """If a prompt happens to name an existing nested path AND the
    caller passes pin_*, pin_* wins. The orchestrator's view of the
    target is authoritative — the extractor is only a safety net for
    prompts that orchestrators don't handle explicitly."""
    # Stage a file the extractor would otherwise pick up.
    existing = tmp_path / "out" / "foo" / "bar" / "v1"
    existing.mkdir(parents=True)
    (existing / "bar.html").write_text("<html></html>")

    prompt = "Change out/foo/bar/v1/bar.html to say hi"
    _, init = _add(
        stub_runtime, prompt,
        pin_task_slug="portfolio",
        pin_sub_project="home",
        pin_target_filename="home.html")
    assert init["task_slug"] == "portfolio"
    assert init["sub_project"] == "home"
    assert init["target_filename"] == "home.html"
