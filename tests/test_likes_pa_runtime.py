"""Tests for the PA_Runtime base-version hook on .likes.json.

Covers the integration at src/runtime/pa_runtime.py:_create_init_state:
when a project has a pinned ``.likes.json`` and the user's fix prompt
does NOT explicitly reference a version, the init state should use
the pinned version as the base (``output_version``, ``iterative_
refinement=True``) instead of falling through to ``v_latest``.

Follows the stubbing pattern in ``test_sub_project_routing.py``.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def runtime_with_versions(tmp_path, monkeypatch):
    """Build a PARuntime with two fake versions for ``liked-app``."""
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    app_dir = out_root / "liked-app"
    for n in (1, 3):
        vdir = app_dir / f"v{n}"
        vdir.mkdir(parents=True)
        (vdir / "liked-app.html").write_text(f"<!--v{n}-->")

    from src.runtime.pa_runtime import PARuntime
    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: "liked-app")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension", lambda self, slug: ".html")
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = out_root
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(return_value={
        "calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"
    return rt, out_root


def test_like_pins_base_version_when_user_vague(runtime_with_versions):
    """Given: liked-app has v1 and v3, user pinned v1.
    When: user says 'fix the preview' (no version reference).
    Then: init_state pins output_version=1 and iterative_refinement=True.
    """
    rt, out_root = runtime_with_versions
    from src.skills.likes import save_like
    save_like("liked-app", 1, out_root=str(out_root))

    prompt = "fix the preview — it's showing raw text"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task(prompt)

    assert init_state["task_slug"] == "liked-app"
    assert init_state["output_version"] == 1
    assert init_state["iterative_refinement"] is True


def test_no_like_falls_through_to_default(runtime_with_versions):
    """Without a .likes.json, the existing behaviour stands:
    output_version stays 0 (means "read v_latest on next step").
    iterative_refinement may still be True because prior versioned
    files exist for the slug — that's the pre-likes surgical-edit
    signal from #337 (``prior_ext is not None`` path), not the
    likes-driven path from this PR.
    """
    rt, _ = runtime_with_versions
    prompt = "fix the preview"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task(prompt)
    assert init_state["output_version"] == 0


def test_explicit_nested_path_beats_like(tmp_path, monkeypatch):
    """A nested sub-project path reference (extract_pinned_file hits)
    sets pinned_version directly. The like lookup is guarded by
    ``if pinned_version is None``, so explicit references win — the
    liked version does not override.
    """
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    # Stage a sub-project fixture at v2 so extract_pinned_file resolves.
    nested = out_root / "eqn-solver" / "display-tex" / "v2"
    nested.mkdir(parents=True)
    (nested / "display-tex.html").write_text("<!--v2-->")
    # And a top-level-shaped v1 that the like could otherwise pin.
    top_v1 = out_root / "eqn-solver" / "v1"
    top_v1.mkdir(parents=True)
    (top_v1 / "eqn-solver.html").write_text("<!--top v1-->")

    from src.runtime.pa_runtime import PARuntime
    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: "eqn-solver")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension", lambda self, slug: ".html")
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = out_root
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(return_value={
        "calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"

    from src.skills.likes import save_like
    save_like("eqn-solver", 1, out_root=str(out_root))

    prompt = ("In `out/eqn-solver/display-tex/v2/display-tex.html`, "
              "change the colour to blue.")
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task(prompt)
    # The nested path extraction wins; pinned_version=2 (not 1 from the like).
    assert init_state["sub_project"] == "display-tex"
    assert init_state["output_version"] == 2


def test_dislike_steps_past_latest(runtime_with_versions):
    """No like; v3 disliked; fix turn should start from v1 (the next
    non-disliked version below v_latest=3).
    """
    rt, out_root = runtime_with_versions
    from src.skills.likes import save_dislike
    save_dislike("liked-app", 3, out_root=str(out_root))

    prompt = "fix the preview"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task(prompt)
    assert init_state["output_version"] == 1
    assert init_state["iterative_refinement"] is True


def test_anti_slug_spawn_redirects_to_cluster_like(tmp_path, monkeypatch):
    """Rubik's mitigation: if the slug picker returns a fresh slug
    but a cluster sibling has a fresh active like, add_task should
    redirect task_slug to the liked sibling and use its liked version
    as the base.
    """
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    # Existing cluster sibling with a like on v3.
    existing_dir = out_root / "rubiks-cube-demo" / "v3"
    existing_dir.mkdir(parents=True)
    (existing_dir / "rubiks-cube-demo.html").write_text("<!--v3-->")
    from src.skills.likes import save_like
    save_like("rubiks-cube-demo", 3, out_root=str(out_root),
              reason="nice rotation")

    # Slug picker would pick a fresh spawn.
    from src.runtime.pa_runtime import PARuntime
    monkeypatch.setattr(
        PARuntime, "_generate_task_slug",
        lambda self, query, slug_hint=None: "rubiks-cube-sim")
    monkeypatch.setattr(
        PARuntime, "_detect_prior_extension", lambda self, slug: None)
    monkeypatch.setattr(
        PARuntime, "_infer_extension",
        lambda self, query, existing_extension=None: ".html")

    rt = PARuntime.__new__(PARuntime)
    rt.out_dir = out_root
    rt.memory = MagicMock()
    rt.memory.get = MagicMock(return_value={
        "calls": 0, "model": "stub", "total_tokens": 0})
    rt.model_name = "stub"
    rt.default_filename = "output.html"

    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task("build me a rubik's cube simulator")

    assert init_state["task_slug"] == "rubiks-cube-demo"
    assert init_state["output_version"] == 3
    assert init_state["iterative_refinement"] is True


def test_like_on_missing_version_invalidates(runtime_with_versions):
    """A stale .likes.json pointing at a deleted version must not pin.
    load_like() should auto-invalidate and delete the sidecar.
    """
    rt, out_root = runtime_with_versions
    from src.skills.likes import save_like
    save_like("liked-app", 1, out_root=str(out_root))
    # Remove v1 to simulate deletion.
    vdir = out_root / "liked-app" / "v1"
    for p in vdir.iterdir():
        p.unlink()
    vdir.rmdir()

    prompt = "fix the preview"
    with patch("src.runtime.pa_runtime.git_create_focus_branch",
               return_value="stub-branch"):
        _, init_state = rt.add_task(prompt)
    assert init_state["output_version"] == 0
    # Sidecar should be gone after the invalidation.
    assert not (out_root / "liked-app" / ".likes.json").exists()
