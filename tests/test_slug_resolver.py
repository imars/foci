"""Slug-aware path resolver tests.

Regression coverage for the "slug-vs-mention drift" bug observed on
the pomodoro E2E (worktree unruffled-franklin-e0284b, 2026-04-19):
the pipeline wrote ``out/pomodoro-timer-v1/v8/pomodoro-timer-v1.html``
but the user mentioned ``out/pomodoro/v1/pomodoro.html``. The old
tools trusted the literal path and Loki lost track of its own build.
"""
import os
from pathlib import Path

import pytest

from src.skills.slug_resolver import (
    resolve_out_path,
    _candidate_score,
    extract_pinned_slug,
    extract_pinned_file,
    extract_pinned_filename,
    versioned_dir,
    project_dir,
)
from src.runtime.pa_runtime import _strip_version_suffix


@pytest.mark.parametrize("raw,expected", [
    ("pomodoro-timer-v1", "pomodoro-timer"),
    ("pomodoro-timer-v12", "pomodoro-timer"),
    ("pomodoro-timer", "pomodoro-timer"),
    ("snake-game-v2", "snake-game"),
    # Only a trailing suffix is stripped — internal -v1 stays.
    ("v1-engine", "v1-engine"),
    ("foo-v1-bar", "foo-v1-bar"),
    ("", ""),
])
def test_strip_version_suffix(raw, expected):
    assert _strip_version_suffix(raw) == expected


@pytest.fixture
def slug_registry(tmp_path, monkeypatch):
    """Stand up a fake ``out/`` with a realistic slug directory."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pomodoro-timer-v1").mkdir()
    (out / "pomodoro-timer-v1" / "v8").mkdir()
    target = out / "pomodoro-timer-v1" / "v8" / "pomodoro-timer-v1.html"
    target.write_text("<html>pomodoro</html>", encoding="utf-8")
    return tmp_path


def test_literal_path_unchanged_when_exists(slug_registry):
    resolved = resolve_out_path("out/pomodoro-timer-v1")
    assert resolved.corrected is False
    assert resolved.path == Path("out/pomodoro-timer-v1")


def test_drifted_mention_resolves_to_real_slug(slug_registry):
    resolved = resolve_out_path("out/pomodoro")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-timer-v1")
    assert "pomodoro-timer-v1" in resolved.correction_note
    assert "you mentioned out/pomodoro" in resolved.correction_note


def test_drifted_mention_with_tail_preserves_tail(slug_registry):
    resolved = resolve_out_path("out/pomodoro/v1/pomodoro.html")
    assert resolved.corrected is True
    # Tail (v1/pomodoro.html) is preserved; slug is rewritten.
    assert resolved.path == Path("out/pomodoro-timer-v1/v1/pomodoro.html")


def test_bare_slug_mention_accepted(slug_registry):
    resolved = resolve_out_path("pomodoro")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-timer-v1")


def test_most_recent_wins_on_multiple_candidates(slug_registry, tmp_path):
    older = tmp_path / "out" / "pomodoro-kitchen"
    older.mkdir()
    # Force the older dir to actually have an older mtime.
    old_ts = (tmp_path / "out" / "pomodoro-timer-v1").stat().st_mtime - 10_000
    os.utime(older, (old_ts, old_ts))
    resolved = resolve_out_path("out/pomodoro")
    assert resolved.corrected is True
    assert resolved.path.parts[1] == "pomodoro-timer-v1"


def test_no_match_returns_literal(slug_registry):
    resolved = resolve_out_path("out/completely-unrelated")
    assert resolved.corrected is False
    assert resolved.path == Path("out/completely-unrelated")


def test_preferred_slug_breaks_near_ties(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pomodoro-alpha").mkdir()
    (out / "pomodoro-beta").mkdir()
    # Both have identical token-overlap with "pomodoro"; the preferred
    # slug (typically the session's last task_slug) must win.
    resolved = resolve_out_path("out/pomodoro",
                                preferred_slug="pomodoro-beta")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-beta")


def test_score_exact_match_is_one():
    assert _candidate_score("pomodoro-timer", "pomodoro-timer") == 1.0


def test_score_zero_on_no_overlap():
    assert _candidate_score("pomodoro", "snake-game") == 0.0


def test_score_partial_overlap_between_zero_and_one():
    score = _candidate_score("pomodoro", "pomodoro-timer-v1")
    assert 0 < score < 1


def test_missing_out_root_is_graceful(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no out/ directory exists
    resolved = resolve_out_path("out/anything")
    assert resolved.corrected is False
    assert resolved.path == Path("out/anything")


# --- extract_pinned_slug: conversational slug stickiness (2026-04-19) ---
# Regression coverage for the T6/T7 finding: corrective prompts
# ("that landed wrong, the file is at out/equation-solver/...") were
# being turned into brand-new slugs by the LLM picker. When the prompt
# explicitly names an existing out/<slug>/ path, that mention must win.


@pytest.fixture
def pinned_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "equation-solver").mkdir()
    (out / "equation-solver" / "v1").mkdir()
    (out / "equation-solver" / "v1" / "equation-solver.html").write_text(
        "<html></html>", encoding="utf-8"
    )
    (out / "mathjax-preview-update").mkdir()
    return tmp_path


def test_pin_returns_slug_named_in_full_path(pinned_out):
    prompt = (
        "Please open out/equation-solver/v1/equation-solver.html and "
        "add a MathJax typeset call."
    )
    assert extract_pinned_slug(prompt, Path("out")) == "equation-solver"


def test_pin_returns_slug_named_as_bare_directory(pinned_out):
    prompt = "check out/equation-solver for the existing file"
    assert extract_pinned_slug(prompt, Path("out")) == "equation-solver"


def test_pin_last_valid_mention_wins_on_corrective_prompt(pinned_out):
    # T7 shape: user names the wrong location first, the right one last.
    prompt = (
        "You put the fix under out/mathjax-preview-update but the app "
        "actually lives at out/equation-solver/v1/equation-solver.html"
    )
    assert extract_pinned_slug(prompt, Path("out")) == "equation-solver"


def test_pin_honors_aspirational_full_path_on_first_build(pinned_out):
    # T3 regression (2026-04-19): on the first build of a new project,
    # the user named `out/brand-new-thing/v1/brand-new-thing.html`
    # explicitly but the slug LLM ignored the path and picked keywords
    # from surrounding text. A trailing path segment signals explicit
    # build-target naming, which is authoritative even before the dir
    # exists.
    prompt = "write it to out/brand-new-thing/v1/brand-new-thing.html"
    assert (extract_pinned_slug(prompt, Path("out"))
            == "brand-new-thing")


def test_pin_ignores_bare_mention_of_nonexistent_slug(pinned_out):
    # Without a trailing path segment, a bare mention could be a typo.
    # Let the LLM slug picker run; don't lock in a fresh slug from a
    # passing mention.
    prompt = "maybe we call it out/brand-new-thing"
    assert extract_pinned_slug(prompt, Path("out")) == ""


def test_pin_returns_empty_when_no_out_path_mentioned(pinned_out):
    prompt = "add a counter and a break timer"
    assert extract_pinned_slug(prompt, Path("out")) == ""


def test_pin_honors_full_path_when_out_root_missing(tmp_path, monkeypatch):
    # Aspirational-path pinning is authoritative regardless of
    # filesystem state — the pipeline creates out/<slug>/ on first
    # build anyway. Only a BARE mention (no tail) needs a real dir
    # as a sanity check; a full path is explicit intent.
    monkeypatch.chdir(tmp_path)  # no out/ dir
    prompt = "edit out/anything/file.html"
    assert extract_pinned_slug(prompt, Path("out")) == "anything"


def test_pin_returns_empty_when_out_root_missing_and_bare(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no out/ dir
    prompt = "edit out/anything please"
    assert extract_pinned_slug(prompt, Path("out")) == ""


def test_pin_captures_only_slug_not_tail(pinned_out):
    # The captured slug must not include `v1` or the filename.
    prompt = "edit out/equation-solver/v1/equation-solver.html please"
    slug = extract_pinned_slug(prompt, Path("out"))
    assert slug == "equation-solver"
    assert "/" not in slug


# --- extract_pinned_file: sub-project path extraction (M3, 2026-04-19) ---
# Regression coverage for the M0 post-P1 re-run finding
# (docs/design/m0_findings.md §Post-P1): a prompt naming
# `out/<app>/<sub>/v<N>/<file>` was routed to the top-level <app>
# slug because the resolver only captured the first path segment.
# The new extractor returns the sub-project dimension so add_task can
# pin `sub_project`, `output_version`, and `target_filename`.


@pytest.fixture
def sub_project_out(tmp_path, monkeypatch):
    """Stand up a fake `out/` with the M0 sub-project layout."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    # Top-level app, no sub-project
    (out / "equation-solver" / "v1").mkdir(parents=True)
    (out / "equation-solver" / "v1" / "equation-solver.html").write_text(
        "<html>top-level</html>", encoding="utf-8"
    )
    # Nested sub-project fixture (the M0 case)
    (out / "equation-solver" / "display-tex" / "v1").mkdir(parents=True)
    (out / "equation-solver" / "display-tex" / "v1" / "display-tex.html"
     ).write_text("<html>fixture</html>", encoding="utf-8")
    return tmp_path


def test_extract_pinned_file_m0_case(sub_project_out):
    prompt = (
        "In `out/equation-solver/display-tex/v1/display-tex.html`, "
        "change the displayed LaTeX formula from `E=mc^2` to `a^2+b^2=c^2`."
    )
    pinned = extract_pinned_file(prompt, Path("out"))
    assert pinned is not None
    assert pinned.app == "equation-solver"
    assert pinned.sub == "display-tex"
    assert pinned.version == 1
    assert pinned.basename == "display-tex.html"
    assert pinned.existed is True


def test_extract_pinned_file_top_level_returns_none(sub_project_out):
    # `out/foo/v1/foo.html` must not capture `sub="v1"`.
    prompt = "edit out/equation-solver/v1/equation-solver.html"
    assert extract_pinned_file(prompt, Path("out")) is None


def test_extract_pinned_file_prose_false_positive(sub_project_out):
    # A mention that doesn't resolve to a real file is likely prose.
    prompt = "imagine writing out/foo/bar/baz.html at some point"
    assert extract_pinned_file(prompt, Path("out")) is None


def test_extract_pinned_file_no_version(sub_project_out):
    # `out/<app>/<sub>/<file>` (no v<N>) resolves directly if the
    # file exists. Create the shape on disk first.
    out = sub_project_out / "out"
    (out / "equation-solver" / "display-tex" / "latest.html").write_text(
        "<html>no-version</html>", encoding="utf-8"
    )
    prompt = "look at out/equation-solver/display-tex/latest.html"
    pinned = extract_pinned_file(prompt, Path("out"))
    assert pinned is not None
    assert pinned.version is None
    assert pinned.basename == "latest.html"


def test_extract_pinned_file_empty_prompt():
    assert extract_pinned_file("", Path("out")) is None
    assert extract_pinned_file(None, Path("out")) is None  # type: ignore[arg-type]


def test_extract_pinned_file_later_mention_wins(sub_project_out):
    # Mirror extract_pinned_slug's corrective-prompt behaviour:
    # when two paths are named, the last valid one is authoritative.
    out = sub_project_out / "out"
    (out / "alpha" / "page-a" / "v1").mkdir(parents=True)
    (out / "alpha" / "page-a" / "v1" / "page-a.html").write_text(
        "<html>a</html>", encoding="utf-8"
    )
    prompt = (
        "You put the change in out/equation-solver/display-tex/v1/display-tex.html "
        "but it should really be in out/alpha/page-a/v1/page-a.html"
    )
    pinned = extract_pinned_file(prompt, Path("out"))
    assert pinned is not None
    assert pinned.app == "alpha"
    assert pinned.sub == "page-a"


def test_versioned_dir_with_sub_project():
    assert versioned_dir("equation-solver", "display-tex",
                         1) == "out/equation-solver/display-tex/v1"


def test_versioned_dir_without_sub_project():
    # Backwards-compatible with the pre-M3 layout.
    assert versioned_dir("equation-solver", None, 2) == "out/equation-solver/v2"
    assert versioned_dir("equation-solver", "", 2) == "out/equation-solver/v2"


def test_project_dir_with_sub_project():
    assert project_dir("equation-solver",
                       "display-tex") == "out/equation-solver/display-tex"


def test_project_dir_without_sub_project():
    assert project_dir("equation-solver", None) == "out/equation-solver"


# --- extract_pinned_filename: explicit user-named files (2026-04-20) ---
# Regression coverage for the M2 smoke-test finding: prompt
# "Build a tiny HTML file named display-tex.html that renders…" built
# successfully but wrote out/mathjax-formula-display/v1/mathjax-formula-display.html
# instead of display-tex.html. The slug picker operated on the topic
# words and the user's explicit filename was ignored. Sibling to the
# M2 coder-prompt promotion, which fires downstream of filename choice.


def test_pin_filename_named_marker():
    prompt = "Build a tiny HTML file named display-tex.html that uses MathJax."
    assert extract_pinned_filename(prompt) == "display-tex.html"


def test_pin_filename_called_marker():
    prompt = "write a Python script called data_loader.py"
    assert extract_pinned_filename(prompt) == "data_loader.py"


def test_pin_filename_save_as_marker():
    prompt = "save as report.md and include a TOC"
    assert extract_pinned_filename(prompt) == "report.md"


def test_pin_filename_filename_colon_marker():
    prompt = "filename: index.html — keep it self-contained"
    assert extract_pinned_filename(prompt) == "index.html"


def test_pin_filename_output_file_marker():
    prompt = "output file foo.py that prints hello"
    assert extract_pinned_filename(prompt) == "foo.py"


def test_pin_filename_quoted_name():
    prompt = 'Build an HTML file named "display-tex.html" please'
    assert extract_pinned_filename(prompt) == "display-tex.html"


def test_pin_filename_last_mention_wins():
    # Corrective prompts name the wrong file first and the right one
    # last. Mirror extract_pinned_slug's behaviour.
    prompt = (
        "I said named wrong-one.html but actually the file should be "
        "named right-one.html"
    )
    assert extract_pinned_filename(prompt) == "right-one.html"


def test_pin_filename_no_marker_returns_empty():
    # "a foo.html file" should NOT match — no explicit marker word.
    # The slug picker handles this case well enough.
    prompt = "build a foo.html file with a counter"
    assert extract_pinned_filename(prompt) == ""


def test_pin_filename_empty_prompt():
    assert extract_pinned_filename("") == ""
    assert extract_pinned_filename(None) == ""  # type: ignore[arg-type]


def test_pin_filename_rejects_unknown_extension():
    # "version 1.0" shouldn't match — but the marker is required, so
    # it already wouldn't. Test the allowlist gate directly:
    # `named foo.xyz` has a marker but an unknown extension.
    prompt = "save as mystery.xyz to see what happens"
    assert extract_pinned_filename(prompt) == ""


def test_pin_filename_rejects_path_separator():
    # A user naming a full path ("named foo/bar.html") belongs in
    # extract_pinned_file's domain. This extractor only pins
    # basenames — reject anything with a separator.
    # Note: the regex alphabet already excludes '/', so the capture
    # won't even fire. Confirm this.
    prompt = "save as some/nested/path.html"
    assert extract_pinned_filename(prompt) == ""


def test_pin_filename_rejects_prose_false_positive():
    # Version strings and equations must not trigger. No marker = no
    # match, regardless of what else the prompt contains.
    prompt = "we're on version 1.0 and the formula is E=mc^2"
    assert extract_pinned_filename(prompt) == ""


def test_pin_filename_accepts_latex_extension():
    # .tex is in the source-extension allowlist.
    prompt = "save as paper.tex with the bibliography"
    assert extract_pinned_filename(prompt) == "paper.tex"


def test_pin_filename_case_insensitive_marker():
    prompt = "Build an HTML file NAMED Display-Tex.HTML today"
    # The captured name preserves the original case; the MARKER match
    # is case-insensitive.
    assert extract_pinned_filename(prompt) == "Display-Tex.HTML"
