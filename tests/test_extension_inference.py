"""Tests for extension inference override when a prior versioned file exists.

Regression guard: a follow-up "Update out/X/v8/X.html to add a counter and
a break timer" prompt was previously re-inferred as Go because the inferrer
only saw the prompt text. The fix pins the extension to the prior file on
disk — these tests lock that behavior in.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.llm_utils import infer_extension


class _FailLLM:
    """LLM stub that asserts if invoked — proves the override short-circuits."""

    def invoke(self, *_args, **_kwargs):
        raise AssertionError(
            "LLM must not be called when existing_extension is a valid source ext"
        )


class _StaticLLM:
    """LLM stub that returns a fixed extension — used to confirm fallthrough."""

    def __init__(self, text: str):
        self._text = text

    def invoke(self, *_args, **_kwargs):
        return type("R", (), {"content": self._text})()


class TestExistingExtensionOverride:
    def test_existing_html_overrides_counter_timer_prompt(self):
        """The exact regression: 'track completed pomodoros + auto-start
        break timer' prompt must return .html when the prior file is .html."""
        result = infer_extension(
            _FailLLM(),
            "Update to track completed pomodoros today (a counter at the top) "
            "and auto-start a 5-minute break timer after each completed work session",
            existing_extension=".html",
        )
        assert result == ".html"

    def test_existing_ext_case_insensitive(self):
        result = infer_extension(_FailLLM(), "add a feature", existing_extension=".HTML")
        assert result == ".html"

    def test_existing_go_override(self):
        result = infer_extension(_FailLLM(), "add a web page", existing_extension=".go")
        assert result == ".go"

    def test_non_source_existing_ext_falls_through_to_llm(self):
        """A bogus existing_extension (e.g. '.png') must not be honored;
        inference falls through to the LLM."""
        result = infer_extension(
            _StaticLLM(".py"),
            "write a script",
            existing_extension=".png",
        )
        assert result == ".py"

    def test_none_existing_ext_falls_through_to_llm(self):
        result = infer_extension(
            _StaticLLM(".rs"),
            "write a rust program",
            existing_extension=None,
        )
        assert result == ".rs"


class TestDetectPriorExtension:
    """Integration-lite test for PARuntime._detect_prior_extension — builds
    a fake out/ tree and checks the extension it picks.
    """

    def test_picks_ext_from_highest_version_dir(self, tmp_path, monkeypatch):
        # Build: out/slug/v1/slug.py, out/slug/v3/slug.html, out/slug/v2/slug.rs
        slug = "pomodoro-timer-v1"
        (tmp_path / slug / "v1").mkdir(parents=True)
        (tmp_path / slug / "v1" / f"{slug}.py").write_text("x = 1\n")
        (tmp_path / slug / "v2").mkdir()
        (tmp_path / slug / "v2" / f"{slug}.rs").write_text("fn main() {}\n")
        (tmp_path / slug / "v3").mkdir()
        (tmp_path / slug / "v3" / f"{slug}.html").write_text("<html></html>\n")

        # Call the method directly without instantiating PARuntime (avoid
        # heavy __init__). Bind via a stub object.
        from src.runtime.pa_runtime import PARuntime

        stub = type("S", (), {"out_dir": tmp_path})()
        result = PARuntime._detect_prior_extension(stub, slug)
        assert result == ".html"

    def test_returns_none_when_no_versioned_dirs(self, tmp_path):
        from src.runtime.pa_runtime import PARuntime

        (tmp_path / "brand-new-slug").mkdir()
        stub = type("S", (), {"out_dir": tmp_path})()
        assert PARuntime._detect_prior_extension(stub, "brand-new-slug") is None

    def test_returns_none_when_slug_dir_missing(self, tmp_path):
        from src.runtime.pa_runtime import PARuntime

        stub = type("S", (), {"out_dir": tmp_path})()
        assert PARuntime._detect_prior_extension(stub, "never-existed") is None

    def test_skips_non_source_files(self, tmp_path):
        from src.runtime.pa_runtime import PARuntime

        slug = "mixed"
        (tmp_path / slug / "v1").mkdir(parents=True)
        (tmp_path / slug / "v1" / "notes.pdf").write_text("x")
        (tmp_path / slug / "v1" / f"{slug}.py").write_text("x = 1\n")
        stub = type("S", (), {"out_dir": tmp_path})()
        assert PARuntime._detect_prior_extension(stub, slug) == ".py"


class TestKeywordPickerHTMLOverride:
    """Explicit HTML-file signals must beat the lang_extensions scan, or
    a prompt like 'build a single self-contained HTML file that renders
    LaTeX via MathJax' picks .tex (because 'latex' matches first).
    """

    @staticmethod
    def _stub_runtime():
        from src.runtime.pa_runtime import PARuntime
        return type("S", (PARuntime,), {})  # subclass so bound-method call works

    def test_equation_solver_prompt_picks_html_not_tex(self):
        from src.runtime.pa_runtime import PARuntime
        stub = type("S", (), {})()
        prompt = (
            "Build a comprehensive equation editor and solver as a single "
            "self-contained HTML file. Use MathJax via CDN to render LaTeX "
            "live as the user types. Save the file to out/equation-solver/"
            "v1/equation-solver.html"
        )
        assert PARuntime._keyword_extension_pick(stub, prompt) == ".html"

    def test_plain_latex_doc_still_picks_tex(self):
        from src.runtime.pa_runtime import PARuntime
        stub = type("S", (), {})()
        prompt = "Write a LaTeX document about quantum mechanics"
        assert PARuntime._keyword_extension_pick(stub, prompt) == ".tex"

    def test_mathjax_alone_picks_html(self):
        from src.runtime.pa_runtime import PARuntime
        stub = type("S", (), {})()
        prompt = "Render math with MathJax"
        assert PARuntime._keyword_extension_pick(stub, prompt) == ".html"


class TestTesterExtensionOverrideRegex:
    """Regex shape used by tester_node's Output-.X-instead parser. Kept as a
    pure-string test because tester_node itself pulls in PARuntime's heavy
    __init__; the contract we care about is 'the regex catches the tester's
    exact phrasing from tester.py's _check_technology_match'.
    """
    import re

    PATTERN = re.compile(r"Output (\.[A-Za-z0-9]+) instead")

    def test_matches_html_suggestion(self):
        feedback = (
            "TESTER FEEDBACK: Task requires HTML/JavaScript but file is "
            ".tex. Output .html instead.\nASSIGNED_ROLE: coder"
        )
        m = self.PATTERN.search(feedback)
        assert m is not None and m.group(1) == ".html"

    def test_no_match_when_no_suggestion(self):
        feedback = "TESTER FEEDBACK: File is only 32 bytes — too short."
        assert self.PATTERN.search(feedback) is None
