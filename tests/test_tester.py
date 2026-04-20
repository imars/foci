"""Unit tests for src/agents/tester.py — structural, technology, and completeness checks."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.tester import TesterAgent, _contains_closing_html
from tests.conftest import (
    VALID_COUNTER_HTML,
    TRUNCATED_HTML,
    MINIMAL_HTML,
    BROKEN_JS_HTML,
    BROKEN_PYTHON,
    VALID_PYTHON,
)


@pytest.fixture
def tester():
    return TesterAgent(llm=None)


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------

class TestStructuralChecks:
    def test_missing_doctype(self, tester):
        content = "<html><body>hi</body></html>"
        issues = tester._check_structural(content, "page.html", "make a page")
        assert any("DOCTYPE" in i for i in issues)

    def test_truncated_html(self, tester):
        issues = tester._check_structural(TRUNCATED_HTML, "page.html", "make a page")
        assert any("</html>" in i or "truncated" in i.lower() for i in issues)

    def test_valid_html_passes(self, tester):
        issues = tester._check_structural(VALID_COUNTER_HTML, "counter.html", "counter")
        assert issues == []

    def test_closing_html_with_trailing_newline(self, tester):
        # Files read from disk typically end in \n — must not be flagged
        # as truncated.
        content = VALID_COUNTER_HTML + "\n"
        issues = tester._check_structural(content, "counter.html", "counter")
        assert not any("truncated" in i.lower() or "missing </html>" in i
                       for i in issues)

    def test_markdown_fence_detected(self, tester):
        content = "```html\n<!DOCTYPE html><html></html>\n```"
        issues = tester._check_structural(content, "page.html", "make a page")
        assert any("code fence" in i.lower() or "```" in i for i in issues)

    def test_python_syntax_error(self, tester):
        issues = tester._check_structural(BROKEN_PYTHON, "app.py", "make a script")
        assert any("syntax error" in i.lower() for i in issues)

    def test_valid_python_passes(self, tester):
        issues = tester._check_structural(VALID_PYTHON, "fib.py", "fibonacci")
        assert issues == []


# ---------------------------------------------------------------------------
# Closing-</html> helper — tolerant presence check
# ---------------------------------------------------------------------------

class TestContainsClosingHtml:
    def test_trailing_newline(self):
        assert _contains_closing_html("<html>hi</html>\n")

    def test_trailing_whitespace(self):
        assert _contains_closing_html("<html>hi</html>  \n  \t")

    def test_bom_prefix(self):
        assert _contains_closing_html("\ufeff<html>hi</html>\n")

    def test_wrapped_in_code_fence(self):
        assert _contains_closing_html("```html\n<html>hi</html>\n```")

    def test_wrapped_in_bare_fence(self):
        assert _contains_closing_html("```\n<html>hi</html>\n```\n")

    def test_missing_close_tag(self):
        assert not _contains_closing_html("<html>hi</body>\n")

    def test_empty(self):
        assert not _contains_closing_html("")


# ---------------------------------------------------------------------------
# JavaScript syntax checks
# ---------------------------------------------------------------------------

class TestJsSyntaxChecks:
    def test_broken_js_detected(self, tester):
        issues = tester._check_structural(BROKEN_JS_HTML, "app.html", "web app")
        assert any("javascript syntax error" in i.lower() for i in issues)

    def test_valid_js_passes(self, tester):
        issues = tester._check_structural(VALID_COUNTER_HTML, "counter.html", "counter")
        assert not any("javascript" in i.lower() for i in issues)

    def test_non_html_skipped(self, tester):
        issues = tester._check_js_syntax("var x = [1,-,2];", "app.py")
        assert issues == []

    def test_empty_script_skipped(self, tester):
        content = '<!DOCTYPE html><html><script src="lib.js"></script></html>'
        issues = tester._check_js_syntax(content, "app.html")
        assert issues == []


# ---------------------------------------------------------------------------
# Form-button type check (regression: tip-calculator form-submit defect,
# 2026-04-18 — <button> inside <form> without type="button" defaults to
# type="submit", so clicking reloads the page and wipes JS state.)
# ---------------------------------------------------------------------------

class TestFormButtonTypeChecks:
    def test_flags_untyped_button_inside_form(self, tester):
        html = (
            '<!DOCTYPE html><html><body>'
            '<form id="tc">'
            '<input type="number" id="bill">'
            '<button id="tip-18">18%</button>'
            '</form>'
            '<script>/*noop*/noop();</script>'
            '</body></html>'
        )
        issues = tester._check_structural(html, "tip.html", "tip calculator")
        assert any("type=\"button\"" in i for i in issues), issues

    def test_explicit_type_button_is_fine(self, tester):
        html = (
            '<!DOCTYPE html><html><body>'
            '<form id="tc">'
            '<button type="button" id="tip-18">18%</button>'
            '<button type="submit">Save</button>'
            '</form>'
            '<script>/*noop*/noop();</script>'
            '</body></html>'
        )
        issues = tester._check_structural(html, "tip.html", "tip calculator")
        assert not any("type=\"button\"" in i for i in issues), issues

    def test_button_outside_form_is_fine(self, tester):
        # Top-level buttons (no enclosing form) don't submit anything.
        html = (
            '<!DOCTYPE html><html><body>'
            '<button id="go">Click</button>'
            '<script>/*noop*/noop();</script>'
            '</body></html>'
        )
        issues = tester._check_structural(html, "page.html", "page")
        assert not any("type=\"button\"" in i for i in issues), issues


# ---------------------------------------------------------------------------
# Technology match checks
# ---------------------------------------------------------------------------

class TestTechnologyMatch:
    def test_html_expected_but_got_python(self, tester):
        content = "def main(): pass"
        issues = tester._check_technology_match(content, "app.py", "interactive web simulation")
        assert any("HTML" in i or ".html" in i for i in issues)

    def test_html_file_with_external_script(self, tester):
        content = '<!DOCTYPE html><html><script src="script.js"></script></html>'
        issues = tester._check_technology_match(content, "page.html", "web page")
        assert any("external" in i.lower() or "script.js" in i for i in issues)

    def test_html_file_with_external_css(self, tester):
        content = '<!DOCTYPE html><html><link href="styles.css" rel="stylesheet"></html>'
        issues = tester._check_technology_match(content, "page.html", "web page")
        assert any("external" in i.lower() or "styles.css" in i for i in issues)

    def test_matching_technology_passes(self, tester):
        issues = tester._check_technology_match(VALID_COUNTER_HTML, "counter.html", "web counter page")
        assert issues == []

    def test_css_file_not_coerced_to_html(self, tester):
        """A .css output for a web task must not be flipped to .html.

        The multi-page composition fan-out asks the coder for style.css
        explicitly (references "pages", "web", "html" as context). Before
        this guard, the tester's HTML-expectation heuristic matched the
        prompt keywords and forced the extension to .html, which broke
        the <link rel=\"stylesheet\" href=\"style.css\"> contract.
        """
        css_query = (
            "Build the shared stylesheet for the multi-page 'portfolio' "
            "site at out/portfolio/composition/v1/style.css. The page "
            "files reference this stylesheet via "
            '<link rel="stylesheet" href="../../composition/v1/style.css">.'
        )
        css_content = "body { font-family: sans-serif; }"
        issues = tester._check_technology_match(
            css_content, "style.css", css_query)
        assert not any(
            "HTML" in i and "file is" in i for i in issues), issues


# ---------------------------------------------------------------------------
# Confirmation phrase guard
# ---------------------------------------------------------------------------

class TestConfirmationPhraseGuard:
    @pytest.mark.parametrize("phrase", [
        "go ahead", "yes", "do it", "proceed", "sure", "ok",
        "let's do it", "ship it", "sounds good", "build it",
    ])
    def test_confirmation_detected(self, tester, phrase):
        issues = tester._check_technology_match("anything", "page.html", phrase)
        assert any("confirmation phrase" in i.lower() for i in issues)

    def test_real_query_not_flagged(self, tester):
        issues = tester._check_technology_match(
            VALID_COUNTER_HTML, "counter.html",
            "Create a counter web page with increment button"
        )
        confirmation_issues = [i for i in issues if "confirmation" in i.lower()]
        assert len(confirmation_issues) == 0


# ---------------------------------------------------------------------------
# Completeness checks
# ---------------------------------------------------------------------------

class TestCompletenessChecks:
    def test_too_short_html(self, tester):
        issues = tester._check_completeness(MINIMAL_HTML, "page.html", "web page")
        assert any("too short" in i.lower() or "bytes" in i for i in issues)

    def test_adequate_html_passes(self, tester):
        issues = tester._check_completeness(VALID_COUNTER_HTML, "counter.html", "counter page")
        assert issues == []

    def test_no_js_for_interactive_task(self, tester):
        content = "<!DOCTYPE html><html><head><title>X</title></head><body><p>Static</p></body></html>" + " " * 200
        issues = tester._check_completeness(content, "page.html", "interactive simulation game")
        assert any("JavaScript" in i or "script" in i.lower() for i in issues)

    def test_js_present_for_interactive(self, tester):
        issues = tester._check_completeness(VALID_COUNTER_HTML, "counter.html", "interactive counter")
        js_issues = [i for i in issues if "JavaScript" in i or "script" in i.lower()]
        assert len(js_issues) == 0


# ---------------------------------------------------------------------------
# Build step validation via test() method
# ---------------------------------------------------------------------------

class TestBuildStepValidation:
    def test_step_test_patterns_checked(self, tester, tmp_path):
        # Write a file that passes step 1 test
        out_dir = tmp_path / "out" / "test-task" / "v1"
        out_dir.mkdir(parents=True)
        (out_dir / "counter.html").write_text(VALID_COUNTER_HTML)

        state = {
            "tester_attempts": 0,
            "target_filename": "counter.html",
            "user_query": "Create a counter web page",
            "task_slug": "test-task",
            "output_version": 1,
            "current_step": {"step": "Add button", "test": "<button, onclick"},
            "current_step_index": 0,
            "build_steps": [{"step": "Add button", "test": "<button, onclick"}],
        }
        # Monkeypatch out dir resolution
        import os
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old_cwd)

        # Valid counter HTML has <button and onclick, so step should pass
        assert "PASSED" in response or next_role == "END"


# ---------------------------------------------------------------------------
# Feedback prioritization
# ---------------------------------------------------------------------------

class TestPrioritization:
    def test_structural_first(self, tester):
        issues = [
            "File is only 50 bytes — too short",
            "HTML is truncated — missing </html>",
            "No button element found",
        ]
        result = tester._prioritize_feedback(issues, 0)
        assert "truncated" in result.lower()

    def test_returns_first_completeness_if_no_structural(self, tester):
        issues = ["No button element found", "Missing counter display"]
        result = tester._prioritize_feedback(issues, 0)
        assert result == issues[0]

    def test_empty_issues(self, tester):
        assert tester._prioritize_feedback([], 0) == ""


# ---------------------------------------------------------------------------
# Max iterations
# ---------------------------------------------------------------------------

class TestMaxIterations:
    def test_max_iterations_returns_end(self, tester, tmp_path):
        out_dir = tmp_path / "out" / "test-task" / "v1"
        out_dir.mkdir(parents=True)
        # Write a bad file
        (out_dir / "page.html").write_text("<html>stub</html>")

        state = {
            "tester_attempts": tester.max_iterations - 1,  # at the limit
            "target_filename": "page.html",
            "user_query": "interactive web game",
            "task_slug": "test-task",
            "output_version": 1,
        }
        import os
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old_cwd)

        assert next_role == "END"
        assert "max iterations" in response.lower() or "FAILED" in response
