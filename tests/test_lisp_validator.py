"""Unit tests for src/agents/lisp_validator.py.

Covers the minimum-viable P1 rules promoted from miner pass 2
(2026-04-21): balanced parens, HTML-in-body rejection, size sanity.
Plus a small regression test via the full TesterAgent dispatch to
confirm the validator is actually called for .lisp files and its
findings make it into the returned issue list.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.lisp_validator import (
    LISP_EXTENSIONS,
    is_lisp_filename,
    validate_lisp,
)
from src.agents.tester import TesterAgent


# ---------------------------------------------------------------------------
# Extension detection
# ---------------------------------------------------------------------------


class TestExtensionDetection:
    @pytest.mark.parametrize("ext", LISP_EXTENSIONS)
    def test_known_extensions_detected(self, ext):
        assert is_lisp_filename(f"hello{ext}")

    def test_case_insensitive(self):
        assert is_lisp_filename("Hello.LISP")

    def test_unrelated_extension(self):
        assert not is_lisp_filename("page.html")
        assert not is_lisp_filename("app.py")
        assert not is_lisp_filename("README")


# ---------------------------------------------------------------------------
# Balanced parens — the core structural rule
# ---------------------------------------------------------------------------


class TestBalancedParens:
    def test_minimal_valid(self):
        assert validate_lisp("(defun f () 1)", "f.lisp") == []

    def test_multiple_top_level_forms(self):
        src = "(defun f () 1)\n(defun g () 2)\n"
        assert validate_lisp(src, "f.lisp") == []

    def test_extra_close_paren(self):
        issues = validate_lisp("(defun f () 1))", "f.lisp")
        assert any("unbalanced" in i.lower() for i in issues)

    def test_missing_close_paren(self):
        issues = validate_lisp("(defun f () 1", "f.lisp")
        assert any("unbalanced" in i.lower() for i in issues)

    def test_no_parens_at_all(self):
        # "garbage tokens" case from the miner report.
        issues = validate_lisp("hello world no parens here", "f.lisp")
        assert any("top-level" in i.lower() or "at least one" in i.lower()
                   for i in issues)

    def test_parens_inside_string_ignored(self):
        # Unbalanced parens inside a string literal must not trip us.
        src = '(defun f () "only ) here")'
        assert validate_lisp(src, "f.lisp") == []

    def test_parens_inside_line_comment_ignored(self):
        src = "(defun f () 1) ; comment with ) unbalanced"
        assert validate_lisp(src, "f.lisp") == []

    def test_parens_inside_block_comment_ignored(self):
        src = "#| ( ( ( |# (defun f () 1)"
        assert validate_lisp(src, "f.lisp") == []

    def test_character_literal_open_paren_ignored(self):
        # #\( is a character literal, not a paren.
        src = "(defun f () #\\()"
        assert validate_lisp(src, "f.lisp") == []

    def test_character_literal_close_paren_ignored(self):
        src = "(defun f () #\\))"
        assert validate_lisp(src, "f.lisp") == []

    def test_nested_block_comment(self):
        src = "#| outer #| inner |# still outer |# (defun f () 1)"
        assert validate_lisp(src, "f.lisp") == []

    def test_unterminated_string_flagged(self):
        issues = validate_lisp('(defun f () "oops', "f.lisp")
        assert any("string" in i.lower() for i in issues)

    def test_unterminated_block_comment_flagged(self):
        issues = validate_lisp("#| never closes (defun f () 1)", "f.lisp")
        assert any("block comment" in i.lower() for i in issues)


# ---------------------------------------------------------------------------
# HTML-in-body rejection — the second observed failure mode
# ---------------------------------------------------------------------------


class TestHtmlInBody:
    def test_doctype_rejected(self):
        src = "<!DOCTYPE html>\n<html></html>"
        issues = validate_lisp(src, "f.lisp")
        assert any("html" in i.lower() for i in issues)

    def test_script_tag_rejected(self):
        src = "(defun f () 1)\n<script>alert(1)</script>"
        issues = validate_lisp(src, "f.lisp")
        assert any("html marker" in i.lower() or "html" in i.lower()
                   for i in issues)

    def test_style_tag_rejected(self):
        src = "<style>body{}</style>\n(defun f () 1)"
        issues = validate_lisp(src, "f.lisp")
        assert any("html" in i.lower() for i in issues)

    def test_plain_lt_symbol_not_confused_for_html(self):
        # `<` as a comparison/function name is fine; only tag-shaped
        # markers trigger.
        src = "(defun lt (a b) (< a b))"
        assert validate_lisp(src, "f.lisp") == []


# ---------------------------------------------------------------------------
# Size sanity
# ---------------------------------------------------------------------------


class TestSizeSanity:
    def test_empty_file_rejected(self):
        issues = validate_lisp("", "f.lisp")
        assert any("empty" in i.lower() for i in issues)

    def test_whitespace_only_rejected(self):
        issues = validate_lisp("   \n\t\n", "f.lisp")
        assert any("empty" in i.lower() for i in issues)

    def test_oversize_flagged(self):
        # 1 MB ceiling — add a tiny valid form + a huge string literal.
        payload = '(defun f () "' + "x" * (1_000_010) + '")'
        issues = validate_lisp(payload, "f.lisp")
        assert any("exceeds" in i.lower() or "ceiling" in i.lower()
                   for i in issues)


# ---------------------------------------------------------------------------
# Integration: TesterAgent picks up .lisp issues
# ---------------------------------------------------------------------------


class TestTesterIntegration:
    """A fake tester_verdict-shaped run that would have passed
    pre-promotion (file was written with garbage content) now surfaces
    validator issues instead of the "no validation rules" message."""

    def _tester(self):
        return TesterAgent(llm=None)

    def test_garbage_lisp_file_now_fails(self, tmp_path):
        tester = self._tester()
        out_dir = tmp_path / "out" / "lisp-fizzbuzz" / "v1"
        out_dir.mkdir(parents=True)
        # Exact shape from the miner's 9/10 false-success set —
        # unbalanced parens, unidiomatic, but non-empty.
        (out_dir / "lisp-fizzbuzz.lisp").write_text("hello world no parens")

        state = {
            "tester_attempts": 0,
            "target_filename": "lisp-fizzbuzz.lisp",
            "user_query": "Write a FizzBuzz program in Common Lisp",
            "task_slug": "lisp-fizzbuzz",
            "output_version": 1,
        }
        import os
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old_cwd)

        # Pre-promotion: response would have included
        # "No validation rules for .lisp files". Post-promotion: the
        # .lisp validator must fire instead.
        assert "No validation rules" not in response, response
        assert next_role == "coder", (
            f"Expected validation to route back to coder, got {next_role}: "
            f"{response!r}")

    def test_html_in_lisp_file_fails(self, tmp_path):
        tester = self._tester()
        out_dir = tmp_path / "out" / "lisp-task" / "v1"
        out_dir.mkdir(parents=True)
        (out_dir / "task.lisp").write_text(
            "<!DOCTYPE html>\n<html><body>not lisp</body></html>"
        )

        state = {
            "tester_attempts": 0,
            "target_filename": "task.lisp",
            "user_query": "Write a Common Lisp program",
            "task_slug": "lisp-task",
            "output_version": 1,
        }
        import os
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, _next_role = tester.test(state, None)
        finally:
            os.chdir(old_cwd)
        assert "No validation rules" not in response, response
        assert "html" in response.lower(), response

    def test_valid_minimal_lisp_passes(self, tmp_path):
        tester = self._tester()
        out_dir = tmp_path / "out" / "lisp-task" / "v1"
        out_dir.mkdir(parents=True)
        # 200 bytes of real-looking Lisp to clear any min-size check.
        body = "(defun fizzbuzz (n)\n  (loop for i from 1 to n do\n    (format t \"~a~%\" i)))\n(fizzbuzz 15)\n"
        (out_dir / "task.lisp").write_text(body + ";; padding " + "x" * 200)

        state = {
            "tester_attempts": 0,
            "target_filename": "task.lisp",
            "user_query": "Write a FizzBuzz in Common Lisp",
            "task_slug": "lisp-task",
            "output_version": 1,
        }
        import os
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old_cwd)
        # Should not fall through to the "no validation rules"
        # rubber-stamp path anymore. The file is structurally valid, so
        # validator issues = 0 — but the runtime/completeness checks may
        # still fire; what matters is absence of the old signature.
        assert "No validation rules" not in response, response
