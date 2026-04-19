"""Unit tests for src/runtime/knowledge.py — domain matching, build steps, validation."""
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Knowledge loader uses relative Path("config/knowledge"), so we must
# run from the project root. Clear the cache so it reloads.
@pytest.fixture(autouse=True)
def _chdir_to_project(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    # Clear the knowledge cache so each test session loads fresh
    import src.runtime.knowledge as k
    k._cache = None

from src.runtime.knowledge import (
    match_domains,
    get_build_steps,
    get_coder_rules,
    validate_step_test,
    apply_tester_checks,
    _load_all,
)


# ---------------------------------------------------------------------------
# Domain matching
# ---------------------------------------------------------------------------

class TestMatchDomains:
    def test_threejs_keywords(self):
        domains = match_domains("build a rubik's cube 3d simulation")
        names = [d["name"] for d in domains]
        assert "threejs" in names

    def test_counter_keywords(self):
        domains = match_domains("create a click counter web page")
        names = [d["name"] for d in domains]
        assert "counter" in names

    def test_no_match(self):
        domains = match_domains("hello world python script")
        # Should not match threejs or counter
        names = [d["name"] for d in domains]
        assert "threejs" not in names
        assert "counter" not in names

    def test_case_insensitive(self):
        domains = match_domains("RUBIK CUBE THREE.JS")
        names = [d["name"] for d in domains]
        assert "threejs" in names


# ---------------------------------------------------------------------------
# Build steps
# ---------------------------------------------------------------------------

class TestGetBuildSteps:
    def test_rubik_steps(self):
        steps = get_build_steps("build a playable rubik's cube")
        # threejs.yaml's rubik path was consolidated from 13 → 7 steps by
        # commit 15c4008 ('make ALL build steps skip_llm templates for
        # deterministic output'). Keep the regression net by asserting a
        # reasonable floor rather than a hardcoded count.
        assert len(steps) >= 5
        assert all("step" in s and "test" in s for s in steps)

    def test_counter_steps(self):
        steps = get_build_steps("create a counter web page")
        assert len(steps) == 4
        # First step should be HTML boilerplate
        assert "DOCTYPE" in steps[0]["test"]

    def test_hello_steps(self):
        steps = get_build_steps("hello world page with counter increment")
        # "counter" keyword + "hello" task key — should get counter steps
        # (counter keyword matches, but "hello" task key also exists)
        assert len(steps) >= 2

    def test_no_steps_for_generic(self):
        steps = get_build_steps("write a python fibonacci function")
        assert steps == []


# ---------------------------------------------------------------------------
# Step test validation
# ---------------------------------------------------------------------------

class TestValidateStepTest:
    def test_all_patterns_present(self):
        content = '<!DOCTYPE html><html></html>'
        issues = validate_step_test(content, "DOCTYPE, </html>")
        assert issues == []

    def test_missing_pattern(self):
        content = "<html></html>"
        issues = validate_step_test(content, "DOCTYPE, </html>")
        assert len(issues) == 1
        assert "DOCTYPE" in issues[0]

    def test_multiple_missing(self):
        content = "<div>hello</div>"
        issues = validate_step_test(content, "DOCTYPE, </html>, <title>")
        assert len(issues) == 3

    def test_empty_test_string(self):
        issues = validate_step_test("anything", "")
        assert issues == []

    def test_whitespace_handling(self):
        content = "getElementById textContent"
        issues = validate_step_test(content, " getElementById , textContent ")
        assert issues == []


# ---------------------------------------------------------------------------
# Coder rules
# ---------------------------------------------------------------------------

class TestGetCoderRules:
    def test_threejs_rules(self):
        rules = get_coder_rules("rubik's cube 3d")
        assert "three.js" in rules.lower() or "THREE" in rules
        assert "DOMAIN-SPECIFIC RULES" in rules

    def test_counter_rules(self):
        rules = get_coder_rules("click counter page")
        assert "getElementById" in rules or "counter" in rules.lower()

    def test_no_rules_for_generic(self):
        rules = get_coder_rules("write a python script")
        assert rules == ""


# ---------------------------------------------------------------------------
# Tester checks (regex-based)
# ---------------------------------------------------------------------------

class TestApplyTesterChecks:
    def test_threejs_scene_required(self):
        # Content without THREE.Scene should fail for 3d query
        issues = apply_tester_checks("<html><script>var x = 1;</script></html>", "build a 3d rubik cube")
        error_texts = " ".join(issues)
        assert "THREE" in error_texts or "three.js" in error_texts.lower()

    def test_threejs_scene_present(self):
        content = "<html><script>var scene = new THREE.Scene(); var mesh = new THREE.Mesh();</script></html>"
        issues = apply_tester_checks(content, "build a 3d rubik cube")
        scene_issues = [i for i in issues if "THREE objects" in i]
        assert len(scene_issues) == 0  # should pass the scene check

    def test_counter_checks(self):
        # Missing counter elements
        issues = apply_tester_checks("<html><body>hi</body></html>", "create a click counter")
        assert len(issues) > 0
        error_texts = " ".join(issues)
        assert "counter" in error_texts.lower() or "button" in error_texts.lower()

    def test_counter_checks_pass(self):
        content = '''<html><body>
        <div id="count">0</div>
        <button onclick="increment()">+</button>
        <script>function increment(){ document.getElementById('count').textContent = 1; }</script>
        </body></html>'''
        issues = apply_tester_checks(content, "create a click counter")
        assert issues == []

    def test_orbit_controls_rejected(self):
        content = "<script>new OrbitControls(camera, renderer.domElement);</script>"
        issues = apply_tester_checks(content, "3d rubik cube")
        error_texts = " ".join(issues)
        assert "OrbitControls" in error_texts

    def test_math_sign_rejected_for_rubik(self):
        content = "<script>var layer = Math.sign(pos.x);</script>"
        issues = apply_tester_checks(content, "playable rubik cube")
        error_texts = " ".join(issues)
        assert "Math.sign" in error_texts

    def test_checks_scoped_by_query(self):
        # OrbitControls check should NOT fire for a counter page
        content = "<script>new OrbitControls();</script>"
        issues = apply_tester_checks(content, "counter page")
        orbit_issues = [i for i in issues if "OrbitControls" in i]
        assert len(orbit_issues) == 0

    def test_html_with_latex_strings_not_flagged_as_latex(self):
        """Regression: an HTML file containing LaTeX fragments like \\frac
        or \\sum inside JS string literals (e.g. MathJax input) must NOT
        be validated against LaTeX rules. The .html extension is the
        primary signal — the content sniff must not override it.

        Before the fix, the equation-solver pipeline spent its full
        5/5 iteration budget on T6 and T7 being told its HTML output
        "must start with \\documentclass" because the query contained
        the keyword "latex" and the LaTeX domain's tester_checks were
        applied to the .html output regardless of extension.
        """
        html_with_latex_fragments = (
            '<!DOCTYPE html>\n<html><head>'
            '<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>'
            '</head><body>'
            '<div id="out"></div>'
            '<script>'
            'const tex = "\\\\frac{a}{b} + \\\\sum_{i=0}^{n} x_i";'
            'document.getElementById("out").innerHTML = "$$" + tex + "$$";'
            'MathJax.typesetPromise();'
            '</script>'
            '</body></html>'
        )
        query = "build an equation solver that renders LaTeX with MathJax"
        issues = apply_tester_checks(
            html_with_latex_fragments, query, filename="solver.html")
        latex_issues = [i for i in issues
                        if "documentclass" in i.lower()
                        or "\\begin{document}" in i
                        or "\\end{document}" in i]
        assert latex_issues == [], (
            f"HTML file with LaTeX-in-JS-strings was flagged as LaTeX: "
            f"{latex_issues}"
        )

    def test_latex_checks_still_fire_on_tex_file(self):
        """Counterpart to the HTML-fragments test — the LaTeX
        must-exist checks still fire for real .tex files, so the
        extension gate doesn't silently disable the validator."""
        not_really_latex = "hello, world — no documentclass here"
        issues = apply_tester_checks(
            not_really_latex, "write a latex doc", filename="paper.tex")
        joined = " ".join(issues)
        assert "\\documentclass" in joined

    def test_latex_checks_fire_when_filename_unknown(self):
        """When no filename is provided, the extension gate can't
        resolve so checks run (back-compat with existing callsites)."""
        issues = apply_tester_checks("no latex here", "write a latex doc")
        joined = " ".join(issues)
        assert "\\documentclass" in joined
