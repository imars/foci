# src/agents/tester.py
"""TesterAgent — validates output files and provides incremental build guidance.
Loads config from sibling tester.yaml. Routes back to coder with specific
next-step feedback for iterative development."""
import ast
import re
import subprocess
import tempfile
from typing import Tuple, Dict, Any, List
from pathlib import Path
import yaml
from src.skills.file_skill import get_file_skill
from src.runtime.knowledge import apply_tester_checks, validate_step_test

# Load config from sibling YAML
_TESTER_YAML = Path(__file__).parent / "tester.yaml"
try:
    with open(_TESTER_YAML, encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f)
except Exception:
    _CONFIG = {"validation": {"html": {}, "python": {}, "max_iterations": 5}}


_FENCE_WRAP_RE = re.compile(
    r"^\s*```[^\n]*\n(.*?)\n```\s*\Z", re.DOTALL)


def _contains_closing_html(content: str) -> bool:
    """Robust </html> presence check.

    Tolerates trailing whitespace/newlines/BOM and a surrounding
    markdown code fence (``` ... ```), so a well-formed file isn't
    falsely flagged as truncated just because it survived an extractor
    that left a wrapper or trailing whitespace behind.
    """
    if not content:
        return False
    text = content.lstrip("\ufeff").strip()
    m = _FENCE_WRAP_RE.match(text)
    if m:
        text = m.group(1).strip()
    return "</html>" in text.lower()


class TesterAgent:
    """Validates output files and provides incremental build guidance.
    Routes back to coder with specific next-step instructions."""

    def __init__(self, llm=None, signal_bus=None):
        print("🧪 [Tester] Initializing with validation config...")
        self.llm = llm
        self.signal_bus = signal_bus
        self.file_skill = get_file_skill()
        self.config = _CONFIG
        self.max_iterations = self.config.get("validation", {}).get("max_iterations", 5)
        print(f"✅ [Tester] Ready (max_iterations: {self.max_iterations})")

    def set_llm(self, llm):
        """Swap the LLM for task-appropriate load balancing."""
        self.llm = llm

    def _check_structural(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check structural validity (closing tags, syntax, etc.)."""
        issues = []
        is_html = filename.endswith((".html", ".htm"))
        html_cfg = self.config.get("validation", {}).get("html", {})
        py_cfg = self.config.get("validation", {}).get("python", {})

        if content.strip().startswith("```"):
            issues.append("File starts with markdown code fence (```). Strip ALL markdown — output raw code only.")
            return issues  # fatal, don't check further

        # Strip <think>...</think> blocks before validation so reasoning
        # model preamble doesn't cause false positives (e.g. DOCTYPE check).
        content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL)

        is_python = filename.endswith(".py")
        is_latex = filename.endswith(".tex")
        tex_cfg = self.config.get("validation", {}).get("latex", {})

        if is_html:
            if html_cfg.get("require_doctype", True) and "<!DOCTYPE" not in content.upper()[:50]:
                issues.append("Missing <!DOCTYPE html> at the start.")
            if html_cfg.get("require_closing_html", True) and not _contains_closing_html(content):
                issues.append("HTML is truncated — missing </html>. Output the COMPLETE file.")
            issues.extend(self._check_js_syntax(content, filename))
            if html_cfg.get("reject_unsafe_form_buttons", True):
                issues.extend(self._check_form_button_types(content))
        elif is_python:
            if py_cfg.get("require_parseable", True):
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    issues.append(f"Python syntax error at line {e.lineno}: {e.msg}.")
        elif is_latex:
            # Reject Python code masquerading as LaTeX
            first_line = content.strip().split("\n", 1)[0].strip()
            if re.match(r'^(import |from |def |print\()', first_line):
                issues.append("File contains Python code, not LaTeX. Output raw LaTeX starting with \\documentclass.")
                return issues  # fatal
            if tex_cfg.get("require_documentclass", True) and "\\documentclass" not in content:
                issues.append("LaTeX file missing \\documentclass declaration.")
            if tex_cfg.get("require_end_document", True) and "\\end{document}" not in content:
                issues.append("LaTeX file missing \\end{document} — output the COMPLETE file.")
            # Check brace balance
            open_b = content.count("{")
            close_b = content.count("}")
            if open_b != close_b:
                issues.append(f"LaTeX has mismatched braces: {open_b} open vs {close_b} close.")
        return issues

    def _check_js_syntax(self, content: str, filename: str) -> List[str]:
        """Validate JavaScript syntax in <script> blocks using node --check."""
        if not filename.endswith((".html", ".htm")):
            return []
        # Match only inline <script> blocks (no src= attribute)
        script_blocks = re.findall(r'<script(?:\s(?!src)[^>]*)?>(.+?)</script>', content, re.DOTALL)
        if not script_blocks:
            return []
        # Filter out tiny/empty captures from CDN tags matched across boundaries
        js_code = "\n".join(b for b in script_blocks
                           if len(b.strip()) > 10 and not b.strip().startswith("</script>"))
        if not js_code.strip():
            return []
        with tempfile.NamedTemporaryFile(mode='w', suffix='.js', delete=False, encoding='utf-8') as f:
            f.write(js_code)
            tmp_path = f.name
        try:
            result = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                # Extract the SyntaxError line from node's stderr
                err_lines = result.stderr.strip().split('\n')
                syntax_line = next((l for l in err_lines if 'SyntaxError' in l), err_lines[0] if err_lines else "unknown error")
                return [f"JavaScript syntax error: {syntax_line}. Fix the JS code inside <script> tags."]
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass  # node not available — skip gracefully
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        return []

    _FORM_BLOCK_RE = re.compile(
        r"<form\b[^>]*>(.*?)</form>", re.DOTALL | re.IGNORECASE)
    _BUTTON_TAG_RE = re.compile(r"<button\b([^>]*)>", re.IGNORECASE)
    _TYPE_ATTR_RE = re.compile(
        r'''\btype\s*=\s*["']?(submit|button|reset)''',
        re.IGNORECASE)

    def _check_form_button_types(self, content: str) -> List[str]:
        """Flag <button> elements inside <form> that lack an explicit
        type attribute.

        Rationale: HTML defaults <button> to type="submit", so any
        <button> inside a <form> without type="button" submits the form
        when clicked — the page reloads, JS state resets, and all
        computed outputs vanish. This was the defect that made the
        tip-calculator Gold-mode build ship unusable (2026-04-18):
        clicking "18%" submitted the form and blanked every output."""
        offenders: List[str] = []
        for form_block in self._FORM_BLOCK_RE.findall(content):
            for attrs in self._BUTTON_TAG_RE.findall(form_block):
                if not self._TYPE_ATTR_RE.search(attrs):
                    offenders.append(attrs.strip())
        if not offenders:
            return []
        sample = offenders[0][:60]
        return [
            f"<button> inside <form> is missing type=\"button\" "
            f"(e.g. <button{(' ' + sample) if sample else ''}>). "
            f"HTML defaults <button> to type=\"submit\"; clicking "
            f"submits the form and wipes JS-computed outputs. Add "
            f"type=\"button\" to every non-submit button inside a form."
        ]

    _RUNTIME_SCRIPT = Path(__file__).parent.parent.parent / "scripts" / "check_html_runtime.js"

    def _check_runtime(self, filepath: Path, filename: str) -> List[str]:
        """Run generated HTML in a headless browser and check for JS runtime errors."""
        if not filename.endswith((".html", ".htm")):
            return []
        if not self._RUNTIME_SCRIPT.exists():
            return []
        try:
            import os
            env = os.environ.copy()
            npm_global = subprocess.run(
                ["npm", "root", "-g"], capture_output=True, text=True, timeout=5)
            if npm_global.returncode == 0:
                env["NODE_PATH"] = npm_global.stdout.strip()
            result = subprocess.run(
                ["node", str(self._RUNTIME_SCRIPT), str(filepath.resolve())],
                capture_output=True, text=True, timeout=30, env=env
            )
            stdout = result.stdout.strip()
            if stdout == "SKIP" or stdout == "NO_ERRORS":
                return []
            if result.returncode != 0 and stdout:
                import json
                try:
                    errors = json.loads(stdout)
                    first_err = errors[0] if errors else "unknown runtime error"
                    return [f"JavaScript runtime error: {first_err}. Fix the JS code so it runs without errors in the browser."]
                except json.JSONDecodeError:
                    return [f"JavaScript runtime error: {stdout[:200]}. Fix the JS code."]
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass  # playwright not available — skip gracefully
        return []

    # Phrases that are confirmations, not task descriptions. If user_query
    # matches one of these, context resolution upstream failed.
    _CONFIRMATION_PHRASES = {
        "go ahead", "yes", "do it", "please go ahead", "proceed", "start",
        "begin", "continue", "let's do it", "let's go", "sure", "ok",
        "okay", "yep", "go for it", "ship it", "sounds good", "please",
        "please do", "build it", "let's build it", "make it so",
    }

    def _check_technology_match(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check the output uses the right technology for the task (generic checks only).
        Domain-specific checks live in config/knowledge/*.yaml."""
        issues = []
        query_lower = user_query.lower()
        is_html = filename.endswith((".html", ".htm"))

        # Guard: if user_query is just a confirmation phrase, the pipeline
        # received a context-less handoff. Flag it so the output doesn't
        # get rubber-stamped against a vacuous query.
        query_normalised = query_lower.strip().rstrip(".!")
        if query_normalised in self._CONFIRMATION_PHRASES:
            issues.append(
                "user_query is a confirmation phrase, not a task description — "
                "context was lost during pipeline handoff. Cannot validate."
            )
            return issues

        is_css = filename.endswith(".css")
        js_keywords = ["three.js", "threejs", "webgl", "javascript", "p5.js", "d3.js", "phaser", ".js"]
        web_keywords = ["web", "html", "browser", "canvas", "simulation", "interactive"]
        # Python-explicit keywords override HTML detection
        py_keywords = ["python script", ".py file", "pytorch", "basetrainer",
                       "basedetector", "transformerspec", "torch"]
        expects_python = any(kw in query_lower for kw in py_keywords)
        expects_html = (any(kw in query_lower for kw in js_keywords + web_keywords)
                        and not expects_python)

        # A .css output for a web task is legitimate — the multi-page
        # composition fan-out asks for a stylesheet explicitly and the
        # prompt naturally references "web"/"html"/"pages" as context.
        # Without this guard the tester flips style.css → style.html
        # and the <link rel="stylesheet"> in each page 404s.
        if expects_html and not is_html and not is_css:
            issues.append(f"Task requires HTML/JavaScript but file is {Path(filename).suffix}. Output .html instead.")

        if is_html:
            if 'src="script.js"' in content or "src='script.js'" in content:
                issues.append("References external script.js — ALL JavaScript must be INLINE in <script> tags.")
            if 'href="styles.css"' in content or "href='styles.css'" in content:
                issues.append("References external styles.css — ALL CSS must be INLINE in <style> tags.")
        return issues

    def _check_dependencies(self, content: str, filename: str) -> List[str]:
        """Check for missing Python dependencies (safety net for coder's proactive install)."""
        if not filename.endswith(".py"):
            return []
        try:
            from src.skills.dependency_skill import get_dependency_skill
            skill = get_dependency_skill()
            modules = skill.scan_imports(content)
            missing = skill.check_missing(modules)
            return [f"Missing Python package: {m} (pip install {m})" for m in missing]
        except Exception as e:
            print(f"⚠️ [Tester] Dependency check error: {e}")
            return []

    def _check_completeness(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check functional completeness — generic checks + knowledge-driven domain checks.
        Domain-specific checks (three.js, Rubik's, etc.) live in config/knowledge/*.yaml."""
        issues = []
        is_html = filename.endswith((".html", ".htm"))

        if is_html:
            min_bytes = self.config.get("validation", {}).get("html", {}).get("min_bytes", 200)
            if len(content) < min_bytes:
                issues.append(f"File is only {len(content)} bytes — too short for a real implementation (need {min_bytes}+).")

            # Check for inline JS logic — only when task implies interactivity
            query_lower = user_query.lower()
            interactive_keywords = ["interactive", "simulation", "game", "control", "playable",
                                    "three.js", "threejs", "canvas", "animation", "p5.js", "d3.js",
                                    "phaser", "webgl", "dynamic"]
            if any(kw in query_lower for kw in interactive_keywords):
                script_blocks = re.findall(r'<script(?:\s[^>]*)?>(.+?)</script>', content, re.DOTALL)
                inline_js = "".join(b for b in script_blocks if not b.strip().startswith("//") and len(b.strip()) > 10)
                if len(inline_js.strip()) < 100:
                    issues.append("No substantial inline JavaScript found. Write actual implementation logic in <script> tags, not just CDN imports.")

        else:
            # Apply min_bytes check to all code files (language-agnostic)
            min_bytes = self.config.get("validation", {}).get("python", {}).get("min_bytes", 100)
            if len(content) < min_bytes:
                lang = Path(filename).suffix.lstrip('.') or 'code'
                issues.append(f"File is only {len(content)} bytes — need {min_bytes}+ for a real {lang} implementation.")

        # Domain-specific checks are now called separately in test() for coverage tracking
        return issues

    def _prioritize_feedback(self, issues: List[str], iteration: int) -> str:
        """Return the most important issue to fix next. Early iterations focus on
        structure, later ones on completeness."""
        if not issues:
            return ""
        # Structural issues are always top priority
        structural_keywords = ["truncated", "missing </html>", "syntax error", "code fence", "external"]
        for issue in issues:
            if any(kw in issue.lower() for kw in structural_keywords):
                return issue
        # Return the first completeness issue
        return issues[0]

    def test(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Main entry point. Returns (response_text, next_role)."""
        tester_attempts = state.get("tester_attempts", 0)
        target_filename = state.get("target_filename", "foci.py")
        user_query = state.get("user_query", "")
        task_slug = state.get("task_slug", "")
        sub_project = state.get("sub_project") or None
        version = state.get("output_version", 0)
        from src.skills.slug_resolver import versioned_dir, project_dir
        if task_slug and version > 0:
            out_dir = Path(versioned_dir(task_slug, sub_project, version)).resolve()
        elif task_slug:
            out_dir = Path(project_dir(task_slug, sub_project)).resolve()
        else:
            out_dir = Path("out").resolve()
        filepath = out_dir / target_filename

        print(f"🧪 [Tester] Validating {target_filename} (attempt {tester_attempts + 1}/{self.max_iterations})")

        if not filepath.exists():
            feedback = f"Output file {target_filename} does not exist. Coder must create it."
            if tester_attempts + 1 >= self.max_iterations:
                return f"VALIDATION FAILED (max iterations): {feedback}\nASSIGNED_ROLE: END", "END"
            return f"TESTER FEEDBACK: {feedback}\nASSIGNED_ROLE: coder", "coder"

        try:
            content = filepath.read_text(encoding="utf-8")
        except Exception as e:
            return f"TESTER FEEDBACK: Cannot read file: {e}\nASSIGNED_ROLE: coder", "coder"

        # Run all checks
        all_issues = []
        all_issues.extend(self._check_structural(content, target_filename, user_query))
        all_issues.extend(self._check_technology_match(content, target_filename, user_query))
        all_issues.extend(self._check_dependencies(content, target_filename))

        # For Python scripts that should produce artifacts (PDF, etc.),
        # check that execution succeeded and artifacts were produced.
        # Skip ALL execution checks during intermediate build steps
        # (script is incomplete until the final step adds main()).
        build_steps = state.get("build_steps") or []
        step_idx = state.get("current_step_index", 0)
        is_final_step = not build_steps or step_idx >= len(build_steps) - 1
        if target_filename.endswith(".py") and is_final_step:
            last_msg = state.get("messages", [])[-1].content if state.get("messages") else ""
            if "SCRIPT EXECUTION ERROR:" in last_msg:
                error_text = last_msg.split("SCRIPT EXECUTION ERROR:", 1)[1].strip()[:300]
                all_issues.insert(0, f"Script execution failed: {error_text}. Fix the Python code so it runs without errors.")
            elif "pdf" in user_query.lower() and "produced:" not in last_msg:
                all_issues.insert(0, "Script ran but did not produce a PDF file. Ensure the script saves a .pdf file to the current directory using pdf.output('filename.pdf').")

        # If in build-step mode, validate current step's test criteria
        current_step = state.get("current_step")
        if current_step and current_step.get("test"):
            step_idx = state.get("current_step_index", 0)
            total = len(state.get("build_steps", []))
            step_issues = validate_step_test(content, current_step["test"])
            if step_issues:
                print(f"📋 [Tester] Step {step_idx + 1}/{total} has {len(step_issues)} missing item(s)")
                all_issues.extend([f"Build step {step_idx + 1} — {issue}" for issue in step_issues])
            else:
                print(f"📋 [Tester] Step {step_idx + 1}/{total} acceptance test PASSED")

        all_issues.extend(self._check_completeness(content, target_filename, user_query))

        # Domain-specific checks from config/knowledge/*.yaml. The filename
        # is passed so extension-scoped checks (e.g. LaTeX's \documentclass
        # must-exist) don't fire on HTML files that happen to embed LaTeX
        # fragments like \frac/\sum inside JS strings for MathJax.
        knowledge_issues = apply_tester_checks(content, user_query, target_filename)
        all_issues.extend(knowledge_issues)

        # Validation coverage safeguard: if no checks actually apply to this file type
        # and no domain knowledge covers it, don't rubber-stamp it as PASS.
        # .css is included by default so the multi-page composition
        # style run doesn't loop on the "no validation rules" safeguard.
        # The safeguard exists to prevent rubber-stamping unknown file
        # types, but a style.css written by an explicit composition
        # prompt is unambiguous — there's nothing to rubber-stamp.
        supported_filetypes = set(self.config.get("validation", {}).get("supported_filetypes", [".html", ".htm", ".py", ".css"]))
        file_ext = Path(target_filename).suffix.lower()
        has_build_step_checks = bool(current_step and current_step.get("test"))

        if file_ext not in supported_filetypes and not knowledge_issues and not has_build_step_checks:
            all_issues.append(
                f"No validation rules for {file_ext} files and no domain knowledge configured. "
                f"Output as .html (self-contained, single-file) for full validation coverage, "
                f"or add a knowledge domain in config/knowledge/."
            )

        # Runtime check: only on final step when all static checks pass (avoids
        # expensive browser launch on intermediate steps or already-broken files).
        if not all_issues and is_final_step:
            runtime_issues = self._check_runtime(filepath, target_filename)
            all_issues.extend(runtime_issues)

        if not all_issues:
            print(f"✅ [Tester] {target_filename} PASSED all checks ({len(content)} bytes)")
            return f"VALIDATION PASSED: {target_filename} ({len(content)} bytes) meets all requirements.\nASSIGNED_ROLE: END", "END"

        # Pick the most important issue to fix next
        next_issue = self._prioritize_feedback(all_issues, tester_attempts)
        remaining = len(all_issues) - 1

        print(f"⚠️ [Tester] {target_filename} has {len(all_issues)} issue(s). Priority: {next_issue[:80]}")

        if tester_attempts + 1 >= self.max_iterations:
            print(f"🔒 [Tester] Max iterations ({self.max_iterations}) — accepting best effort")
            # Signal persistent validation failures as a knowledge gap
            if self.signal_bus and len(all_issues) > 0:
                from src.types.signals import AgentSignal
                self.signal_bus.emit(AgentSignal(
                    signal_type="knowledge_gap",
                    severity="medium",
                    source_agent="tester",
                    title=f"Persistent validation failure: {target_filename}",
                    description=f"After {self.max_iterations} iterations, {len(all_issues)} issue(s) remain unresolved: {next_issue}",
                    context={"filename": target_filename, "issues": all_issues[:5], "user_query": user_query[:200]},
                    suggested_fix="Review tester validation rules or add domain knowledge to config/knowledge/",
                ))
            return f"VALIDATION FAILED (max iterations, {len(all_issues)} issues remain): {next_issue}\nASSIGNED_ROLE: END", "END"

        feedback = f"TESTER FEEDBACK: {next_issue}"
        if remaining > 0:
            feedback += f"\n({remaining} more issue(s) to address after this one)"
        return f"{feedback}\nASSIGNED_ROLE: coder", "coder"


# Singleton
_tester_instance = None
def get_tester(signal_bus=None) -> TesterAgent:
    global _tester_instance
    if _tester_instance is None:
        _tester_instance = TesterAgent(signal_bus=signal_bus)
    return _tester_instance
