# src/agents/tester.py
"""TesterAgent — validates output files and provides feedback for iterative refinement.
Loads config from sibling tester.yaml. Routes back to coder with feedback up to max_iterations.
"""
import ast
import re
from typing import Tuple, Dict, Any
from pathlib import Path
import yaml
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.adapters.foci_backend_adapter import get_llm
from src.skills.file_skill import get_file_skill

# Load config from sibling YAML
_TESTER_YAML = Path(__file__).parent / "tester.yaml"
try:
    with open(_TESTER_YAML, encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f)
except Exception:
    _CONFIG = {"validation": {"html": {}, "python": {}, "max_iterations": 5}}


class TesterAgent:
    """Validates output files against quality criteria. Routes back to coder
    with specific feedback when validation fails (up to max_iterations)."""

    def __init__(self, llm=None):
        print("🧪 [Tester] Initializing with validation config...")
        self.llm = llm if llm is not None else get_llm(temperature=0.0)
        self.use_mock = self.llm is None
        self.file_skill = get_file_skill()
        self.config = _CONFIG
        self.max_iterations = self.config.get("validation", {}).get("max_iterations", 5)
        print(f"✅ [Tester] Ready (max_iterations: {self.max_iterations})")

    def _validate_file(self, filepath: str, user_query: str = "") -> Tuple[bool, str]:
        """Read and validate the output file. Returns (passed, feedback)."""
        path = Path(filepath)
        if not path.exists():
            return False, f"Output file does not exist: {path.name}. Coder must write the file."

        try:
            content = path.read_text(encoding="utf-8")
        except Exception as e:
            return False, f"Cannot read output file: {e}"

        is_html = path.suffix in (".html", ".htm")
        html_cfg = self.config.get("validation", {}).get("html", {})
        py_cfg = self.config.get("validation", {}).get("python", {})
        issues = []

        # Check if file type matches task requirements
        query_lower = user_query.lower()
        js_keywords = ["three.js", "threejs", "webgl", "javascript", "p5.js", "d3.js", "phaser", ".js"]
        web_keywords = ["web", "html", "browser", "canvas", "simulation", "interactive"]
        expects_html = any(kw in query_lower for kw in js_keywords + web_keywords)
        if expects_html and not is_html:
            issues.append(f"Task requires HTML/JavaScript output (mentions {', '.join(kw for kw in js_keywords + web_keywords if kw in query_lower)}), but file is {path.suffix}. Output a complete .html file instead.")

        if is_html:
            min_bytes = html_cfg.get("min_bytes", 200)
            if len(content) < min_bytes:
                issues.append(f"File is too short ({len(content)} bytes, need {min_bytes}+). Write a complete implementation.")
            if html_cfg.get("require_doctype", True) and "<!DOCTYPE" not in content.upper()[:50]:
                issues.append("Missing <!DOCTYPE html> declaration at the start.")
            if html_cfg.get("require_closing_html", True) and "</html>" not in content:
                issues.append("HTML is truncated — missing </html> closing tag. Output the COMPLETE file.")
            if html_cfg.get("require_script_for_interactive", True):
                interactive_keywords = ["game", "tetris", "bingo", "snake", "pong", "interactive", "canvas", "animation",
                                        "simulation", "cube", "3d", "three.js", "webgl"]
                if any(kw in query_lower for kw in interactive_keywords) and "<script" not in content:
                    issues.append("Interactive task requires <script> with logic, but none found.")
                # Check that requested libraries are actually included
                if "three.js" in query_lower or "threejs" in query_lower:
                    if "three" not in content.lower():
                        issues.append("Task requires three.js but the library is not loaded. Include a <script> tag loading three.js from CDN.")
                # Check that it's truly self-contained (no external file refs)
                if 'src="script.js"' in content or "src='script.js'" in content:
                    issues.append("References external script.js that doesn't exist. All JavaScript must be INLINE in <script> tags within the HTML file.")
                if 'href="styles.css"' in content or "href='styles.css'" in content:
                    issues.append("References external styles.css that doesn't exist. All CSS must be INLINE in <style> tags within the HTML file.")
                # Check there's actual JS logic (not just CDN imports)
                script_blocks = re.findall(r'<script(?:\s[^>]*)?>(.+?)</script>', content, re.DOTALL)
                inline_js = "".join(script_blocks)
                if len(inline_js.strip()) < 50:
                    issues.append("No meaningful inline JavaScript found. The file only has CDN imports but no actual implementation code. Write ALL game/simulation logic inline in <script> tags.")
            # Check for code fence contamination
            if content.strip().startswith("```"):
                issues.append("File starts with markdown code fence (```). Strip all markdown fences — output only raw HTML.")
        else:
            min_bytes = py_cfg.get("min_bytes", 100)
            if len(content) < min_bytes:
                issues.append(f"File is too short ({len(content)} bytes, need {min_bytes}+). Write a complete implementation.")
            if py_cfg.get("require_parseable", True):
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    issues.append(f"Python syntax error at line {e.lineno}: {e.msg}. Fix the syntax.")
            if content.strip().startswith("```"):
                issues.append("File starts with markdown code fence (```). Strip all markdown fences — output only raw Python.")

        if issues:
            feedback = f"Validation FAILED for {path.name}:\n" + "\n".join(f"  - {i}" for i in issues)
            return False, feedback

        return True, f"Validation PASSED for {path.name} ({len(content)} bytes)."

    def test(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Main entry point — called by pa_runtime.tester_node.
        Returns (response_text, next_role)."""
        tester_attempts = state.get("tester_attempts", 0)
        target_filename = state.get("target_filename", "foci.py")
        user_query = state.get("user_query", "")
        out_dir = Path("out").resolve()
        filepath = str(out_dir / target_filename)

        print(f"🧪 [Tester] Validating {target_filename} (attempt {tester_attempts + 1}/{self.max_iterations})")

        passed, feedback = self._validate_file(filepath, user_query)

        if passed:
            print(f"✅ [Tester] {target_filename} PASSED validation")
            response = f"VALIDATION PASSED: {feedback}\nASSIGNED_ROLE: END"
            return response, "END"

        # Validation failed
        print(f"⚠️ [Tester] {target_filename} FAILED: {feedback}")

        if tester_attempts + 1 >= self.max_iterations:
            print(f"🔒 [Tester] Max iterations ({self.max_iterations}) reached — accepting best effort")
            response = f"VALIDATION FAILED (max iterations reached): {feedback}\nASSIGNED_ROLE: END"
            return response, "END"

        # Route back to coder with feedback
        response = f"VALIDATION FAILED: {feedback}\nASSIGNED_ROLE: coder"
        return response, "coder"


# Singleton
_tester_instance = None
def get_tester() -> TesterAgent:
    global _tester_instance
    if _tester_instance is None:
        _tester_instance = TesterAgent()
    return _tester_instance
