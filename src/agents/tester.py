# src/agents/tester.py
"""TesterAgent — validates output files and provides incremental build guidance.
Loads config from sibling tester.yaml. Routes back to coder with specific
next-step feedback for iterative development."""
import ast
import re
from typing import Tuple, Dict, Any, List
from pathlib import Path
import yaml
from src.skills.file_skill import get_file_skill

# Load config from sibling YAML
_TESTER_YAML = Path(__file__).parent / "tester.yaml"
try:
    with open(_TESTER_YAML, encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f)
except Exception:
    _CONFIG = {"validation": {"html": {}, "python": {}, "max_iterations": 5}}


class TesterAgent:
    """Validates output files and provides incremental build guidance.
    Routes back to coder with specific next-step instructions."""

    def __init__(self, llm=None):
        print("🧪 [Tester] Initializing with validation config...")
        self.llm = llm
        self.file_skill = get_file_skill()
        self.config = _CONFIG
        self.max_iterations = self.config.get("validation", {}).get("max_iterations", 5)
        print(f"✅ [Tester] Ready (max_iterations: {self.max_iterations})")

    def _check_structural(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check structural validity (closing tags, syntax, etc.)."""
        issues = []
        is_html = filename.endswith((".html", ".htm"))
        html_cfg = self.config.get("validation", {}).get("html", {})
        py_cfg = self.config.get("validation", {}).get("python", {})

        if content.strip().startswith("```"):
            issues.append("File starts with markdown code fence (```). Strip ALL markdown — output raw code only.")
            return issues  # fatal, don't check further

        if is_html:
            if html_cfg.get("require_doctype", True) and "<!DOCTYPE" not in content.upper()[:50]:
                issues.append("Missing <!DOCTYPE html> at the start.")
            if html_cfg.get("require_closing_html", True) and "</html>" not in content:
                issues.append("HTML is truncated — missing </html>. Output the COMPLETE file.")
        else:
            if py_cfg.get("require_parseable", True):
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    issues.append(f"Python syntax error at line {e.lineno}: {e.msg}.")
        return issues

    def _check_technology_match(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check the output uses the right technology for the task."""
        issues = []
        query_lower = user_query.lower()
        is_html = filename.endswith((".html", ".htm"))

        js_keywords = ["three.js", "threejs", "webgl", "javascript", "p5.js", "d3.js", "phaser", ".js"]
        web_keywords = ["web", "html", "browser", "canvas", "simulation", "interactive"]
        expects_html = any(kw in query_lower for kw in js_keywords + web_keywords)

        if expects_html and not is_html:
            issues.append(f"Task requires HTML/JavaScript but file is {Path(filename).suffix}. Output .html instead.")

        if is_html:
            if "three.js" in query_lower or "threejs" in query_lower:
                if "three" not in content.lower():
                    issues.append("Task requires three.js — add <script src=\"https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js\"></script>.")
            if 'src="script.js"' in content or "src='script.js'" in content:
                issues.append("References external script.js — ALL JavaScript must be INLINE in <script> tags.")
            if 'href="styles.css"' in content or "href='styles.css'" in content:
                issues.append("References external styles.css — ALL CSS must be INLINE in <style> tags.")
        return issues

    def _check_completeness(self, content: str, filename: str, user_query: str) -> List[str]:
        """Check functional completeness — does the code actually implement the task?"""
        issues = []
        is_html = filename.endswith((".html", ".htm"))
        query_lower = user_query.lower()

        if is_html:
            min_bytes = self.config.get("validation", {}).get("html", {}).get("min_bytes", 200)
            if len(content) < min_bytes:
                issues.append(f"File is only {len(content)} bytes — too short for a real implementation (need {min_bytes}+).")

            # Check for inline JS logic
            script_blocks = re.findall(r'<script(?:\s[^>]*)?>(.+?)</script>', content, re.DOTALL)
            # Filter out CDN-only script tags
            inline_js = "".join(b for b in script_blocks if not b.strip().startswith("//") and len(b.strip()) > 10)
            if len(inline_js.strip()) < 100:
                issues.append("No substantial inline JavaScript found. Write actual implementation logic in <script> tags, not just CDN imports.")

            # Check for task-specific implementation markers
            if "three.js" in query_lower or "threejs" in query_lower or "three" in content.lower():
                if "THREE.Scene" not in content and "new THREE" not in content:
                    issues.append("three.js is loaded but no THREE objects created. Add: scene, camera, renderer, and geometry.")
                # OrbitControls is NOT in the base three.js CDN — it will crash
                if "OrbitControls" in content and "OrbitControls.js" not in content and "addons" not in content:
                    issues.append("OrbitControls is NOT included in the base three.js CDN build. Remove it and implement manual mouse drag rotation using mousedown/mousemove/mouseup events instead.")
                # MeshBasicMaterial has no shading — looks flat/ugly for 3D
                if "MeshBasicMaterial" in content and "MeshLambertMaterial" not in content and "MeshPhongMaterial" not in content and "MeshStandardMaterial" not in content:
                    issues.append("MeshBasicMaterial has no lighting/shading. Use MeshLambertMaterial or MeshPhongMaterial with AmbientLight + DirectionalLight for proper 3D appearance.")
            if "rubik" in query_lower or ("cube" in query_lower and "3x3" in query_lower):
                # Check for 3x3x3 structure — count actual Mesh instantiations (not MeshMaterial)
                mesh_count = len(re.findall(r'new THREE\.Mesh\(', content))
                has_cube_loop = bool(re.search(r'for\s*\(.*(?:cube|mesh|box|piece|block)', content, re.IGNORECASE))
                if mesh_count < 3 and not has_cube_loop:
                    issues.append(f"A Rubik's cube needs 26 visible cubies (3x3x3 minus center). Found only {mesh_count} mesh(es) and no loop creating them. Use nested for-loops to create a 3x3x3 grid of small colored cubes.")
            elif "rubik" in query_lower:
                mesh_count = len(re.findall(r'new THREE\.Mesh\(', content))
                has_cube_loop = bool(re.search(r'for\s*\(', content))
                if mesh_count < 3 and not has_cube_loop:
                    issues.append(f"A Rubik's cube needs 26 visible cubies (3x3x3). Found only {mesh_count} mesh(es). Use nested for-loops (x,y,z from -1 to 1) to create small cubes with different colored faces.")
            if "rubik" in query_lower and "playable" in query_lower:
                # A playable Rubik's cube must have face rotation logic
                has_rotation = bool(re.search(r'rotateFace|rotate_face|rotateLayer|applyQuaternion|setFromAxisAngle', content))
                has_keydown = "keydown" in content or "keypress" in content
                if not has_rotation:
                    issues.append("A playable Rubik's cube needs face rotation logic (e.g. rotateFace function using Quaternion.setFromAxisAngle). Add keyboard-driven face rotations for U/R/F/D/L/B keys.")
                if not has_keydown:
                    issues.append("No keyboard controls found. Add keydown event listener for face rotations (U/R/F/D/L/B keys, shift for counter-clockwise).")
            if any(kw in query_lower for kw in ["interactive", "simulation", "game", "control"]):
                if "addEventListener" not in content and "onclick" not in content.lower():
                    issues.append("No user interaction found. Add mouse/keyboard event listeners for interactivity.")
        else:
            min_bytes = self.config.get("validation", {}).get("python", {}).get("min_bytes", 100)
            if len(content) < min_bytes:
                issues.append(f"File is only {len(content)} bytes — need {min_bytes}+ for a real implementation.")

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
        all_issues.extend(self._check_completeness(content, target_filename, user_query))

        if not all_issues:
            print(f"✅ [Tester] {target_filename} PASSED all checks ({len(content)} bytes)")
            return f"VALIDATION PASSED: {target_filename} ({len(content)} bytes) meets all requirements.\nASSIGNED_ROLE: END", "END"

        # Pick the most important issue to fix next
        next_issue = self._prioritize_feedback(all_issues, tester_attempts)
        remaining = len(all_issues) - 1

        print(f"⚠️ [Tester] {target_filename} has {len(all_issues)} issue(s). Priority: {next_issue[:80]}")

        if tester_attempts + 1 >= self.max_iterations:
            print(f"🔒 [Tester] Max iterations ({self.max_iterations}) — accepting best effort")
            return f"VALIDATION FAILED (max iterations, {len(all_issues)} issues remain): {next_issue}\nASSIGNED_ROLE: END", "END"

        feedback = f"TESTER FEEDBACK: {next_issue}"
        if remaining > 0:
            feedback += f"\n({remaining} more issue(s) to address after this one)"
        return f"{feedback}\nASSIGNED_ROLE: coder", "coder"


# Singleton
_tester_instance = None
def get_tester() -> TesterAgent:
    global _tester_instance
    if _tester_instance is None:
        _tester_instance = TesterAgent()
    return _tester_instance
