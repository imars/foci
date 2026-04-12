"""Integration tests — Rubik's Cube decomposition with small LLMs.

Two approaches tested:
1. DIFF-BASED: Model outputs ONLY the new code snippet per step, spliced into
   the growing file programmatically. Drastically reduces per-step token count.
2. CLOUD MODEL: Full-file regeneration but using deepseek-v3.1:671b-cloud
   which generates tokens fast enough to handle the full file.

Mark: @pytest.mark.integration
"""
import json
import re
import time
import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime.knowledge import (
    get_build_steps, validate_step_test, get_coder_rules,
    apply_tester_checks, splice_step_output, apply_template_step,
)
from src.agents.tester import TesterAgent


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------

RUBIK_QUERY = "Create a playable rubik's cube 3d simulation with three.js"


@pytest.fixture(scope="module", autouse=True)
def _chdir_to_project():
    import os
    old = os.getcwd()
    os.chdir(Path(__file__).parent.parent)
    import src.runtime.knowledge as k
    k._cache = None
    yield
    os.chdir(old)


# Build steps are loaded from config/knowledge/threejs.yaml via get_build_steps().
# No hardcoded steps — the YAML is the single source of truth.


# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

@dataclass
class RubikStepResult:
    step_index: int
    step_description: str
    test_string: str
    passed: bool
    issues: list[str] = field(default_factory=list)
    attempts: int = 1
    content_bytes: int = 0


@dataclass
class RubikTestResult:
    model: str
    mode: str
    success: bool
    steps_passed: int = 0
    steps_total: int = 0
    total_bytes: int = 0
    total_attempts: int = 0
    step_results: list[dict] = field(default_factory=list)
    tester_issues: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    raw_output_preview: str = ""


def _save_result(result: RubikTestResult, results_dir: Path):
    results_dir.mkdir(exist_ok=True)
    filename = f"rubik_{result.model.replace(':', '-')}_{result.mode}_{int(time.time())}.json"
    (results_dir / filename).write_text(json.dumps(asdict(result), indent=2))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_ollama_llm(model_name: str, num_predict: int = 2048):
    from langchain_ollama import ChatOllama
    is_cloud = "cloud" in model_name
    return ChatOllama(
        model=model_name,
        temperature=0.3,
        timeout=600 if is_cloud else 300,
        num_predict=num_predict,
    )


def _extract_code(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```\w*\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[0].strip()
    cleaned = re.sub(r"^```\w*\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    return cleaned


def _run_rubik_tester_checks(content: str) -> list[str]:
    tester = TesterAgent(llm=None)
    issues = []
    issues.extend(tester._check_structural(content, "rubik.html", RUBIK_QUERY))
    issues.extend(tester._check_technology_match(content, "rubik.html", RUBIK_QUERY))
    issues.extend(tester._check_completeness(content, "rubik.html", RUBIK_QUERY))
    return issues


def _print_step_report(result: RubikTestResult):
    print(f"\n{'='*70}")
    print(f"  [{result.model}] {result.mode}: {result.steps_passed}/{result.steps_total} steps, "
          f"{result.total_bytes} bytes, {result.duration_seconds}s")
    print(f"{'='*70}")
    for sr in result.step_results:
        icon = "✅" if sr["passed"] else "❌"
        print(f"  {icon} Step {sr['step_index']:2d}: {'PASS' if sr['passed'] else 'FAIL'} "
              f"({sr['attempts']} att, {sr['content_bytes']}B) — {sr['step_description'][:50]}")
        if sr["issues"]:
            for issue in sr["issues"][:2]:
                print(f"          └─ {issue}")
    if result.tester_issues:
        print(f"  Final tester issues: {len(result.tester_issues)}")
        for issue in result.tester_issues[:5]:
            print(f"    - {issue[:80]}")


# ---------------------------------------------------------------------------
# APPROACH A: Diff-based generation (local small models)
# Steps are loaded from config/knowledge/threejs.yaml — single source of truth.
# ---------------------------------------------------------------------------

DIFF_SYSTEM = """\
/no_think
You are a code generator. Output ONLY the requested JavaScript/HTML snippet.
No explanations, no markdown fences, no full-file output.
Output JUST the new code to add — nothing else."""


def _test_rubik_diffbased(model_name: str, results_dir: Path) -> RubikTestResult:
    """Diff-based: model outputs ONLY the snippet, we splice it in.
    Steps come from the knowledge YAML — no hardcoded step list."""
    steps = get_build_steps(RUBIK_QUERY)
    assert steps, "No build steps found for rubik query — check config/knowledge/threejs.yaml"

    llm = _get_ollama_llm(model_name, num_predict=2048)
    start = time.time()

    content = ""
    step_results = []
    total_attempts = 0

    for i, step in enumerate(steps):
        passed = False
        attempts = 0

        if step.get("skip_llm"):
            # Static template step — no LLM needed
            content = apply_template_step(step)
            passed = len(validate_step_test(content, step["test"])) == 0
            step_results.append(asdict(RubikStepResult(
                step_index=i,
                step_description=step["step"][:80],
                test_string=step["test"],
                passed=passed,
                content_bytes=len(content),
            )))
            continue

        diff_hint = step.get("diff_hint")

        for attempt in range(2):  # 1 retry max
            attempts += 1
            total_attempts += 1

            prompt = f"{DIFF_SYSTEM}\n\n"

            if attempt > 0:
                issues = validate_step_test(content, step["test"])
                prompt += f"Previous attempt was missing: {'; '.join(issues)}\n\n"

            prompt += (
                f"The current file is {len(content)} bytes of HTML/JS for a Rubik's cube.\n"
                f"I will splice your output into the file automatically.\n\n"
                f"TASK: {step['step']}\n\n"
                f"REQUIRED PATTERNS (must appear in your output):\n  {step['test']}\n\n"
                f"Output ONLY the code snippet:"
            )

            try:
                response = llm.invoke(prompt)
                snippet = _extract_code(response.content.strip())
            except Exception as e:
                print(f"  ⚠️ Step {i} attempt {attempt+1} error: {e}")
                continue

            if not snippet or len(snippet.strip()) < 10:
                continue

            # Splice into the growing file using shared splice logic
            candidate = splice_step_output(content, snippet, "rubik.html", diff_hint=diff_hint)

            # Check step test against the FULL file
            issues = validate_step_test(candidate, step["test"])
            if not issues:
                content = candidate
                passed = True
                break
            else:
                # Also check just the snippet — patterns might be there
                snippet_issues = validate_step_test(snippet, step["test"])
                if not snippet_issues:
                    content = candidate
                    passed = True
                    break
                # Keep the candidate if it's bigger (progress even if test fails)
                if len(candidate) > len(content):
                    content = candidate

        step_results.append(asdict(RubikStepResult(
            step_index=i,
            step_description=step["step"][:80],
            test_string=step["test"],
            passed=passed,
            issues=validate_step_test(content, step["test"]) if not passed else [],
            attempts=attempts,
            content_bytes=len(content),
        )))

    duration = time.time() - start
    tester_issues = _run_rubik_tester_checks(content) if content else ["Empty"]

    steps_passed = sum(1 for sr in step_results if sr["passed"])
    result = RubikTestResult(
        model=model_name, mode="diff-based",
        success=steps_passed == len(steps),
        steps_passed=steps_passed, steps_total=len(steps),
        total_bytes=len(content), total_attempts=total_attempts,
        step_results=step_results, tester_issues=tester_issues,
        duration_seconds=round(duration, 2),
        raw_output_preview=content[:500],
    )
    _save_result(result, results_dir)
    _print_step_report(result)
    return result


# ---------------------------------------------------------------------------
# APPROACH B: Full-file with cloud model
# ---------------------------------------------------------------------------

CLOUD_SYSTEM = """\
/no_think
You are a code generator building a Rubik's Cube with three.js.
Output ONLY raw HTML code, no explanations, no markdown fences.
When extending existing code, output the COMPLETE updated file.
Do NOT use OrbitControls. Use THREE.WebGLRenderer (not THREE.Renderer).
Use quaternion.premultiply for rotation, Math.round for snapping."""


def _test_rubik_cloud(model_name: str, steps: list, results_dir: Path) -> RubikTestResult:
    """Full-file regeneration with a fast cloud model."""
    llm = _get_ollama_llm(model_name, num_predict=8192)
    domain_rules = get_coder_rules(RUBIK_QUERY)
    start = time.time()

    content = ""
    step_results = []
    total_attempts = 0

    for i, step in enumerate(steps):
        passed = False
        attempts = 0

        for attempt in range(2):
            attempts += 1
            total_attempts += 1

            if content:
                prompt = f"{CLOUD_SYSTEM}\n\n"
                if domain_rules:
                    prompt += f"{domain_rules}\n\n"
                prompt += f"Current code:\n```\n{content}\n```\n\n"
                if attempt > 0:
                    issues = validate_step_test(content, step["test"])
                    prompt += f"TESTER FEEDBACK: {'; '.join(issues)}\n\n"
                prompt += (
                    f"BUILD STEP {i+1}/{len(steps)}: {step['step']}\n"
                    f"ACCEPTANCE TEST: {step['test']}\n\n"
                    f"Output the COMPLETE updated file:"
                )
            else:
                prompt = (
                    f"{CLOUD_SYSTEM}\n\nTask: {RUBIK_QUERY}\n\n"
                )
                if domain_rules:
                    prompt += f"{domain_rules}\n\n"
                prompt += (
                    f"BUILD STEP 1/{len(steps)}: {step['step']}\n"
                    f"ACCEPTANCE TEST: {step['test']}\n\n"
                    f"Output the complete HTML file:"
                )

            try:
                response = llm.invoke(prompt)
                candidate = _extract_code(response.content.strip())
            except Exception as e:
                print(f"  ⚠️ Step {i} attempt {attempt+1} error: {e}")
                continue

            if not candidate or len(candidate) < 20:
                continue

            issues = validate_step_test(candidate, step["test"])
            if not issues:
                content = candidate
                passed = True
                break
            elif len(candidate) > len(content):
                content = candidate

        step_results.append(asdict(RubikStepResult(
            step_index=i,
            step_description=step["step"][:80],
            test_string=step["test"],
            passed=passed,
            issues=validate_step_test(content, step["test"]) if not passed else [],
            attempts=attempts,
            content_bytes=len(content),
        )))

    duration = time.time() - start
    tester_issues = _run_rubik_tester_checks(content) if content else ["Empty"]

    steps_passed = sum(1 for sr in step_results if sr["passed"])
    result = RubikTestResult(
        model=model_name, mode="cloud-fullfile",
        success=steps_passed == len(steps),
        steps_passed=steps_passed, steps_total=len(steps),
        total_bytes=len(content), total_attempts=total_attempts,
        step_results=step_results, tester_issues=tester_issues,
        duration_seconds=round(duration, 2),
        raw_output_preview=content[:500],
    )
    _save_result(result, results_dir)
    _print_step_report(result)
    return result


# ---------------------------------------------------------------------------
# Monolithic baseline (for comparison)
# ---------------------------------------------------------------------------

MONOLITHIC_PROMPT = """\
/no_think
You are a code generator. Output ONLY raw HTML code, no explanations, no markdown fences.
Create a playable Rubik's Cube 3D simulation. Single self-contained HTML file.
Load three.js r128 from CDN. 3x3x3 cube with 26 cubies, proper face colors.
Camera orbit via spherical coords (not cubeGroup rotation). Mouse drag orbit.
rotateFace with quaternion premultiply. Keyboard U/R/F/D/L/B. Scramble + Solve buttons.
Use WebGLRenderer, MeshLambertMaterial, Math.round for snapping. No OrbitControls.
Output the complete HTML file now:"""


def _test_rubik_monolithic(model_name: str, steps: list, results_dir: Path) -> RubikTestResult:
    llm = _get_ollama_llm(model_name, num_predict=8192 if "cloud" in model_name else 6144)
    start = time.time()

    try:
        response = llm.invoke(MONOLITHIC_PROMPT)
        content = _extract_code(response.content.strip())
    except Exception as e:
        print(f"  ⚠️ Monolithic LLM error: {e}")
        content = ""

    duration = time.time() - start
    tester_issues = _run_rubik_tester_checks(content) if content else ["Empty"]

    step_results = []
    for i, step in enumerate(steps):
        issues = validate_step_test(content or "", step["test"])
        step_results.append(asdict(RubikStepResult(
            step_index=i, step_description=step["step"][:80],
            test_string=step["test"], passed=len(issues) == 0,
            issues=issues, content_bytes=len(content or ""),
        )))

    steps_passed = sum(1 for sr in step_results if sr["passed"])
    result = RubikTestResult(
        model=model_name, mode="monolithic",
        success=len(tester_issues) == 0 and steps_passed == len(steps),
        steps_passed=steps_passed, steps_total=len(steps),
        total_bytes=len(content or ""), total_attempts=1,
        step_results=step_results, tester_issues=tester_issues,
        duration_seconds=round(duration, 2),
        raw_output_preview=(content or "")[:500],
    )
    _save_result(result, results_dir)
    _print_step_report(result)
    return result


# ---------------------------------------------------------------------------
# Unit tests — knowledge base
# ---------------------------------------------------------------------------

class TestRubikKnowledge:
    def test_rubik_steps_load(self):
        steps = get_build_steps(RUBIK_QUERY)
        assert len(steps) >= 7  # 7 all-template steps (post all-template protocol)

    def test_each_step_has_test(self):
        steps = get_build_steps(RUBIK_QUERY)
        for i, step in enumerate(steps):
            assert "step" in step and "test" in step
            assert len(step["test"].strip()) > 0, f"Step {i} has empty test"

    def test_domain_rules_loaded(self):
        rules = get_coder_rules(RUBIK_QUERY)
        assert "WebGLRenderer" in rules

    def test_tester_checks_loaded(self):
        issues = apply_tester_checks("<html><script>var x=1;</script></html>", RUBIK_QUERY)
        assert len(issues) > 0

    def test_template_step_exists(self):
        """The first step should be a skip_llm template step."""
        steps = get_build_steps(RUBIK_QUERY)
        assert steps[0].get("skip_llm"), "First step should be skip_llm template"
        assert "template" in steps[0], "Template step needs template field"
        content = apply_template_step(steps[0])
        assert "DOCTYPE" in content
        assert "three.min.js" in content


# ---------------------------------------------------------------------------
# Integration: Diff-based with local models
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(1200)
class TestRubikDiffBased:
    """Diff-based approach: model outputs ONLY snippets, we splice them in."""

    def test_qwen3_4b_diffbased(self, has_qwen3_4b, results_dir):
        result = _test_rubik_diffbased("qwen3:4b", results_dir)
        assert result.steps_passed > 0, "Should pass at least some steps"

    def test_qwen3_1_7b_diffbased(self, has_qwen3_1_7b, results_dir):
        result = _test_rubik_diffbased("qwen3:1.7b", results_dir)
        assert result.steps_passed > 0, "Should pass at least some steps"


# ---------------------------------------------------------------------------
# Integration: Cloud model full-file
# ---------------------------------------------------------------------------

def _has_cloud_model():
    import urllib.request
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
        data = json.loads(req.read())
        return any("671b-cloud" in m["name"] for m in data.get("models", []))
    except Exception:
        return False


@pytest.fixture(scope="session")
def has_cloud_model(ollama_available):
    if not _has_cloud_model():
        pytest.skip("deepseek-v3.1:671b-cloud not available")


@pytest.mark.integration
@pytest.mark.timeout(1800)
class TestRubikCloud:
    MODEL = "deepseek-v3.1:671b-cloud"

    def test_cloud_decomposed(self, has_cloud_model, results_dir):
        steps = get_build_steps(RUBIK_QUERY)
        result = _test_rubik_cloud(self.MODEL, steps, results_dir)

    def test_cloud_monolithic(self, has_cloud_model, results_dir):
        steps = get_build_steps(RUBIK_QUERY)
        result = _test_rubik_monolithic(self.MODEL, steps, results_dir)

    def test_cloud_comparison(self, has_cloud_model, results_dir):
        steps = get_build_steps(RUBIK_QUERY)
        mono = _test_rubik_monolithic(self.MODEL, steps, results_dir)
        decomp = _test_rubik_cloud(self.MODEL, steps, results_dir)

        print(f"\n{'='*70}")
        print(f"  CLOUD MODEL RUBIK COMPARISON")
        print(f"  Monolithic:  {mono.steps_passed}/{mono.steps_total}")
        print(f"  Decomposed:  {decomp.steps_passed}/{decomp.steps_total}")
        print(f"  Advantage:   {decomp.steps_passed - mono.steps_passed:+d}")
        print(f"{'='*70}")

        (results_dir / "rubik_cloud_comparison.json").write_text(json.dumps({
            "model": self.MODEL, "task": "rubik",
            "monolithic_steps": mono.steps_passed,
            "decomposed_steps": decomp.steps_passed,
            "advantage": decomp.steps_passed - mono.steps_passed,
        }, indent=2))


# ---------------------------------------------------------------------------
# Cross-approach comparison
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(2400)
class TestRubikApproachComparison:
    """Compare diff-based local vs cloud full-file."""

    def test_diffbased_vs_cloud(self, has_qwen3_4b, has_cloud_model, results_dir):
        steps = get_build_steps(RUBIK_QUERY)

        local_diff = _test_rubik_diffbased("qwen3:4b", results_dir)
        cloud_full = _test_rubik_cloud("deepseek-v3.1:671b-cloud", steps, results_dir)

        print(f"\n{'='*70}")
        print(f"  APPROACH COMPARISON: RUBIK'S CUBE")
        print(f"  qwen3:4b diff-based:       {local_diff.steps_passed}/{local_diff.steps_total} steps, {local_diff.duration_seconds}s")
        print(f"  deepseek-671b cloud full:   {cloud_full.steps_passed}/{cloud_full.steps_total} steps, {cloud_full.duration_seconds}s")
        print(f"{'='*70}")

        (results_dir / "rubik_approach_comparison.json").write_text(json.dumps({
            "local_model": "qwen3:4b", "local_mode": "diff-based",
            "cloud_model": "deepseek-v3.1:671b-cloud", "cloud_mode": "cloud-fullfile",
            "local_steps": local_diff.steps_passed,
            "cloud_steps": cloud_full.steps_passed,
            "local_duration": local_diff.duration_seconds,
            "cloud_duration": cloud_full.duration_seconds,
        }, indent=2))
