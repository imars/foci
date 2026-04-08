"""Integration tests — decomposed vs monolithic code generation with small LLMs.

Core hypothesis: small LLMs (qwen3:1.7b, qwen3:4b) succeed on decomposed tasks
but fail on monolithic prompts for the same task.

These tests hit real Ollama models. Mark: @pytest.mark.integration
"""
import json
import time
import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime.knowledge import validate_step_test, get_build_steps, apply_tester_checks
from src.agents.tester import TesterAgent

# ---------------------------------------------------------------------------
# Test task definition
# ---------------------------------------------------------------------------

COUNTER_TASK = "Create an HTML page with a click counter. It should have a div showing the count, a button to increment it, and JavaScript logic."

COUNTER_STEPS = [
    {
        "step": "Create HTML boilerplate: <!DOCTYPE html>, <html>, <head> with <title>, <body>, closing </body> and </html> tags.",
        "test": "DOCTYPE, </html>, </body>, <title>",
    },
    {
        "step": "Add a <div id='count'>0</div> inside the body to display the current count.",
        "test": 'id="count"',
    },
    {
        "step": "Add a <button> element with an onclick attribute that calls an increment() function.",
        "test": "<button, onclick, increment",
    },
    {
        "step": "Add a <script> tag with: a count variable initialized to 0, an increment() function that increments count and updates the div using document.getElementById('count').textContent = count.",
        "test": "getElementById, textContent, function increment",
    },
]

MONOLITHIC_PROMPT = f"""\
/no_think
You are a code generator. Output ONLY raw HTML code, no explanations, no markdown fences.

Task: {COUNTER_TASK}

Requirements:
- Single self-contained HTML file
- All CSS inline in <style> tags
- All JavaScript inline in <script> tags
- Must have <!DOCTYPE html> and proper closing tags
- Counter display in a <div id="count">0</div>
- Button with onclick calling increment()
- JavaScript: getElementById to update textContent

Output the complete HTML file now:"""

STEP_SYSTEM = """\
/no_think
You are a code generator. Output ONLY raw HTML/code, no explanations, no markdown fences.
When given existing code to extend, output the COMPLETE updated file with your additions.
Do NOT remove any existing code."""


# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

@dataclass
class StepResult:
    step_index: int
    step_description: str
    test_string: str
    passed: bool
    issues: list[str] = field(default_factory=list)
    attempts: int = 1


@dataclass
class TestRunResult:
    model: str
    mode: str  # "monolithic" or "decomposed"
    task: str
    success: bool
    total_bytes: int = 0
    total_attempts: int = 0
    step_results: list[dict] = field(default_factory=list)
    structural_issues: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    raw_output: str = ""


def _save_result(result: TestRunResult, results_dir: Path):
    """Save test result as JSON for later analysis."""
    results_dir.mkdir(exist_ok=True)
    filename = f"{result.model.replace(':', '-')}_{result.mode}_{int(time.time())}.json"
    (results_dir / filename).write_text(json.dumps(asdict(result), indent=2))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_ollama_llm(model_name: str):
    """Create a ChatOllama instance for the given model.
    Disables qwen3 thinking mode for faster, more predictable output."""
    from langchain_ollama import ChatOllama
    # qwen3 models default to "thinking" mode which adds <think>...</think>
    # preamble. Disable it for faster code generation.
    extra_kwargs = {}
    if "qwen3" in model_name:
        extra_kwargs["extra_body"] = {"options": {"num_ctx": 4096}}
    return ChatOllama(
        model=model_name,
        temperature=0.3,
        timeout=300,
        num_predict=2048,
        **extra_kwargs,
    )


def _extract_code(text: str) -> str:
    """Extract code from LLM response, stripping markdown fences and think blocks."""
    import re
    if not text:
        return ""
    # Strip qwen3 thinking blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```\w*\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[0].strip()
    cleaned = re.sub(r"^```\w*\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    return cleaned


def _run_tester_checks(content: str, filename: str, query: str) -> list[str]:
    """Run structural + technology + completeness checks."""
    tester = TesterAgent(llm=None)
    issues = []
    issues.extend(tester._check_structural(content, filename, query))
    issues.extend(tester._check_technology_match(content, filename, query))
    issues.extend(tester._check_completeness(content, filename, query))
    return issues


# ---------------------------------------------------------------------------
# Monolithic generation
# ---------------------------------------------------------------------------

def _test_monolithic(model_name: str, results_dir: Path) -> TestRunResult:
    """Generate the counter page in one shot and validate."""
    llm = _get_ollama_llm(model_name)
    start = time.time()

    response = llm.invoke(MONOLITHIC_PROMPT)
    raw = response.content.strip()
    content = _extract_code(raw)

    duration = time.time() - start
    issues = _run_tester_checks(content, "counter.html", COUNTER_TASK) if content else ["Empty response"]

    # Also check all step tests
    step_results = []
    for i, step in enumerate(COUNTER_STEPS):
        step_issues = validate_step_test(content or "", step["test"])
        step_results.append(asdict(StepResult(
            step_index=i,
            step_description=step["step"][:80],
            test_string=step["test"],
            passed=len(step_issues) == 0,
            issues=step_issues,
        )))

    result = TestRunResult(
        model=model_name,
        mode="monolithic",
        task=COUNTER_TASK,
        success=len(issues) == 0 and all(sr["passed"] for sr in step_results),
        total_bytes=len(content or ""),
        total_attempts=1,
        step_results=step_results,
        structural_issues=issues,
        duration_seconds=round(duration, 2),
        raw_output=content[:2000] if content else raw[:2000],
    )
    _save_result(result, results_dir)
    return result


# ---------------------------------------------------------------------------
# Decomposed generation (step-by-step with feedback loop)
# ---------------------------------------------------------------------------

def _test_decomposed(model_name: str, results_dir: Path, max_retries: int = 2) -> TestRunResult:
    """Generate the counter page step by step with tester feedback."""
    llm = _get_ollama_llm(model_name)
    start = time.time()

    content = ""
    step_results = []
    total_attempts = 0

    for i, step in enumerate(COUNTER_STEPS):
        passed = False
        attempts = 0

        for attempt in range(max_retries + 1):
            attempts += 1
            total_attempts += 1

            if content:
                # Incremental: extend existing code
                prompt = (
                    f"{STEP_SYSTEM}\n\n"
                    f"Here is the CURRENT code:\n```\n{content}\n```\n\n"
                )
                if attempt > 0:
                    step_issues = validate_step_test(content, step["test"])
                    prompt += f"TESTER FEEDBACK: Fix these issues: {'; '.join(step_issues)}\n\n"
                prompt += (
                    f"CURRENT BUILD STEP (implement ONLY this step, keep all existing code):\n"
                    f"  {step['step']}\n"
                    f"ACCEPTANCE TEST (your code must contain these):\n"
                    f"  {step['test']}\n\n"
                    f"Output the COMPLETE updated file:"
                )
            else:
                # First step: start fresh
                prompt = (
                    f"{STEP_SYSTEM}\n\n"
                    f"Task: {COUNTER_TASK}\n\n"
                    f"CURRENT BUILD STEP:\n  {step['step']}\n"
                    f"ACCEPTANCE TEST (your code must contain these):\n  {step['test']}\n\n"
                    f"Output the complete HTML file:"
                )

            response = llm.invoke(prompt)
            raw = response.content.strip()
            candidate = _extract_code(raw)

            if not candidate or len(candidate) < 20:
                continue

            # Validate step test
            step_issues = validate_step_test(candidate, step["test"])
            if not step_issues:
                content = candidate
                passed = True
                break
            elif attempt < max_retries:
                # Use the candidate anyway if it's longer (might be partial progress)
                if len(candidate) > len(content):
                    content = candidate

        step_results.append(asdict(StepResult(
            step_index=i,
            step_description=step["step"][:80],
            test_string=step["test"],
            passed=passed,
            issues=validate_step_test(content, step["test"]) if not passed else [],
            attempts=attempts,
        )))

    duration = time.time() - start
    structural_issues = _run_tester_checks(content, "counter.html", COUNTER_TASK) if content else ["Empty output"]

    result = TestRunResult(
        model=model_name,
        mode="decomposed",
        task=COUNTER_TASK,
        success=all(sr["passed"] for sr in step_results),
        total_bytes=len(content),
        total_attempts=total_attempts,
        step_results=step_results,
        structural_issues=structural_issues,
        duration_seconds=round(duration, 2),
        raw_output=content[:2000],
    )
    _save_result(result, results_dir)
    return result


# ---------------------------------------------------------------------------
# Tests — qwen3:1.7b
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(600)
class TestQwen3_1_7b:
    MODEL = "qwen3:1.7b"

    def test_monolithic(self, has_qwen3_1_7b, results_dir):
        result = _test_monolithic(self.MODEL, results_dir)
        print(f"\n[{self.MODEL} monolithic] success={result.success}, "
              f"bytes={result.total_bytes}, issues={len(result.structural_issues)}, "
              f"duration={result.duration_seconds}s")
        print(f"  Steps passed: {sum(1 for s in result.step_results if s['passed'])}/{len(result.step_results)}")
        # We don't assert success — we're measuring, not expecting pass
        # But we DO record the result for comparison

    def test_decomposed(self, has_qwen3_1_7b, results_dir):
        result = _test_decomposed(self.MODEL, results_dir)
        print(f"\n[{self.MODEL} decomposed] success={result.success}, "
              f"bytes={result.total_bytes}, attempts={result.total_attempts}, "
              f"duration={result.duration_seconds}s")
        for sr in result.step_results:
            status = "PASS" if sr["passed"] else "FAIL"
            print(f"  Step {sr['step_index']}: {status} ({sr['attempts']} attempts) — {sr['step_description'][:60]}")

    def test_decomposition_advantage(self, has_qwen3_1_7b, results_dir):
        """Run both modes and compare. The hypothesis: decomposed > monolithic."""
        mono = _test_monolithic(self.MODEL, results_dir)
        decomp = _test_decomposed(self.MODEL, results_dir)

        mono_steps_passed = sum(1 for s in mono.step_results if s["passed"])
        decomp_steps_passed = sum(1 for s in decomp.step_results if s["passed"])

        print(f"\n=== {self.MODEL} COMPARISON ===")
        print(f"  Monolithic:  {mono_steps_passed}/{len(mono.step_results)} steps, {mono.total_bytes} bytes")
        print(f"  Decomposed:  {decomp_steps_passed}/{len(decomp.step_results)} steps, {decomp.total_bytes} bytes")
        print(f"  Advantage:   {'DECOMPOSED' if decomp_steps_passed > mono_steps_passed else 'MONOLITHIC' if mono_steps_passed > decomp_steps_passed else 'TIE'}")

        # Save comparison
        comparison = {
            "model": self.MODEL,
            "monolithic_steps_passed": mono_steps_passed,
            "decomposed_steps_passed": decomp_steps_passed,
            "monolithic_success": mono.success,
            "decomposed_success": decomp.success,
            "advantage": "decomposed" if decomp_steps_passed > mono_steps_passed else "monolithic" if mono_steps_passed > decomp_steps_passed else "tie",
        }
        (results_dir / f"comparison_{self.MODEL.replace(':', '-')}.json").write_text(
            json.dumps(comparison, indent=2)
        )

        # Soft assertion: decomposed should pass at least as many steps
        assert decomp_steps_passed >= mono_steps_passed, (
            f"Decomposed ({decomp_steps_passed}) did WORSE than monolithic ({mono_steps_passed})"
        )


# ---------------------------------------------------------------------------
# Tests — qwen3:4b
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(600)
class TestQwen3_4b:
    MODEL = "qwen3:4b"

    def test_monolithic(self, has_qwen3_4b, results_dir):
        result = _test_monolithic(self.MODEL, results_dir)
        print(f"\n[{self.MODEL} monolithic] success={result.success}, "
              f"bytes={result.total_bytes}, issues={len(result.structural_issues)}, "
              f"duration={result.duration_seconds}s")
        print(f"  Steps passed: {sum(1 for s in result.step_results if s['passed'])}/{len(result.step_results)}")

    def test_decomposed(self, has_qwen3_4b, results_dir):
        result = _test_decomposed(self.MODEL, results_dir)
        print(f"\n[{self.MODEL} decomposed] success={result.success}, "
              f"bytes={result.total_bytes}, attempts={result.total_attempts}, "
              f"duration={result.duration_seconds}s")
        for sr in result.step_results:
            status = "PASS" if sr["passed"] else "FAIL"
            print(f"  Step {sr['step_index']}: {status} ({sr['attempts']} attempts) — {sr['step_description'][:60]}")

    def test_decomposition_advantage(self, has_qwen3_4b, results_dir):
        """Run both modes and compare."""
        mono = _test_monolithic(self.MODEL, results_dir)
        decomp = _test_decomposed(self.MODEL, results_dir)

        mono_steps_passed = sum(1 for s in mono.step_results if s["passed"])
        decomp_steps_passed = sum(1 for s in decomp.step_results if s["passed"])

        print(f"\n=== {self.MODEL} COMPARISON ===")
        print(f"  Monolithic:  {mono_steps_passed}/{len(mono.step_results)} steps, {mono.total_bytes} bytes")
        print(f"  Decomposed:  {decomp_steps_passed}/{len(decomp.step_results)} steps, {decomp.total_bytes} bytes")
        print(f"  Advantage:   {'DECOMPOSED' if decomp_steps_passed > mono_steps_passed else 'MONOLITHIC' if mono_steps_passed > decomp_steps_passed else 'TIE'}")

        comparison = {
            "model": self.MODEL,
            "monolithic_steps_passed": mono_steps_passed,
            "decomposed_steps_passed": decomp_steps_passed,
            "monolithic_success": mono.success,
            "decomposed_success": decomp.success,
            "advantage": "decomposed" if decomp_steps_passed > mono_steps_passed else "monolithic" if mono_steps_passed > decomp_steps_passed else "tie",
        }
        (results_dir / f"comparison_{self.MODEL.replace(':', '-')}.json").write_text(
            json.dumps(comparison, indent=2)
        )

        assert decomp_steps_passed >= mono_steps_passed, (
            f"Decomposed ({decomp_steps_passed}) did WORSE than monolithic ({mono_steps_passed})"
        )


# ---------------------------------------------------------------------------
# Cross-model comparison
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(900)
class TestCrossModelComparison:
    """Compare decomposed performance across model sizes."""

    def test_smaller_model_decomposed_vs_larger_monolithic(self, has_qwen3_1_7b, has_qwen3_4b, results_dir):
        """The ambitious hypothesis: qwen3:1.7b decomposed >= qwen3:4b monolithic."""
        small_decomp = _test_decomposed("qwen3:1.7b", results_dir)
        large_mono = _test_monolithic("qwen3:4b", results_dir)

        small_steps = sum(1 for s in small_decomp.step_results if s["passed"])
        large_steps = sum(1 for s in large_mono.step_results if s["passed"])

        print(f"\n=== CROSS-MODEL COMPARISON ===")
        print(f"  qwen3:1.7b decomposed: {small_steps}/{len(small_decomp.step_results)} steps")
        print(f"  qwen3:4b monolithic:   {large_steps}/{len(large_mono.step_results)} steps")
        print(f"  Winner: {'SMALL+DECOMPOSED' if small_steps >= large_steps else 'LARGE+MONOLITHIC'}")

        comparison = {
            "small_model": "qwen3:1.7b",
            "large_model": "qwen3:4b",
            "small_decomposed_steps": small_steps,
            "large_monolithic_steps": large_steps,
            "hypothesis_supported": small_steps >= large_steps,
        }
        (results_dir / "cross_model_comparison.json").write_text(json.dumps(comparison, indent=2))

        # This is the bold claim — log it but don't hard-fail
        if small_steps >= large_steps:
            print("  HYPOTHESIS SUPPORTED: Smart decomposition compensates for model size")
        else:
            print(f"  Hypothesis NOT supported (gap: {large_steps - small_steps} steps)")
