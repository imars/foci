"""Integration tests — feedback loop convergence and step advancement.

Tests that the tester→coder feedback loop actually helps models fix issues,
and that the step advancement mechanism works correctly.

Mark: @pytest.mark.integration
"""
import sys
import time
import json
from pathlib import Path
from dataclasses import dataclass, asdict

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime.knowledge import validate_step_test
from src.agents.tester import TesterAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_ollama_llm(model_name: str):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model_name, temperature=0.3, timeout=300, num_predict=2048)


def _extract_code(text: str) -> str:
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


SYSTEM_PROMPT = """\
/no_think
You are a code generator. Output ONLY raw HTML code, no explanations, no markdown fences.
When given existing code and feedback, fix the specific issues mentioned.
Output the COMPLETE updated file including ALL existing code plus your fixes."""


# ---------------------------------------------------------------------------
# Test: feedback improves output
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(300)
class TestFeedbackImproves:
    """Give a model deliberately broken HTML, provide tester feedback,
    and verify the fix attempt addresses the issue."""

    BROKEN_HTML = """\
<!DOCTYPE html>
<html>
<head><title>Counter</title></head>
<body>
<p>This is a counter page but it has no counter element or button.</p>
</body>
</html>"""

    @pytest.mark.parametrize("model", ["qwen3:1.7b", "qwen3:4b"])
    def test_feedback_fixes_issue(self, model, ollama_available, results_dir):
        # Check model is available
        import urllib.request, json as _json
        try:
            req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
            data = _json.loads(req.read())
            installed = [m["name"] for m in data.get("models", [])]
            if not any(model in m for m in installed):
                pytest.skip(f"{model} not installed")
        except Exception:
            pytest.skip("Ollama not available")

        llm = _get_ollama_llm(model)
        tester = TesterAgent(llm=None)

        # Round 1: Check broken HTML
        issues_before = tester._check_completeness(self.BROKEN_HTML, "counter.html",
                                                    "interactive click counter")
        issues_before.extend(
            validate_step_test(self.BROKEN_HTML, '<button, onclick, getElementById')
        )
        assert len(issues_before) > 0, "Broken HTML should have issues"

        # Round 2: Ask model to fix based on feedback
        feedback = "; ".join(issues_before[:3])
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Here is the CURRENT code:\n```\n{self.BROKEN_HTML}\n```\n\n"
            f"TESTER FEEDBACK (fix these issues):\n{feedback}\n\n"
            f"The page needs: a <div id='count'>0</div>, a <button> with onclick, "
            f"and JavaScript with document.getElementById to update the count.\n\n"
            f"Output the COMPLETE updated file:"
        )

        response = llm.invoke(prompt)
        fixed = _extract_code(response.content.strip())

        # Measure improvement
        issues_after = tester._check_completeness(fixed, "counter.html",
                                                   "interactive click counter")
        issues_after.extend(
            validate_step_test(fixed, '<button, onclick, getElementById')
        )

        print(f"\n[{model}] Feedback loop test:")
        print(f"  Issues before: {len(issues_before)}")
        print(f"  Issues after:  {len(issues_after)}")
        print(f"  Improvement:   {len(issues_before) - len(issues_after)} issues fixed")
        print(f"  Output bytes:  {len(fixed)}")

        # Save result
        result = {
            "model": model,
            "issues_before": len(issues_before),
            "issues_after": len(issues_after),
            "improvement": len(issues_before) - len(issues_after),
            "output_bytes": len(fixed),
            "feedback_given": feedback,
        }
        (results_dir / f"feedback_loop_{model.replace(':', '-')}.json").write_text(
            json.dumps(result, indent=2)
        )

        # The model should fix at least one issue
        assert len(issues_after) < len(issues_before), (
            f"Model {model} didn't improve: {len(issues_before)} → {len(issues_after)} issues"
        )


# ---------------------------------------------------------------------------
# Test: step advancement
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(300)
class TestStepAdvancement:
    """Verify that when content passes a step's test, the system correctly
    identifies it should advance to the next step."""

    STEPS = [
        {"step": "Create HTML boilerplate", "test": "DOCTYPE, </html>"},
        {"step": "Add counter div", "test": 'id="count"'},
    ]

    def test_step_passes_advances(self, ollama_available):
        """Content that satisfies step 0 should pass validation."""
        content = '<!DOCTYPE html><html><body><div id="count">0</div></body></html>'

        # Step 0 test
        issues_step0 = validate_step_test(content, self.STEPS[0]["test"])
        assert issues_step0 == [], f"Step 0 should pass: {issues_step0}"

        # Step 1 test
        issues_step1 = validate_step_test(content, self.STEPS[1]["test"])
        assert issues_step1 == [], f"Step 1 should pass: {issues_step1}"

    def test_step_fails_stays(self):
        """Content missing a step's requirements should fail."""
        content = "<!DOCTYPE html><html><body>hello</body></html>"

        issues_step0 = validate_step_test(content, self.STEPS[0]["test"])
        assert issues_step0 == []  # step 0 passes

        issues_step1 = validate_step_test(content, self.STEPS[1]["test"])
        assert len(issues_step1) > 0  # step 1 fails — no id="count"


# ---------------------------------------------------------------------------
# Test: iterative convergence
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.timeout(600)
class TestIterativeConvergence:
    """Test that multiple feedback rounds converge toward passing."""

    def test_convergence_with_feedback(self, has_qwen3_4b, results_dir):
        """Run 3 rounds of generate→test→feedback and track improvement."""
        model = "qwen3:4b"
        llm = _get_ollama_llm(model)
        target_test = "DOCTYPE, </html>, id=\"count\", <button, onclick, getElementById, textContent"

        content = ""
        history = []

        for round_num in range(3):
            issues = validate_step_test(content, target_test) if content else ["No content yet"]

            if not issues:
                history.append({"round": round_num, "issues": 0, "bytes": len(content)})
                break

            if content:
                prompt = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"Current code:\n```\n{content}\n```\n\n"
                    f"Issues to fix: {'; '.join(issues)}\n\n"
                    f"Output the COMPLETE updated file:"
                )
            else:
                prompt = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"Create an HTML page with a click counter.\n"
                    f"Must contain: {target_test}\n\n"
                    f"Output the complete HTML file:"
                )

            response = llm.invoke(prompt)
            candidate = _extract_code(response.content.strip())
            if candidate and len(candidate) > len(content):
                content = candidate

            new_issues = validate_step_test(content, target_test)
            history.append({
                "round": round_num,
                "issues": len(new_issues),
                "bytes": len(content),
            })

        print(f"\n[{model}] Convergence test:")
        for h in history:
            print(f"  Round {h['round']}: {h['issues']} issues, {h['bytes']} bytes")

        # Save
        (results_dir / f"convergence_{model.replace(':', '-')}.json").write_text(
            json.dumps({"model": model, "rounds": history}, indent=2)
        )

        # Issues should decrease (or stay at 0) over rounds
        if len(history) >= 2:
            assert history[-1]["issues"] <= history[0]["issues"], (
                f"Issues didn't decrease: {history[0]['issues']} → {history[-1]['issues']}"
            )


# ---------------------------------------------------------------------------
# Test: max iterations stops loop (unit-level, no LLM needed)
# ---------------------------------------------------------------------------

class TestMaxIterationsUnit:
    """Verify the TesterAgent respects max_iterations without needing a model."""

    def test_max_iterations_returns_end(self, tmp_path):
        tester = TesterAgent(llm=None)

        out_dir = tmp_path / "out" / "test" / "v1"
        out_dir.mkdir(parents=True)
        (out_dir / "page.html").write_text("<html>stub</html>")

        state = {
            "tester_attempts": tester.max_iterations - 1,
            "target_filename": "page.html",
            "user_query": "interactive web game",
            "task_slug": "test",
            "output_version": 1,
        }

        import os
        old = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old)

        assert next_role == "END"

    def test_under_max_iterations_continues(self, tmp_path):
        tester = TesterAgent(llm=None)

        out_dir = tmp_path / "out" / "test" / "v1"
        out_dir.mkdir(parents=True)
        (out_dir / "page.html").write_text("<html>stub</html>")

        state = {
            "tester_attempts": 0,
            "target_filename": "page.html",
            "user_query": "interactive web game",
            "task_slug": "test",
            "output_version": 1,
        }

        import os
        old = os.getcwd()
        os.chdir(tmp_path)
        try:
            response, next_role = tester.test(state, None)
        finally:
            os.chdir(old)

        assert next_role == "coder"
