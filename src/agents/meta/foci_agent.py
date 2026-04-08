# src/agents/meta/foci_agent.py
"""
FociAgent core logic — self-improvement cycle orchestrator.
v2.0.0: Fixed data flow (planner tuple, feedback loop, coder context,
evaluation, recursion guard, path normalization).
"""
import ast
import yaml
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
import os
import re
import traceback
from langchain_core.messages import HumanMessage
from .focus_model import Focus


class FociAgent:
    """
    Orchestrates Foci's self-improvement cycle.
    Loads a Focus, runs Plan → Code → Test → Evaluate, retries on PARTIAL.
    """

    MAX_CYCLES = 5

    def __init__(self, skill_registry, agent_registry, backend_adapter=None, coord_bus=None):
        self.skill_registry = skill_registry
        self.agent_registry = agent_registry
        self.backend_adapter = backend_adapter
        self.coord_bus = coord_bus
        self.file_skill = skill_registry.get_skill('file_skill')
        self.git_skill = skill_registry.get_skill('git_skill')
        self.planner = agent_registry.get_agent('planner')
        self.coder = agent_registry.get_agent('coder')
        self.tester = agent_registry.get_agent('tester')
        self.use_bootstrap_fallback = True
        self.current_focus: Optional[Focus] = None
        self.cycle_count = 0
        self.repo_path = os.getcwd()
        self._last_tester_feedback = ""

    def load_focus(self, focus_data: Dict[str, Any]) -> None:
        self.current_focus = Focus(focus_data)

    def publish_focus(self) -> str:
        if not self.current_focus:
            raise ValueError("No focus loaded")
        self.current_focus.focus_id = f"foci-{self.current_focus.lineage_id}-{self.current_focus.version}"
        self.current_focus.increment_version()
        focus_file = f"focuses/{self.current_focus.focus_id}.yaml"
        self.file_skill.write_file(focus_file, yaml.dump(self.current_focus.to_dict()))
        if self.git_skill:
            self.git_skill.commit_and_push(
                message=f"Publish focus v{self.current_focus.version}: {self.current_focus.name}",
                branch="main",
                pr_title=f"Auto-publish: {self.current_focus.name}"
            )
        return self.current_focus.focus_id

    def _parse_coder_response(self, response: Any) -> Dict[str, str]:
        """Robust parser supporting canonical, legacy, and noisy formats."""
        if isinstance(response, dict):
            if "changes" in response and isinstance(response["changes"], list):
                return {
                    item.get("file"): item.get("content")
                    for item in response["changes"]
                    if isinstance(item, dict) and "file" in item and "content" in item
                }
            return response

        if not isinstance(response, str):
            return {}

        response = response.strip()

        # 1. Try clean JSON
        try:
            parsed = json.loads(response)
            return self._parse_coder_response(parsed)
        except Exception:
            pass

        # 2. Extract JSON object from noisy output
        match = re.search(r'(\{[\s\S]*\})', response)
        if match:
            try:
                parsed = json.loads(match.group(1))
                return self._parse_coder_response(parsed)
            except Exception:
                pass

        # 3. Legacy dict regex fallback
        match = re.search(r'\{[^{}]*"meta/src/agents/meta/[^"]+"[^}]*\}', response, re.DOTALL)
        if match:
            try:
                parsed = json.loads("{" + match.group(0)[1:-1] + "}")
                return self._parse_coder_response(parsed)
            except Exception:
                pass

        print("[FociAgent] WARNING: Could not parse coder response as structured data")
        return {}

    def run_self_improvement_cycle(self) -> str:
        if not self.current_focus:
            return "FAILURE: No focus loaded"

        self.cycle_count += 1
        print(f"[FociAgent] Cycle #{self.cycle_count} → {self.current_focus.name} (v{self.current_focus.version})")

        focus_manifest = self.current_focus.to_dict()

        # ── 1. Plan ──────────────────────────────────────────────────────
        planning_state = {
            "messages": [],
            "focus_manifest": focus_manifest,
            "goal": self.current_focus.focus_prompt,
            "focus_id": getattr(self.current_focus, 'focus_id', None),
            "tester_feedback": self._last_tester_feedback,
        }

        plan_text, _plan_role = self.planner.plan(planning_state, focus_manifest)

        # ── 2. Code ──────────────────────────────────────────────────────
        code_changes: Dict[str, str] = {}

        print(f"[FociAgent] ExecutorAgent class: {type(self.coder).__name__}")
        print(f"[FociAgent] Available methods: {[m for m in dir(self.coder) if not m.startswith('_')][:15]}")

        # Load current sandbox versions for context
        agent_path = os.path.join(self.repo_path, "out/meta/src/agents/meta/foci_agent.py")
        model_path = os.path.join(self.repo_path, "out/meta/src/agents/meta/focus_model.py")
        current_agent_code = self.file_skill.read_file(agent_path) or "# No current code in sandbox"
        current_model_code = self.file_skill.read_file(model_path) or "# No current code in sandbox"

        # Build rich prompt with plan, sandbox code, and prior feedback
        feedback_section = ""
        if self._last_tester_feedback:
            feedback_section = f"\n\nPREVIOUS TESTER FEEDBACK (fix these issues):\n{self._last_tester_feedback}\n"

        rich_prompt = (
            f"You are the Foci self-improving system.\n"
            f"Focus: {self.current_focus.name} v{self.current_focus.version}\n"
            f"Plan: {plan_text}\n"
            f"{feedback_section}\n"
            f"CURRENT CODE IN SANDBOX:\n"
            f"=== foci_agent.py ===\n{current_agent_code}\n"
            f"=== focus_model.py ===\n{current_model_code}\n\n"
            f"{getattr(self.current_focus, 'coder_guidelines', '')}\n\n"
            f"Respond with ONLY valid JSON matching the required format above."
        )

        state: Dict[str, Any] = {
            "messages": [HumanMessage(content=rich_prompt)],
            "user_query": rich_prompt,
            "focus_manifest": focus_manifest,
            "next_role": "coder",
            "focus_branch": f"agent/focus-{getattr(self.current_focus, 'focus_id', 'meta')}",
            "llm_stats": {"calls": 0, "model": "meta-llama/Llama-3.1-8B-Instruct", "total_tokens": 0},
            "task_id": getattr(self.current_focus, 'focus_id', 'meta'),
            "tester_feedback": self._last_tester_feedback,
        }

        try:
            if hasattr(self.coder, "execute"):
                response, next_role = self.coder.execute(state, focus_manifest)
                print(f"[FociAgent] RAW CODER RESPONSE (first 900 chars):\n{str(response)[:900]}...")

                code_changes = self._parse_coder_response(response)
                print(f"[FociAgent] Parsed {len(code_changes)} file changes from CoderAgent")

            elif hasattr(self.coder, "coder"):
                result = self.coder.coder(state)
                code_changes = self._parse_coder_response(result)
                print(f"[FociAgent] Coder call succeeded via legacy .coder()")
            else:
                raise AttributeError("No valid coder interface found")
        except Exception as e:
            print(f"[FociAgent] Primary coder call failed: {type(e).__name__}: {str(e)}")
            traceback.print_exc()

        if not code_changes and self.use_bootstrap_fallback:
            print("[FociAgent] Coder produced no changes — using bootstrap fallback")
            code_changes = self._get_bootstrap_changes()
        elif not code_changes:
            return "FAILURE: coder unavailable"

        # Validate generated Python before applying
        syntax_issues = self._validate_python(code_changes)
        self._apply_changes(code_changes)

        # ── 3. Test ──────────────────────────────────────────────────────
        test_results: Dict = {"passed": 0, "total": 1, "issues": list(syntax_issues), "blockers": []}

        if syntax_issues:
            test_results["passed"] = 0
        else:
            try:
                test_state = {"messages": [], "focus_manifest": focus_manifest}
                tester_response, next_role = self.tester.test(test_state, focus_manifest)
                tester_response_str = str(tester_response)
                print(f"[FociAgent] Tester → {tester_response_str[:150]}...")

                # Store feedback for retry cycles
                self._last_tester_feedback = tester_response_str

                # Structured evaluation — match tester's output format
                if "VALIDATION PASSED" in tester_response_str:
                    test_results["passed"] = 1
                else:
                    test_results["passed"] = 0
                    test_results["issues"].append(tester_response_str[:200])
            except Exception as e:
                print(f"[FociAgent] Tester call failed: {type(e).__name__}")
                test_results["blockers"] = [str(e)[:100]]

        # ── 4. Evaluate ──────────────────────────────────────────────────
        evaluation = self._evaluate_success(test_results)

        if self.coord_bus:
            self.coord_bus.publish("cycle.complete", {
                "focus_id": self.current_focus.focus_id,
                "cycle": self.cycle_count,
                "result": evaluation
            })

        if evaluation.startswith("SUCCESS"):
            if self.git_skill:
                self.git_skill.commit_and_push(
                    message=f"Foci cycle #{self.cycle_count} complete {self.current_focus.focus_id}",
                    pr_title=f"Auto-publish: {self.current_focus.name}"
                )
            return evaluation

        elif evaluation.startswith("PARTIAL"):
            if self.cycle_count >= self.MAX_CYCLES:
                return f"FAILURE: Max cycles ({self.MAX_CYCLES}) exceeded. Last: {evaluation}"
            print(f"[FociAgent] {evaluation} → retrying with tester feedback")
            return self.run_self_improvement_cycle()

        return evaluation

    def _validate_python(self, code_changes: Dict[str, str]) -> List[str]:
        """Validate generated Python files are parseable. Returns list of issues."""
        issues = []
        for path, content in code_changes.items():
            if path.endswith(".py") and content.strip():
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    issues.append(f"Syntax error in {path}: {e}")
                    print(f"[FociAgent] Syntax error in {path}: {e}")
        return issues

    def _get_bootstrap_changes(self) -> Dict[str, str]:
        """Bootstrap helper — reads live source files as seed."""
        return {
            "meta/src/agents/meta/focus_model.py": self.file_skill.read_file("src/agents/meta/focus_model.py") or "# bootstrap placeholder",
            "meta/src/agents/meta/foci_agent.py": self.file_skill.read_file("src/agents/meta/foci_agent.py") or "# bootstrap placeholder",
        }

    def _apply_changes(self, changes: Dict[str, str]):
        """Write code changes via FileSkill. Normalizes paths to meta/ prefix."""
        print("[FociAgent] _apply_changes called with keys:", list(changes.keys()))
        clean_changes: Dict[str, str] = {}

        for orig_path, content in changes.items():
            rel = orig_path.strip()
            if rel.startswith("out/"):
                rel = rel[4:]
            if rel.startswith("src/"):
                rel = "meta/" + rel
            elif not rel.startswith("meta/"):
                rel = "meta/" + rel

            clean_changes[rel] = content
            print(f"[FociAgent DEBUG] Final path: '{rel}'")

        for rel_path in clean_changes:
            full_dir = os.path.join(self.repo_path, "out", os.path.dirname(rel_path))
            os.makedirs(full_dir, exist_ok=True)

        for rel_path, content in clean_changes.items():
            existing = self.file_skill.read_file(rel_path) or ""
            orig_lines = len(existing.splitlines())
            self.file_skill.write_file(rel_path, content)
            new_lines = len(content.splitlines())

            if abs(new_lines - orig_lines) > 80 or new_lines > 420:
                print(f"[FociAgent] WARNING: Significant line change in {rel_path} ({orig_lines} → {new_lines})")

            if self.git_skill:
                stage_path = f"out/{rel_path}" if not rel_path.startswith("out/") else rel_path
                self.git_skill.stage_file(stage_path)

    def _evaluate_success(self, test_results: Dict) -> str:
        """Evaluate cycle results. Issues without blockers → PARTIAL (retry).
        Blockers or catastrophic failure → FAILURE (stop)."""
        passed = test_results.get('passed', 0)
        total = test_results.get('total', 1)
        blockers = test_results.get('blockers', [])
        issues = test_results.get('issues', [])
        coverage = passed / total if total > 0 else 0

        if coverage >= 0.9:
            return f"SUCCESS: All MVP criteria met ({coverage:.0%})"
        elif blockers:
            return f"FAILURE: {blockers[:2]}"
        elif issues:
            return f"PARTIAL: {issues[:2]}"
        return f"FAILURE: No tests passed ({coverage:.0%})"

    def sync_with_backend(self):
        if self.backend_adapter:
            self.backend_adapter.sync_focus(self.current_focus.to_dict() if self.current_focus else {})
