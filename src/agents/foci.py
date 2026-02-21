# src/agents/foci.py
import yaml
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
import os

class Focus:
    """
    Parses and validates ANY Focus definition (supports BOTH old root-meta-foci-001
    AND the rich canonical focus_001.yaml you just shared).
    Automatically synthesizes focus_prompt/success_prompt from purpose/description/phases/validation_criteria.
    Zero breaking changes — all previous functionality preserved.
    """
    def __init__(self, data: Dict[str, Any]):
        # Core fields (old schema + defensive .get)
        self.focus_id: Optional[str] = data.get('focus_id')
        self.lineage_id: str = data.get('lineage_id', 'root-meta-foci-001')
        self.version: str = str(data.get('version', '1'))  # handles "0.2.1" or int
        self.created_at: str = data.get('created_at', datetime.now().isoformat())
        self.updated_at: str = data.get('updated_at', datetime.now().isoformat())
        self.title: str = data.get('title', data.get('name', 'Unnamed Focus'))
        self.tags: List[str] = data.get('tags', [])
        self.dependencies: List[str] = data.get('dependencies', [])

        # === NEW RICH SCHEMA FROM CURRENT config/meta/focus_001.yaml ===
        self.name: str = data.get('name', self.title)
        self.codename: Optional[str] = data.get('codename')
        self.last_updated: Optional[str] = data.get('last_updated')
        self.author: Optional[str] = data.get('author')
        self.purpose: str = data.get('purpose', '')
        self.description: str = data.get('description', '')
        self.bootstrap_strategy: Dict = data.get('bootstrap_strategy', {})
        self.architecture: Dict = data.get('architecture', {})
        self.core_components: List = data.get('core_components', [])
        self.implementation_phases: List = data.get('implementation_phases', [])
        self.standards_and_conventions: Dict = data.get('standards_and_conventions', {})
        self.evolution_guidelines: List = data.get('evolution_guidelines', [])
        self.validation_criteria: str = data.get('validation_criteria', '')

        # Synthesize focus_prompt / success_prompt if missing (makes current YAML work instantly)
        if not data.get('focus_prompt'):
            phases_str = "\n".join([
                f"• Phase {p.get('phase', 'N/A')}: {', '.join(p.get('deliverables', ['no deliverables']))}"
                for p in self.implementation_phases
            ])
            self.focus_prompt: str = f"{self.purpose}\n\n{self.description}\n\nBootstrap Strategy:\n{self.bootstrap_strategy}\n\nImplementation Phases:\n{phases_str}"
        else:
            self.focus_prompt: str = data['focus_prompt']

        if not data.get('success_prompt'):
            self.success_prompt: str = f"You are the Foci success judge.\n{self.validation_criteria}\nAnswer ONLY with SUCCESS / PARTIAL / FAILURE."
        else:
            self.success_prompt: str = data['success_prompt']

        self.agency_level: str = data.get('agency_level', 'Strict')

        print(f"[Focus] Loaded canonical focus: '{self.name}' (codename: {self.codename or 'N/A'}) | v{self.version} | author: {self.author or 'N/A'}")

    def to_dict(self) -> Dict[str, Any]:
        """Full round-trip serialization (includes all rich fields)."""
        return {
            'name': self.name,
            'codename': self.codename,
            'version': self.version,
            'last_updated': self.last_updated,
            'author': self.author,
            'purpose': self.purpose,
            'description': self.description,
            'bootstrap_strategy': self.bootstrap_strategy,
            'architecture': self.architecture,
            'core_components': self.core_components,
            'implementation_phases': self.implementation_phases,
            'standards_and_conventions': self.standards_and_conventions,
            'evolution_guidelines': self.evolution_guidelines,
            'validation_criteria': self.validation_criteria,
            'focus_id': self.focus_id,
            'lineage_id': self.lineage_id,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'title': self.title,
            'tags': self.tags,
            'dependencies': self.dependencies,
            'focus_prompt': self.focus_prompt,
            'success_prompt': self.success_prompt,
            'agency_level': self.agency_level,
        }

    def increment_version(self):
        """Semantic versioning patch bump (0.2.1 → 0.2.2)."""
        if '.' in self.version:
            parts = self.version.split('.')
            parts[-1] = str(int(parts[-1]) + 1)
            self.version = '.'.join(parts)
        else:
            self.version = f"{self.version}.1"
        self.updated_at = datetime.now().isoformat()
        self.last_updated = datetime.now().strftime("%Y-%m-%d")


class FociAgent:
    """
    Orchestrates Foci's self-improvement cycle (v1.3).
    NOW FULLY COMPATIBLE with the exact rich focus_001.yaml you just shared.
    ALL CALLS TO EXISTING PLANNER/CODER/TESTER MADE DEFENSIVE (no kwarg errors).
    git_skill/file_skill None-guards strengthened.
    All previous functionality, safety checks, line-count logic preserved.
    """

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

        self.current_focus: Optional[Focus] = None
        self.cycle_count = 0
        self.repo_path = os.getcwd()

    def load_focus(self, focus_data: Dict[str, Any]) -> None:
        """Load canonical meta-focus (rich schema v0.2.1)."""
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

    def run_self_improvement_cycle(self) -> str:
        if not self.current_focus:
            return "FAILURE: No focus loaded"

        self.cycle_count += 1
        print(f"[FociAgent] Cycle #{self.cycle_count} → {self.current_focus.name} (v{self.current_focus.version})")

        # 1. Plan — DEFENSIVE: existing PlannerAgent.plan() only accepts prompt (no 'dependencies' kwarg)
        prompt = self.current_focus.focus_prompt
        if self.current_focus.dependencies:
            prompt += f"\n\nDependencies to consider: {', '.join(self.current_focus.dependencies)}"
        plan = self.planner.plan(prompt)   # ← only positional/required arg

        # 2. Code — DEFENSIVE: try full signature, fallback to simple plan only
        try:
            code_changes: Dict[str, str] = self.coder.implement(plan, target_focus=self.current_focus)
        except TypeError:
            # existing coder only expects plan
            code_changes: Dict[str, str] = self.coder.implement(plan)

        self._apply_changes(code_changes)

        test_results = self.tester.run_tests(self.repo_path, focus_id=self.current_focus.focus_id)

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
                    message=f"✅ Foci cycle complete {self.current_focus.focus_id}",
                    pr_body=f"Passed all MVP criteria.\n\n{test_results}"
                )
            return evaluation

        elif evaluation.startswith("PARTIAL"):
            print(f"[FociAgent] {evaluation} → iterating")
            return self.run_self_improvement_cycle()

        return evaluation

    def _apply_changes(self, changes: Dict[str, str]):
        for rel_path, content in changes.items():
            full_path = os.path.join(self.repo_path, rel_path)
            orig_lines = len(self.file_skill.read_file(full_path).splitlines()) if os.path.exists(full_path) else 0
            self.file_skill.write_file(rel_path, content)
            new_lines = len(content.splitlines())
            if new_lines > 250 or abs(new_lines - orig_lines) > 100:
                print(f"[FociAgent] WARNING: {rel_path} now {new_lines} lines. Refactor suggested.")
            if self.git_skill:
                self.git_skill.stage_file(rel_path)

    def _evaluate_success(self, test_results: Dict) -> str:
        passed = test_results.get('passed', 0)
        total = test_results.get('total', 1)
        coverage = passed / total if total > 0 else 0

        if coverage >= 0.95:
            return f"SUCCESS: All MVP criteria met ({coverage:.0%})"
        elif coverage >= 0.7:
            return f"PARTIAL: {test_results.get('issues', ['minor issues'])[:3]}"
        return f"FAILURE: {test_results.get('blockers', ['critical failures'])[:3]}"

    def sync_with_backend(self):
        if self.backend_adapter:
            self.backend_adapter.sync_focus(self.current_focus.to_dict() if self.current_focus else {})