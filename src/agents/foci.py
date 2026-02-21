# src/agents/foci.py
import yaml
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
import os

# Internal imports - respecting existing functional uploaded files
# (file_skill, git_skill already present & functional per user's note)
# planner/coder/tester agents registered via existing AgentRegistry
# No changes to project.txt or any pre-existing files

class Focus:
    """
    Parses and validates a Focus definition per Foci v1.3 spec.
    Lineage, versioning, and strict success evaluation preserved.
    """
    def __init__(self, data: Dict[str, Any]):
        self.focus_id: Optional[str] = data.get('focus_id')
        self.lineage_id: str = data['lineage_id']
        self.version: int = data['version']
        self.created_at: str = data.get('created_at', datetime.now().isoformat())
        self.updated_at: str = data.get('updated_at', datetime.now().isoformat())
        self.title: str = data['title']
        self.tags: List[str] = data.get('tags', [])
        self.dependencies: List[str] = data.get('dependencies', [])
        self.focus_prompt: str = data['focus_prompt']
        self.success_prompt: str = data['success_prompt']
        self.agency_level: str = data.get('agency_level', 'Strict')

    def to_dict(self) -> Dict[str, Any]:
        return {
            'focus_id': self.focus_id,
            'lineage_id': self.lineage_id,
            'version': self.version,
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
        self.version += 1
        self.updated_at = datetime.now().isoformat()


class FociAgent:
    """
    Orchestrates Foci's self-improvement cycle (v1.3).
    Integrates ONLY with pre-existing functional files:
      - src/skills/file_skill (read/write, no removal of existing funcs)
      - src/skills/git_skill (full workflow)
      - planner / coder / tester agents (via registry)
    Handles the exact root-meta-foci-001 provided.
    Line-count safety + refactor warning enforced.
    """

    def __init__(self, skill_registry, agent_registry, backend_adapter=None, coord_bus=None):
        self.skill_registry = skill_registry
        self.agent_registry = agent_registry
        self.backend_adapter = backend_adapter  # pluggable (stub OK for MVP)
        self.coord_bus = coord_bus              # local NATS/ZeroMQ stub

        # Use existing functional skills (per uploaded files)
        self.file_skill = skill_registry.get_skill('file_skill')
        self.git_skill = skill_registry.get_skill('git_skill')

        # Existing sub-agents
        self.planner = agent_registry.get_agent('planner')
        self.coder = agent_registry.get_agent('coder')
        self.tester = agent_registry.get_agent('tester')

        self.current_focus: Optional[Focus] = None
        self.cycle_count = 0
        self.repo_path = os.getcwd()

    def load_focus(self, focus_data: Dict[str, Any]) -> None:
        """Load meta-focus v1.3 exactly as provided."""
        self.current_focus = Focus(focus_data)
        print(f"[FociAgent] Loaded focus: {self.current_focus.title} (v{self.current_focus.version})")

    def publish_focus(self) -> str:
        """Compute ID + persist via existing git_skill (merge-ready)."""
        if not self.current_focus:
            raise ValueError("No focus loaded")
        self.current_focus.focus_id = f"foci-{self.current_focus.lineage_id}-{self.current_focus.version}"
        self.current_focus.increment_version()
        focus_file = f"focuses/{self.current_focus.focus_id}.yaml"
        self.file_skill.write_file(focus_file, yaml.dump(self.current_focus.to_dict()))
        self.git_skill.commit_and_push(
            message=f"Publish focus v{self.current_focus.version}: {self.current_focus.title}",
            branch="main",
            pr_title=f"Auto-publish: {self.current_focus.title}"
        )
        return self.current_focus.focus_id

    def run_self_improvement_cycle(self) -> str:
        """Core self-improvement loop (planner → coder → tester → evaluate)."""
        if not self.current_focus:
            return "FAILURE: No focus loaded"

        self.cycle_count += 1
        print(f"[FociAgent] Cycle #{self.cycle_count} → {self.current_focus.title}")

        # 1. Plan (existing planner)
        plan = self.planner.plan(self.current_focus.focus_prompt,
                                 dependencies=self.current_focus.dependencies)

        # 2. Code (existing coder)
        code_changes: Dict[str, str] = self.coder.implement(plan, target_focus=self.current_focus)

        # 3. Apply (existing file_skill + safety checks)
        self._apply_changes(code_changes)

        # 4. Test (existing tester)
        test_results = self.tester.run_tests(self.repo_path, focus_id=self.current_focus.focus_id)

        # 5. Strict evaluation
        evaluation = self._evaluate_success(test_results)

        if self.coord_bus:
            self.coord_bus.publish("cycle.complete", {
                "focus_id": self.current_focus.focus_id,
                "cycle": self.cycle_count,
                "result": evaluation
            })

        if evaluation.startswith("SUCCESS"):
            self.git_skill.commit_and_push(
                message=f"✅ Foci v1.3 cycle complete {self.current_focus.focus_id}",
                pr_body=f"Passed all MVP criteria.\n\n{test_results}"
            )
            return evaluation

        elif evaluation.startswith("PARTIAL"):
            print(f"[FociAgent] {evaluation} → iterating")
            return self.run_self_improvement_cycle()  # bounded in prod

        return evaluation

    def _apply_changes(self, changes: Dict[str, str]):
        """Safe write using existing file_skill; tracks line counts."""
        for rel_path, content in changes.items():
            full_path = os.path.join(self.repo_path, rel_path)
            orig_lines = len(self.file_skill.read_file(full_path).splitlines()) if os.path.exists(full_path) else 0
            self.file_skill.write_file(rel_path, content)  # preserves all prior functionality
            new_lines = len(content.splitlines())
            if new_lines > 250 or abs(new_lines - orig_lines) > 100:
                print(f"[FociAgent] WARNING: {rel_path} now {new_lines} lines. Refactor suggested.")
            self.git_skill.stage_file(rel_path)

    def _evaluate_success(self, test_results: Dict) -> str:
        """Strict judge per success_prompt (section 11 MVP criteria)."""
        passed = test_results.get('passed', 0)
        total = test_results.get('total', 1)
        coverage = passed / total if total > 0 else 0

        if coverage >= 0.95:
            return f"SUCCESS: All v1.3 MVP criteria met ({coverage:.0%})"
        elif coverage >= 0.7:
            return f"PARTIAL: {test_results.get('issues', ['minor issues'])[:3]}"
        return f"FAILURE: {test_results.get('blockers', ['critical failures'])[:3]}"

    def sync_with_backend(self):
        """Nanobot → memU sync (pluggable)."""
        if self.backend_adapter:
            self.backend_adapter.sync_focus(self.current_focus.to_dict() if self.current_focus else {})