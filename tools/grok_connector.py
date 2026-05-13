#!/usr/bin/env python3
"""
GrokConnector - Native installation wrapper for Grok

Makes the full Foci GitConnector (with safety, expert, dynamic scoring) easily usable inside Grok.

Usage in Grok:
    from tools.grok_connector import GrokConnector
    gc = GrokConnector()
    gc.run_git_command("status")
    gc.create_goal_branch("feature/my-swarm")
"""

from tools.git_connector import GitConnector

class GrokConnector:
    """Thin wrapper optimized for Grok function calling / skill system."""

    def __init__(self, repo_path: str = ".", grok_expert=None):
        self.connector = GitConnector(repo_path=repo_path, grok_expert=grok_expert)

    def run_git_command(self, command: str, *args) -> str:
        """Execute any git command safely."""
        return self.connector._run_git([command] + list(args))

    def create_goal_branch(self, branch_name: str) -> str:
        """Create and checkout a new goal-focused branch."""
        self.connector.create_branch(branch_name)
        return f"Created goal branch: {branch_name}"

    def consult_grok_expert(self, prompt: str) -> str:
        """Direct access to Grok expert for Git decisions."""
        return self.connector.consult_expert(prompt, {"source": "grok_connector"})

    def full_safety_sync(self, target: str = "main") -> dict:
        """Run full sync with all safety checks (recommended for Grok)."""
        return self.connector.full_sync(target)

    def pre_merge_safety_check(self, diff: str = "") -> dict:
        """Run dynamic adversarial risk scoring before merge."""
        return self.connector.grok_pre_merge_safety_check(diff)

# Auto-registration hint for Grok skill system
GROK_SKILL_NAME = "foci_git_connector"
GROK_SKILL_DESCRIPTION = "Full Git operations + safety for Foci agent swarms (versioned goals, expert review, dynamic risk scoring)"
