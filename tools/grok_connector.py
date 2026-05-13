#!/usr/bin/env python3
"""
Grok Connector for Foci
Integrates GitConnector (local git + hooks/CI/conflict resolution) with git_expert (Grok-powered analysis).
Enables Loki-orchestrated agent swarms to use versioned Git goals, automated PRs, and expert advice.

Foci protocol compliant.
"""

from typing import Dict, Any, Optional
from tools.git_connector import GitConnector

class GrokConnector:
    def __init__(self, repo_path: str = ".", grok_expert=None):
        self.git = GitConnector(repo_path, grok_expert=grok_expert)
        self.grok_expert = grok_expert

    def version_goal(self, goal_content: str, version: str) -> str:
        """Create/update versioned goal.md and commit via GitConnector."""
        with open(f"{self.git.repo_path}/goal.md", "w") as f:
            f.write(f"{goal_content}\nversion: {version}")
        return self.git.commit_changes(f"feat: version goal {version} for swarm")

    def create_swarm_pr(self, branch: str, title: str, body: str) -> Dict:
        """Use GitConnector + expert to prepare and suggest PR for swarm goal."""
        self.git.create_branch(branch)
        # Expert advice on PR content
        advice = self.git.consult_expert(
            f"Draft PR for Foci swarm goal: {title}",
            {"goal_version": version, "branch": branch}
        ) if self.grok_expert else "Expert unavailable"
        return {
            "branch": branch,
            "suggested_title": title,
            "expert_advice": advice,
            "status": "ready for PR creation via GitHub API"
        }

    def expert_git_op(self, operation: str, context: Dict) -> str:
        """Delegate any Git op to expert for analysis/advice (e.g., conflict, merge strategy)."""
        return self.git.consult_expert(f"Perform {operation} on Foci swarm repo", context)

    def full_swarm_sync(self) -> Dict:
        """Run full GitConnector sync + expert review for swarm health."""
        sync_result = self.git.full_sync("main")
        expert_review = self.expert_git_op("swarm health check", sync_result)
        return {
            "sync": sync_result,
            "expert_review": expert_review,
            "swarm_ready": sync_result.get("sync") == "success"
        }

if __name__ == "__main__":
    connector = GrokConnector()
    print("GrokConnector ready (Git + expert integrated for Foci)")
    print(connector.full_swarm_sync())
