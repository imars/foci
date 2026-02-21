# src/agents/minimal_registry.py
"""
Minimal MVP registries for FOCI meta-mode (step 3 of approved plan).
Simple dict-backed registries with exact project logging style.
100% compatible with:
- FociAgent: skill_registry.get_skill('file_skill'), agent_registry.get_agent('coder')
- PARuntime: register + registries_exposed flag
No dependencies, no extra imports. Original line count N/A (new file).
"""
from typing import Dict, Any, Optional


class MinimalSkillRegistry:
    """Lightweight skill registry used only in --mode foci."""

    def __init__(self):
        self._skills: Dict[str, Any] = {}
        print("✅ [MinimalSkillRegistry] Initialized (minimal MVP)")

    def register(self, name: str, instance: Any) -> None:
        """Register a skill instance."""
        self._skills[name] = instance
        print(f"✅ [MinimalSkillRegistry] Registered {name} (functional)")

    def get_skill(self, name: str) -> Optional[Any]:
        """Get skill by name (None-safe for FociAgent)."""
        skill = self._skills.get(name)
        if skill is None:
            print(f"⚠️  [MinimalSkillRegistry] Skill '{name}' not found — returning None")
        return skill


class MinimalAgentRegistry:
    """Lightweight agent registry used only in --mode foci."""

    def __init__(self):
        self._agents: Dict[str, Any] = {}
        print("✅ [MinimalAgentRegistry] Initialized (minimal MVP)")

    def register_agent(self, name: str, instance: Any) -> None:
        """Register an agent instance (note: coder lives on ExecutorAgent)."""
        self._agents[name] = instance
        print(f"✅ [MinimalAgentRegistry] Registered agent '{name}'")

    def get_agent(self, name: str) -> Optional[Any]:
        """Get agent by name (None-safe for FociAgent)."""
        agent = self._agents.get(name)
        if agent is None:
            print(f"⚠️  [MinimalAgentRegistry] Agent '{name}' not found — returning None")
        return agent