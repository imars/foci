# src/orchestration/unified_orchestrator.py
"""
UnifiedOrchestrator

Core shared layer for both Chat Mode and Full Pipeline.
Supports dynamic agent selection with proactivity levels.

Proactivity Levels:
- 0: High interactivity (always ask user)
- 1: Chat mode default (auto only if high confidence)
- 2: Fully automatic

Never fully automatic - always allow user interjection.
"""
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

@dataclass
class PipelineArtefacts:
    focus_spec: Optional[str] = None
    initial_memory: Dict[str, Any] = field(default_factory=dict)
    agent_plan: List[str] = field(default_factory=list)
    starter_code: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class UnifiedOrchestrator:
    def __init__(self, mode: str = "chat", proactivity_level: int = 1):
        self.mode = mode
        self.proactivity_level = proactivity_level
        self.artefacts = PipelineArtefacts()
        print(f"[UnifiedOrchestrator] Initialized in {mode} mode (proactivity={proactivity_level})")

    def set_proactivity_level(self, level: int):
        self.proactivity_level = level
        print(f"[UnifiedOrchestrator] Proactivity level set to {level}")

    def set_mode(self, mode: str):
        self.mode = mode
        print(f"[UnifiedOrchestrator] Switched to {mode} mode")

    def run(self, user_input: str, context: Optional[Dict] = None) -> Dict:
        if self.mode == "chat":
            return self._run_chat_mode(user_input, context)
        elif self.mode == "full_pipeline":
            return self._run_full_pipeline(user_input, context)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _run_chat_mode(self, user_input: str, context: Optional[Dict]) -> Dict:
        """Chat mode with dynamic agent selection."""
        selection = self.select_next_agent(user_input, context or {})

        if selection.get("action") == "ask_user":
            return {
                "response": selection["message"],
                "recommended_agent": selection["recommended_agent"],
                "requires_confirmation": True
            }

        # Automatic execution path
        agent = selection["recommended_agent"]
        return {
            "response": f"Running {agent} agent...",
            "recommended_agent": agent,
            "requires_confirmation": False
        }

    def _run_full_pipeline(self, user_input: str, context: Optional[Dict]) -> Dict:
        return {
            "response": f"[Full Pipeline] Executing: {user_input}",
            "status": "running"
        }

    def select_next_agent(self, user_input: str, history: Dict) -> Dict:
        """Dynamic agent selection based on proactivity level."""
        # Placeholder - will integrate real HybridLLMRouter later
        agent_result = {
            "recommended_agent": "coder",
            "confidence": 0.72,
            "top_k": [("coder", 0.72), ("analyst", 0.65)]
        }

        confidence = agent_result["confidence"]
        level = self.proactivity_level

        if level == 2:
            return agent_result

        elif level == 1:
            if confidence >= 0.65 and not self._is_large_or_risky(user_input):
                return agent_result
            else:
                return {
                    **agent_result,
                    "action": "ask_user",
                    "message": f"I'm considering the {agent_result['recommended_agent']} agent. Should I proceed?"
                }

        else:  # Level 0 - high interactivity
            return {
                **agent_result,
                "action": "ask_user",
                "message": f"Would you like me to use the {agent_result['recommended_agent']} agent next?"
            }

    def _is_large_or_risky(self, user_input: str) -> bool:
        """Simple heuristic for large/risky tasks."""
        risky_keywords = ["build", "create", "implement", "full", "production", "deploy"]
        return any(kw in user_input.lower() for kw in risky_keywords)

    def generate_artefacts(self) -> PipelineArtefacts:
        self.artefacts.focus_spec = "User wants to build X..."
        self.artefacts.agent_plan = ["planner", "coder", "tester"]
        return self.artefacts

    def load_artefacts(self, artefacts: PipelineArtefacts):
        self.artefacts = artefacts
        print("[UnifiedOrchestrator] Artefacts loaded into pipeline")


def get_orchestrator(mode: str = "chat", proactivity_level: int = 1) -> UnifiedOrchestrator:
    return UnifiedOrchestrator(mode=mode, proactivity_level=proactivity_level)