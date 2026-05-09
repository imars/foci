# src/orchestration/unified_orchestrator.py
"""
UnifiedOrchestrator

Core shared layer for both Chat Mode and Full Pipeline.
Supports artefact handoff between modes.

Initial structure - Phase 1 of implementation.
"""
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

@dataclass
class PipelineArtefacts:
    """Structured output from chat mode that can be front-loaded into full pipeline."""
    focus_spec: Optional[str] = None
    initial_memory: Dict[str, Any] = field(default_factory=dict)
    agent_plan: List[str] = field(default_factory=list)
    starter_code: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class UnifiedOrchestrator:
    def __init__(self, mode: str = "chat"):
        self.mode = mode  # "chat" or "full_pipeline"
        self.artefacts = PipelineArtefacts()
        print(f"[UnifiedOrchestrator] Initialized in {mode} mode")

    def set_mode(self, mode: str):
        """Switch between chat and full pipeline mode."""
        self.mode = mode
        print(f"[UnifiedOrchestrator] Switched to {mode} mode")

    def run(self, user_input: str, context: Optional[Dict] = None) -> Dict:
        """Main entry point. Routes based on current mode."""
        if self.mode == "chat":
            return self._run_chat_mode(user_input, context)
        elif self.mode == "full_pipeline":
            return self._run_full_pipeline(user_input, context)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _run_chat_mode(self, user_input: str, context: Optional[Dict]) -> Dict:
        """Lightweight chat-driven interaction with planning."""
        # Placeholder - will integrate with HybridLLMRouter later
        return {
            "response": f"[Chat Mode] Processed: {user_input}",
            "suggested_next": "Would you like to generate artefacts and switch to full pipeline?"
        }

    def _run_full_pipeline(self, user_input: str, context: Optional[Dict]) -> Dict:
        """Full auto-programming pipeline (existing logic)."""
        # Placeholder - will integrate with existing pipeline
        return {
            "response": f"[Full Pipeline] Executing: {user_input}",
            "status": "running"
        }

    def generate_artefacts(self) -> PipelineArtefacts:
        """Produce artefacts from current chat session for handoff."""
        # TODO: Extract from chat history + HybridLLMRouter
        self.artefacts.focus_spec = "User wants to build X..."
        self.artefacts.agent_plan = ["planner", "coder", "tester"]
        return self.artefacts

    def load_artefacts(self, artefacts: PipelineArtefacts):
        """Front-load artefacts into full pipeline."""
        self.artefacts = artefacts
        print("[UnifiedOrchestrator] Artefacts loaded into pipeline")

# Factory for easy use
 def get_orchestrator(mode: str = "chat") -> UnifiedOrchestrator:
    return UnifiedOrchestrator(mode=mode)