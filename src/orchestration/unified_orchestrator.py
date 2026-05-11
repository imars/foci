# src/orchestration/unified_orchestrator.py
"""
UnifiedOrchestrator

Integrated with advanced MemoryManager.
Adversarial fixes applied: configurable thresholds, improved error handling, better logging.
"""
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

import time
import logging

from src.agents.assistant.hybrid_llm_router import get_hybrid_router
from src.memory.memory_manager import get_memory_manager

try:
    from src.agents.planner import get_planner
    from src.agents.coder import get_coder
    from src.agents.analyst import get_analyst
    from src.agents.researcher import get_researcher
except ImportError:
    get_planner = get_coder = get_analyst = get_researcher = None

logger = logging.getLogger(__name__)

@dataclass
class PipelineArtefacts:
    focus_spec: Optional[str] = None
    initial_memory: Dict[str, Any] = field(default_factory=dict)
    agent_plan: List[str] = field(default_factory=list)
    starter_code: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class UnifiedOrchestrator:
    # Adversarial fix: configurable thresholds (was hardcoded)
    DEFAULT_MAX_ITERATIONS = 5
    DEFAULT_CONFIDENCE_THRESHOLD = 0.65
    DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.3

    def __init__(self, mode: str = "chat", proactivity_level: int = 1, max_iterations: int = None, confidence_threshold: float = None):
        self.mode = mode
        self.proactivity_level = proactivity_level
        self.max_iterations = max_iterations or self.DEFAULT_MAX_ITERATIONS
        self.confidence_threshold = confidence_threshold or self.DEFAULT_CONFIDENCE_THRESHOLD
        self.router = get_hybrid_router()
        self.memory_manager = get_memory_manager()
        self.artefacts = PipelineArtefacts()
        print(f"[UnifiedOrchestrator] Initialized in {mode} mode (proactivity={proactivity_level}, max_iter={self.max_iterations})")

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
        """Chat mode with advanced memory."""
        iteration = 0
        current_input = user_input
        results = []
        context = context or {}

        # Get relevant memories
        memory_context = self.memory_manager.get_relevant_context(user_input)
        context.update(memory_context)

        while iteration < self.max_iterations:
            selection = self.select_next_agent(current_input, context)

            if selection.get("action") == "ask_user":
                return {
                    "response": selection["message"],
                    "recommended_agent": selection["recommended_agent"],
                    "requires_confirmation": True,
                    "history": results
                }

            agent_name = selection["recommended_agent"]
            result = self._execute_agent(agent_name, current_input, context)
            results.append({"agent": agent_name, "result": result})

            # Store in memory manager
            self.memory_manager.add_memory(
                key=f"{agent_name}_{iteration}",
                value=result,
                memory_type="episodic"
            )

            if self._should_stop(result, iteration):
                break

            current_input = f"Continue based on: {result.get('response', '')}"
            iteration += 1

        # Consolidate memory periodically
        if iteration > 2:
            self.memory_manager.consolidate_memory()

        return {
            "response": "Iterative execution completed.",
            "history": results,
            "iterations": iteration,
            "memory_context": memory_context
        }

    def _should_stop(self, result: Dict, iteration: int) -> bool:
        if iteration >= self.max_iterations - 1:
            return True
        if result.get("status") in ["complete", "done", "success"]:
            return True
        if "done" in str(result.get("response", "")).lower():
            return True
        if result.get("confidence", 1.0) < self.DEFAULT_LOW_CONFIDENCE_THRESHOLD:
            return True
        return False

    def _execute_agent(self, agent_name: str, user_input: str, context: Optional[Dict]) -> Dict:
        start = time.time()

        agent_map = {
            "planner": get_planner,
            "coder": get_coder,
            "analyst": get_analyst,
            "researcher": get_researcher,
        }

        agent_factory = agent_map.get(agent_name.lower())

        if agent_factory:
            try:
                agent = agent_factory()
                if hasattr(agent, "run"):
                    result = agent.run(user_input, context=context)
                else:
                    result = {"response": f"{agent_name} executed", "status": "success"}
            except Exception as e:
                logger.error(f"Agent {agent_name} failed: {e}", exc_info=True)
                result = {"response": f"Error executing {agent_name}: {str(e)}", "status": "error", "error": str(e)}
        else:
            result = {"response": f"[{agent_name.upper()}] Executed: {user_input}", "status": "success"}

        elapsed = time.time() - start
        result["execution_time_ms"] = round(elapsed * 1000, 1)
        return result

    def _run_full_pipeline(self, user_input: str, context: Optional[Dict]) -> Dict:
        return {
            "response": f"[Full Pipeline] Executing: {user_input}",
            "status": "running"
        }

    def select_next_agent(self, user_input: str, history: Dict) -> Dict:
        agent_result = self.router.select_agent(user_input)
        intent_result = self.router.intent_check(user_input)

        result = {
            "recommended_agent": agent_result.get("recommended_agent", intent_result.get("recommended_agent", "coder")),
            "confidence": max(agent_result.get("confidence", 0.5), intent_result.get("confidence", 0.5)),
            "top_k": agent_result.get("top_k", []),
            "category": intent_result.get("category", "exploratory_help")
        }

        confidence = result["confidence"]
        level = self.proactivity_level

        if level == 2:
            return result

        elif level == 1:
            if confidence >= self.confidence_threshold and not self._is_large_or_risky(user_input):
                return result
            else:
                return {
                    **result,
                    "action": "ask_user",
                    "message": f"I'm considering the {result['recommended_agent']} agent. Should I proceed?"
                }

        else:
            return {
                **result,
                "action": "ask_user",
                "message": f"Would you like me to use the {result['recommended_agent']} agent next?"
            }

    def _is_large_or_risky(self, user_input: str) -> bool:
        risky_keywords = ["build", "create", "implement", "full", "production", "deploy"]
        return any(kw in user_input.lower() for kw in risky_keywords)

    def generate_artefacts(self) -> PipelineArtefacts:
        self.artefacts.focus_spec = "User wants to build X..."
        self.artefacts.agent_plan = ["planner", "coder", "tester"]
        return self.artefacts

    def load_artefacts(self, artefacts: PipelineArtefacts):
        self.artefacts = artefacts
        print("[UnifiedOrchestrator] Artefacts loaded into pipeline")


def get_orchestrator(mode: str = "chat", proactivity_level: int = 1, max_iterations: int = None, confidence_threshold: float = None) -> UnifiedOrchestrator:
    return UnifiedOrchestrator(mode=mode, proactivity_level=proactivity_level, max_iterations=max_iterations, confidence_threshold=confidence_threshold)