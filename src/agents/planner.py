# src/agents/planner.py
"""
PlannerAgent — Now the true intelligent coordinator
Decides researcher/architect/coder/tester/executor/END
Loads full prompt + success criteria from planner.yaml
NEW: Emergency loop-breaker for repeating "Hybrid ChromaDB" routing pattern.
"""
import hashlib
import time
from typing import Tuple, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.adapters.foci_backend_adapter import get_llm
import yaml
from pathlib import Path

# === Load config & prompt from sibling YAML ===
BOOTSTRAP_PATH = Path(__file__).parent / "planner.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    _BOOTSTRAP = yaml.safe_load(f)

class PlannerAgent:
    def __init__(self, llm=None):
        print("🧠 [Planner] Initializing as COORDINATOR...")
        if llm is None:
            self.llm = get_llm(temperature=0.0)
        else:
            self.llm = llm
        self.use_mock = self.llm is None
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", _BOOTSTRAP["system_prompt"]),
        ])
        if not self.use_mock and self.llm is not None:
            self.chain = self.prompt | self.llm | StrOutputParser()
        self.consecutive_routing = 0  # Emergency loop-breaker counter
        print(f"✅ [Planner] Loaded v{_BOOTSTRAP['version']} — coordinator routing + success criteria active + loop-breaker")

    def set_llm(self, llm):
        """Swap the LLM for task-appropriate load balancing."""
        self.llm = llm
        self.use_mock = llm is None
        if not self.use_mock and llm is not None:
            self.chain = self.prompt | llm | StrOutputParser()

    def plan(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        messages = state.get("messages", [])
        conversation = "\n".join([f"{m.type}: {m.content}" for m in messages[-10:]])

        if self.use_mock or self.llm is None:
            fallback_id = hashlib.md5(f"fallback-{time.time()}".encode()).hexdigest()[:12]
            response = f"NEXT_STEP: Route based on manifest\nREASON: Coordinator fallback\nASSIGNED_ROLE: architect\nNEXT_FOCUS_ID: {fallback_id}"
            return response, "architect"

        try:
            response = self.chain.invoke({
                "focus_manifest": str(focus_manifest),
                "conversation": conversation,
            })
            # focus_024 inc.1 — accumulate token usage from this call.
            # chain.invoke returns a string for most LLMChain configs,
            # but the underlying AIMessage is reachable via the llm's
            # last response when available. Best-effort — extraction
            # failures are silent no-ops.
            try:
                from src.utils.llm_utils import accumulate_token_usage
                # Most chains don't expose the AIMessage directly; try the
                # underlying llm's `_last_message` or similar. Fall back to
                # passing the chain output, which extract_token_usage will
                # read as a string (no usage fields → zeros).
                candidate = getattr(self, "_last_llm_response", None) or response
                model_name = getattr(self.llm, "model_name", "") or \
                    getattr(self.llm, "model", "") or ""
                accumulate_token_usage(candidate, model_name=str(model_name))
            except Exception:
                pass
            print("✅ [Planner] Coordinator decision made")
        except Exception as e:
            print(f"⚠️ Planner error: {e} — fallback to architect")
            fallback_id = hashlib.md5(f"fallback-{time.time()}".encode()).hexdigest()[:12]
            response = f"NEXT_STEP: Create rich manifest\nREASON: Safe coordinator fallback\nASSIGNED_ROLE: architect\nNEXT_FOCUS_ID: {fallback_id}"

        # === EMERGENCY LOOP-BREAKER ===
        if "Hybrid ChromaDB routing applied" in response or "route accordingly" in response.lower():
            self.consecutive_routing += 1
            if self.consecutive_routing >= 3:
                print("🚨 [Planner] LOOP-BREAKER ACTIVATED — forcing executor to break routing cycle")
                response += "\nLOOP-BREAKER ACTIVATED: Forcing executor to prevent infinite routing loop."
                next_role = "executor"
                self.consecutive_routing = 0
            else:
                next_role = "researcher"
        else:
            self.consecutive_routing = 0
            next_role = "coder"

        if "ASSIGNED_ROLE:" in response:
            try:
                role_part = response.split("ASSIGNED_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "coder", "tester", "executor", "researcher", "architect", "end"):
                    next_role = role_part
            except Exception:
                pass

        print(f"✅ [Planner] Routing to {next_role.upper()} (coordinator decision)")
        return response, next_role

# Singleton
_planner_instance = None
def get_planner() -> PlannerAgent:
    global _planner_instance
    if _planner_instance is None:
        _planner_instance = PlannerAgent()
    return _planner_instance