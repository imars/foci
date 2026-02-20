# src/agents/planner.py
"""PlannerAgent — Foci MVP (updated for full dynamic LLM provider)
Uses the shared foci_backend_adapter.get_llm() so **any** engine (HuggingFace, OpenRouter, Ollama, etc.)
is chosen purely from config/config.yaml + .env — no code changes needed ever again.
"""
from typing import Tuple, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.adapters.foci_backend_adapter import get_llm   # ← dynamic LLM factory

class PlannerAgent:
    """Planner role — decides next_role and next_step for the swarm.
    Fully dynamic: works with HuggingFace free tier, OpenRouter, Ollama, etc."""
    def __init__(self, llm=None):
        self.use_mock = llm is None
        if self.use_mock:
            print("⚠️ Planner in MOCK mode (OpenAI quota exceeded)")
            self.llm = None
        else:
            # Use the shared dynamic LLM (from config + .env)
            self.llm = get_llm(temperature=0.0) or None
            if self.llm is None:
                print("⚠️ Planner LLM fallback to mock")
                self.use_mock = True

        # Prompt (keeps your original logic style)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Planner inside the Foci agent swarm.
Focus Manifest:
{focus_manifest}

Current conversation:
{conversation}

Your job:
- Analyze the manifest and current state
- Decide the next concrete step
- Choose the best next role (coder / tester / executor / planner / END)
- Be concise and strict

Respond EXACTLY in this format:
NEXT_STEP: <one-line action description>
REASON: <short reason>
ASSIGNED_ROLE: <coder|tester|executor|planner|END>
NEXT_FOCUS_ID: <same as manifest>"""),
        ])
        if not self.use_mock and self.llm is not None:
            self.chain = self.prompt | self.llm | StrOutputParser()

    def plan(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Main planning method — called by pa_runtime.planner_node"""
        messages = state.get("messages", [])
        conversation = "\n".join([f"{m.type}: {m.content}" for m in messages[-5:]])  # last 5 messages

        if self.use_mock or self.llm is None:
            # Mock cycle for testing (already working in your logs)
            roles = ["coder", "tester", "executor"]
            next_role = roles[len(messages) % 3]
            response = f"NEXT_STEP: Create a file named hello_foci.py in the out/ directory with the foci content.\nREASON: Fulfills the loaded manifest\nASSIGNED_ROLE: {next_role}\nNEXT_FOCUS_ID: c366cea7a213"
            return response, next_role

        # Real dynamic LLM call (HuggingFace / OpenRouter / Ollama — whatever is in config)
        try:
            response = self.chain.invoke({
                "focus_manifest": str(focus_manifest),
                "conversation": conversation,
            })
        except Exception as e:
            print(f"⚠️ Planner LLM error: {e} — falling back to mock")
            roles = ["coder", "tester", "executor"]
            next_role = roles[len(messages) % 3]
            response = f"NEXT_STEP: Create a file named hello_foci.py in the out/ directory with the foci content.\nREASON: Fulfills the loaded manifest (LLM fallback)\nASSIGNED_ROLE: {next_role}\nNEXT_FOCUS_ID: c366cea7a213"

        # Extract next_role (same robust parsing as executor)
        next_role = "executor"
        if "ASSIGNED_ROLE:" in response:
            try:
                role_part = response.split("ASSIGNED_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "coder", "tester", "executor", "end"):
                    next_role = role_part
            except (IndexError, AttributeError):
                pass

        return response, next_role

# Singleton (keeps your original pattern)
_planner_instance = None
def get_planner() -> PlannerAgent:
    global _planner_instance
    if _planner_instance is None:
        _planner_instance = PlannerAgent()
    return _planner_instance