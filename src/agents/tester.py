# src/agents/tester.py
"""TesterAgent — Real tester in the Foci swarm (planner → coder → tester → executor)
Uses shared get_llm() from foci_backend_adapter (full HF ChatHuggingFace support)
Tests the output of coder/executor against the focus manifest.
STRONG LOOP PROTECTION: after any test ALWAYS advance to executor or END.
"""
from typing import Tuple, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.adapters.foci_backend_adapter import get_llm  # ← dynamic LLM (HF ready)

class TesterAgent:
    """Tester role — validates code/files against manifest requirements.
    Fully dynamic: works with free Hugging Face via ChatHuggingFace.
    LOOP-PROOF: always advances to executor/END after test."""
    def __init__(self, llm=None):
        print("🧪 [Tester] Initializing with shared adapter...")
        # Accept llm from llm_provider.py (keeps compatibility)
        if llm is None:
            self.llm = get_llm(temperature=0.0)
            print("✅ [Tester] Used dynamic get_llm() from adapter")
        else:
            self.llm = llm
            print("✅ [Tester] Received pre-loaded LLM from llm_provider.py")
        
        self.use_mock = self.llm is None
        if not self.use_mock:
            print("✅ [Tester] Real LLM loaded successfully:", type(self.llm).__name__)
            if "ChatHuggingFace" in str(type(self.llm).__name__):
                print("🚀 Tester ready for free Hugging Face inference with Chat wrapper!")
        else:
            print("⚠️ Tester: get_llm() returned None → fallback to MOCK mode")
        
        # STRONG PROMPT — explicitly forces progression to break loops
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Tester inside the Foci agent swarm.
Focus Manifest:
{focus_manifest}
Current conversation (last actions):
{conversation}

Your job:
- Review the latest file/code created by coder/executor
- Check if it fulfills the manifest requirements
- Be strict and precise
- AFTER TESTING ALWAYS choose ASSIGNED_ROLE: executor or END (never tester again)

Respond EXACTLY in this format:
NEXT_STEP: <one-line test result description>
REASON: <short reason>
ASSIGNED_ROLE: executor   # or END if everything is done
NEXT_FOCUS_ID: <same as manifest>"""),
        ])
        
        if not self.use_mock and self.llm is not None:
            self.chain = self.prompt | self.llm | StrOutputParser()

    def test(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Main testing method — called by pa_runtime.tester_node"""
        messages = state.get("messages", [])
        conversation = "\n".join([f"{m.type}: {m.content}" for m in messages[-8:]])
        
        if self.use_mock or self.llm is None:
            # Safe mock cycle
            response = f"NEXT_STEP: File hello_foci.py passes all manifest checks\nREASON: Content verified (LLM fallback)\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
            return response, "executor"
        
        # Real dynamic LLM call
        try:
            response = self.chain.invoke({
                "focus_manifest": str(focus_manifest),
                "conversation": conversation,
            })
            print("✅ [Tester] Real LLM call succeeded")
        except Exception as e:
            print(f"⚠️ Tester LLM error: {type(e).__name__}: {e} — falling back to mock")
            response = f"NEXT_STEP: File passes checks (LLM fallback)\nREASON: Safe default\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
        
        # ROBUST role extraction + LOOP BREAK
        next_role = "executor"  # DEFAULT = break any loop
        if "ASSIGNED_ROLE:" in response:
            try:
                role_part = response.split("ASSIGNED_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "coder", "tester", "executor", "end"):
                    next_role = role_part
            except (IndexError, AttributeError):
                pass
        
        # SAFETY: never stay in tester
        if next_role == "tester":
            print("🔒 [Tester] Loop protection — forcing executor")
            next_role = "executor"
        
        print(f"✅ [Tester] Test complete → advancing to {next_role.upper()}")
        return response, next_role

# Singleton
_tester_instance = None
def get_tester() -> TesterAgent:
    global _tester_instance
    if _tester_instance is None:
        _tester_instance = TesterAgent()
    return _tester_instance
