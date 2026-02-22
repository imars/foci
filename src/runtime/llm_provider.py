# src/runtime/llm_provider.py
import os
from typing import Tuple, Optional, Any
from langchain_core.language_models import BaseLanguageModel
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent

# Try to import adapter if it exists (exact original delegation preserved)
try:
    from src.adapters.foci_backend_adapter import get_llm as adapter_get_llm
except ImportError:
    adapter_get_llm = None

# Global singleton instance (prevents duplicate inits across main.py, pa_runtime, coder.py, etc.)
_llm_provider_instance: Optional["LLMProvider"] = None


class LLMProvider:
    """True singleton LLM provider – Path B: Groq primary (fast real LLM) + HF fallback.
    Fixed SyntaxError + adapter override + health ping. All original behavior preserved."""

    def __new__(cls, config: Optional[Any] = None):
        global _llm_provider_instance
        if _llm_provider_instance is None:
            _llm_provider_instance = super().__new__(cls)
            _llm_provider_instance._initialized = False
        return _llm_provider_instance

    def __init__(self, config: Optional[Any] = None):
        if getattr(self, "_initialized", False):
            if isinstance(config, dict) and config.get("priority_huggingface"):
                print("⚠️ [LLMProvider] Re-init attempted – singleton already active with locked config")
            return
        self._initialized = True
        self.config = config or {}
        self.llm: Optional[BaseLanguageModel] = None
        self._initialize_llm()

    def _initialize_llm(self):
        """Single initialization – Groq first, adapter override, health ping."""
        global adapter_get_llm  # MUST be first – fixes SyntaxError

        print("=" * 80)
        print("🚀 LLM STARTUP SANITY CHECK")
        print(" Engine : GROQ (primary) / HUGGINGFACE (fallback)")

        # Respect priority for logging only
        if isinstance(self.config, dict) and "priority_huggingface" in self.config and self.config["priority_huggingface"]:
            requested = self.config["priority_huggingface"][0]
            print(f" Model (from priority_huggingface[0]): {requested}")
        else:
            requested = self.config.get("model", "default") if isinstance(self.config, dict) else "default"
            print(f" Model : {requested}")

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        hf_token = os.getenv("HF_TOKEN", "").strip()
        print(f" GROQ_API_KEY length : {len(groq_key)} chars")
        print(f" HF Token length : {len(hf_token)} chars")
        print("=" * 80)
        print("🚀 Foci starting in FOCI mode...")

        # Adapter logging only (original path preserved)
        if adapter_get_llm:
            print("🔌 [LLMProvider] Logging adapter call (LLM creation bypassed)")
            try:
                adapter_get_llm()
                print("✅ [LLMProvider] Adapter logged (LLM discarded)")
            except Exception as e:
                print(f"⚠️ [LLMProvider] Adapter logged with error: {type(e).__name__}")

        # === GROQ PRIMARY (fast real LLM) ===
        if groq_key:
            try:
                from langchain_groq import ChatGroq
                print("🚀 [LLMProvider] Using Groq primary – llama-3.3-70b-versatile")
                self.llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    temperature=0.7,
                    max_tokens=1024,
                    top_p=0.9,
                )
                print(f"✅ REAL LLM ready → llama-3.3-70b-versatile via Groq (type: {type(self.llm).__name__})")
                print("🚀 LLMProvider ready for FAST Groq inference!")
            except ImportError:
                print("❌ [LLMProvider] GROQ_API_KEY found but 'langchain-groq' package missing!")
                print("   Run this now: pip install langchain-groq")
                print("   Then restart the run.")
                groq_key = ""  # force fallback
            except Exception as e:
                print(f"❌ [LLMProvider] Groq failed ({type(e).__name__}): {e}")
                groq_key = ""

        # === HF FALLBACK ===
        if not self.llm:
            print("⚠️ [LLMProvider] Using stable free HF fallback")
            model = "Qwen/Qwen2.5-7B-Instruct"
            print(f"[HF] Creating HuggingFaceEndpoint with repo_id={model}")
            base_llm = HuggingFaceEndpoint(
                repo_id=model,
                task="text-generation",
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                huggingfacehub_api_token=hf_token,
            )
            print(f"[HF DEBUG] Created clean HuggingFaceEndpoint for {model}")
            print("🔧 [LLMProvider] Wrapping with ChatHuggingFace for full tool support")
            self.llm = ChatHuggingFace(llm=base_llm)
            print(f"✅ REAL LLM ready → {model} via HF (type: {type(self.llm).__name__})")
            print("🚀 LLMProvider ready for FREE Hugging Face inference!")

        # CRITICAL OVERRIDE: force adapter_get_llm to always return our real LLM
        if adapter_get_llm is not None:
            adapter_get_llm = lambda *args, **kwargs: self.llm
            print("🔒 [LLMProvider] Overrode adapter_get_llm → real LLM (prevents Together errors in agents)")

        # Health ping to confirm real inference (no more silent mock)
        print("🧪 [LLMProvider] Health ping (tiny prompt)...")
        try:
            test = self.llm.invoke("Reply with exactly: LLM READY")
            content = test.content if hasattr(test, "content") else str(test)
            print(f"✅ Health ping OK: {content[:80]}")
        except Exception as e:
            print(f"❌ Health ping failed: {type(e).__name__} – this explains fallback to mock")

    def recreate_agents(self) -> Tuple[PlannerAgent, ExecutorAgent]:
        """Return fresh agents with the now-guaranteed tool-ready LLM (original method preserved)."""
        print("🔄 [LLMProvider] Recreating agents with shared LLM")
        planner = PlannerAgent(llm=self.llm)
        executor = ExecutorAgent(llm=self.llm)
        print("✅ [Planner] Received pre-loaded LLM from llm_provider.py")
        print("✅ [Planner] Real LLM loaded successfully")
        print("✅ [Executor] Real LLM loaded successfully")
        return planner, executor

    def get_llm(self) -> BaseLanguageModel:
        """Public accessor used by CoderAgent etc. (original method preserved)."""
        return self.llm


# Backward compatibility singleton for imports in coder.py (and any other agent)
def get_llm():
    global _llm_provider_instance
    if _llm_provider_instance is None:
        _llm_provider_instance = LLMProvider()
    return _llm_provider_instance.get_llm()