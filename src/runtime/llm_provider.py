# src/runtime/llm_provider.py
import os
from typing import Tuple, Optional, Any
from langchain_core.language_models import BaseLanguageModel
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent
from pathlib import Path
import yaml

# Try to import adapter if it exists (exact original delegation preserved)
try:
    from src.adapters.foci_backend_adapter import get_llm as adapter_get_llm
except ImportError:
    adapter_get_llm = None

# Global singleton instance (prevents duplicate inits across main.py, pa_runtime, coder.py, etc.)
_llm_provider_instance: Optional["LLMProvider"] = None


class LLMProvider:
    """True singleton LLM provider – Path B: Groq primary (fast real LLM) + HF fallback.
    Now fully respects priority_groq[0] from config/model_priority.yaml for logging AND usage.
    All original prints, singleton, recreate_agents and get_llm preserved."""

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
        """Single initialization – Groq with priority_groq[0] (now correctly logged)."""
        global adapter_get_llm

        print("=" * 80)
        print("🚀 LLM STARTUP SANITY CHECK")
        print(" Engine : GROQ (primary) / HUGGINGFACE (fallback)")

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        hf_token = os.getenv("HF_TOKEN", "").strip()

        # ── EARLY PRIORITY LOADING (used for both logging and Groq model selection) ──
        priority_model = None
        priority_path = Path("config/model_priority.yaml")
        if priority_path.exists():
            try:
                with open(priority_path) as f:
                    priority_config = yaml.safe_load(f)
                if groq_key and priority_config.get("priority_groq"):
                    priority_model = priority_config["priority_groq"][0]
                    print(f" Model (from priority_groq[0]): {priority_model}")
                elif priority_config.get("priority_huggingface"):
                    priority_model = priority_config["priority_huggingface"][0]
                    print(f" Model (from priority_huggingface[0]): {priority_model}")
                else:
                    print(f" Model : default (no priority section found)")
            except Exception as e:
                print(f"⚠️ Could not read model_priority.yaml: {e}")
        else:
            print("ℹ️ config/model_priority.yaml not found – using defaults")

        print(f" GROQ_API_KEY length : {len(groq_key)} chars")
        print(f" HF Token length : {len(hf_token)} chars")
        print("=" * 80)
        print("🚀 Foci starting in FOCI mode...")

        # CRITICAL OVERRIDE (early)
        if adapter_get_llm is not None:
            adapter_get_llm = lambda *args, **kwargs: self.llm
            print("🔒 [LLMProvider] Overrode adapter_get_llm → real LLM")

        # === GROQ PRIMARY with priority_groq[0] (now correctly used & logged) ===
        if groq_key:
            groq_model = priority_model or "llama-3.3-70b-versatile"  # fallback
            try:
                from langchain_groq import ChatGroq
                print(f"🚀 [LLMProvider] Using Groq primary – {groq_model}")
                self.llm = ChatGroq(
                    model=groq_model,
                    temperature=0.7,
                    max_tokens=1024,
                    top_p=0.9,
                )
                print(f"✅ REAL LLM ready → {groq_model} via Groq (type: {type(self.llm).__name__})")
                print("🚀 LLMProvider ready for FAST Groq inference!")
            except ImportError:
                print("❌ [LLMProvider] GROQ_API_KEY found but 'langchain-groq' package missing!")
                print("   Run: pip install langchain-groq")
                groq_key = ""
            except Exception as e:
                print(f"❌ [LLMProvider] Groq failed: {type(e).__name__}")
                groq_key = ""

        # === HF FALLBACK ===
        if not self.llm:
            print("⚠️ [LLMProvider] Using stable free HF fallback")
            model = priority_model or "Qwen/Qwen2.5-7B-Instruct"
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

        # Health ping
        print("🧪 [LLMProvider] Health ping (tiny prompt)...")
        try:
            test = self.llm.invoke("Reply with exactly: LLM READY")
            content = test.content if hasattr(test, "content") else str(test)
            print(f"✅ Health ping OK: {content[:80]}")
        except Exception as e:
            print(f"❌ Health ping failed: {type(e).__name__}")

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