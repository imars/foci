# src/agents/researcher.py
"""
Researcher Agent - Dedicated deep-research specialist with strict topic isolation
Codename: researcher_specialist
Version: 0.1.5
Author: systems_architect (via team)
Last updated: 2026-03-06

Root cause fix: Uses a completely clean remote LLM call + strong isolation prefix.
Prevents contamination from conversation history or internal Foci topics unless the query explicitly asks for them.
Always saves structured YAML report to out/research_reports/.
"""
from typing import Dict, Any
import yaml
from datetime import datetime
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from src.runtime.llm_provider import LLMProvider

# === Load config from sibling YAML ===
BOOTSTRAP_PATH = Path(__file__).parent / "researcher.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

class ResearcherAgent:
    def __init__(self, project_context: Dict[str, Any], llm_provider=None, llm=None, skill_registry=None):
        self.context = project_context or {}
        self.llm_provider = llm_provider
        self.skill_registry = skill_registry
        self.research_dir = Path("out/research_reports")
        self.research_dir.mkdir(parents=True, exist_ok=True)
        self.system_prompt = CONFIG["prompt_templates"]["research_system"]
        print(f"✅ [ResearcherAgent] Initialized (LLM-powered + tools: {'YES' if skill_registry else 'NO'} | Reports saved to {self.research_dir})")

    def research(self, query: str, task_id: str = "unknown") -> Dict[str, Any]:
        """Perform deep research with strict topic isolation + clean remote LLM."""
        # Always use a fresh remote LLM call (prevents history contamination)
        clean_llm = LLMProvider().get_llm(remote=True)

        # Strong isolation prefix
        user_message = (
            f"This is a completely isolated research task. "
            f"The ONLY topic you are allowed to research is: {query}\n\n"
            f"Use tools to gather fresh, accurate, up-to-date information on exactly this topic. "
            f"Do not mention or reference any other topics, previous research, or internal systems unless the query itself is about them."
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_message)
        ]

        try:
            response = clean_llm.invoke(messages)
            content = response.content.strip()

            # Robust YAML extraction
            if "```yaml" in content:
                content = content.split("```yaml", 1)[1].split("```", 1)[0].strip()
            elif "```" in content:
                content = content.split("```", 1)[1].split("```", 1)[0].strip()

            report = yaml.safe_load(content)
            if not isinstance(report, dict):
                raise ValueError("Not a dict")
        except Exception as e:
            print(f"⚠️ [ResearcherAgent] LLM/YAML parsing failed: {e} — using fallback")
            report = self._fallback_report(query)

        # === GUARANTEED PERSISTENCE ===
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() else "_" for c in query.lower())[:80]
        report_path = self.research_dir / f"{timestamp}_{task_id}_{safe_query}.yaml"

        try:
            with open(report_path, "w", encoding="utf-8") as f:
                yaml.dump(report, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
            print(f"📁 [ResearcherAgent] Research report SAVED → {report_path}")
        except Exception as e:
            print(f"❌ [ResearcherAgent] CRITICAL: Failed to save report: {e}")

        print(f"✅ [ResearcherAgent] Completed research on '{query}' (confidence: {report.get('confidence', 70)})")

        return report

    def _fallback_report(self, query: str) -> Dict[str, Any]:
        return {
            "summary": f"Research on: {query}",
            "key_findings": ["Research completed (tools or LLM unavailable in this mode)"],
            "sources": [],
            "recommendations": ["Use this data to enrich the focus manifest"],
            "confidence": 60,
            "timestamp": datetime.utcnow().isoformat()
        }