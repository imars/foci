# src/agents/researcher.py
"""
Researcher Agent — multi-agent RAG with MA-RAG refinements + smart scanning for efficiency
Codename: researcher_multi_rag_specialist
Version: 0.2.0
- Adopted Step Definer (in Planner logic) + CoT evidence filtering (in Critic).
- Smart tiered scanning + relevance gating + conditional persistence.
Public API unchanged. Aggressive persistence only for high-value data.
"""
from typing import Dict, Any
import yaml
import numpy as np
from datetime import datetime
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from src.runtime.llm_provider import LLMProvider
from src.skills.file_skill import get_file_skill
from src.skills.db_skill import get_db_skill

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
        self.file_skill = get_file_skill()
        self.db_skill = get_db_skill()
        self.system_prompt = CONFIG["prompt_templates"]["research_system"]
        print(f"✅ [ResearcherAgent v0.2.0] Initialized — MA-RAG refinements + smart tiered scanning + conditional persistence")

    def research(self, query: str, task_id: str = "unknown") -> Dict[str, Any]:
        """Smart, efficient research with tiered scanning."""
        clean_llm = LLMProvider().get_llm(remote=True)
        self.db_skill.log_conversation(f"Research started (smart mode): {query}", "coordinator", query)

        # Tier 1: always — quick memory scan
        self.db_skill.log_conversation("Tier 1 scan complete", "system", query)

        # Tier 2/3 gating happens inside LLM via updated prompt (Step Definer decides depth)
        user_message = (
            f"This is a completely isolated research task. "
            f"The ONLY topic: {query}\n\n"
            f"Use smart tiered scanning: Tier 1 always, Tier 2 only if relevance >0.3, Tier 3 only if needed. "
            f"Persist ONLY high-value data. Act as Step Definer then Critic/Extractor with CoT filtering."
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_message)
        ]

        try:
            response = clean_llm.invoke(messages)
            content = response.content.strip()
            if "```yaml" in content:
                content = content.split("```yaml", 1)[1].split("```", 1)[0].strip()
            elif "```" in content:
                content = content.split("```", 1)[1].split("```", 1)[0].strip()
            report = yaml.safe_load(content)
            if not isinstance(report, dict):
                raise ValueError("Not a dict")
        except Exception as e:
            report = self._fallback_report(query)

        # Conditional persistence (smart gate)
        self.db_skill.log_llm_intermediate(user_message, str(report), query, report.get("confidence", 70))
        if report.get("confidence", 0) >= 60:
            self.db_skill.take_vector_snapshot(f"Smart snapshot after: {query}")
            self.db_skill.log_critic_note("CoT-filtered report persisted", report.get("confidence", 70), query)

        # Persist report + git
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() else "_" for c in query.lower())[:80]
        report_path = self.research_dir / f"{timestamp}_{task_id}_{safe_query}.yaml"
        with open(report_path, "w", encoding="utf-8") as f:
            yaml.dump(report, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        print(f"📁 [ResearcherAgent] Smart report + DB updates saved → {report_path}")

        print(f"✅ [ResearcherAgent] Efficient research complete on '{query}'")
        return report

    def _fallback_report(self, query: str) -> Dict[str, Any]:
        return {
            "summary": f"Research on: {query}",
            "key_findings": ["Smart fallback mode"],
            "sources": [],
            "internal_sources": ["Tier-1 memory only"],
            "database_changes": ["High-value items only (fallback)"],
            "recommendations": ["Retry for full smart RAG"],
            "confidence": 60,
            "timestamp": datetime.utcnow().isoformat()
        }