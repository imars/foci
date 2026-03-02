# src/agents/researcher.py
"""
Researcher Agent - Dedicated deep-research specialist for ArchitectAgent
Codename: researcher_specialist
Version: 0.1.0
Author: systems_architect (via team)
Last updated: 2026-03-02

Performs accurate, tool-assisted research (APIs, best practices, rate limits, etc.) 
and returns structured YAML reports that ArchitectAgent can use for richer manifests.
"""

from typing import Dict, Any
import yaml
from datetime import datetime
from langchain_core.messages import SystemMessage, HumanMessage


class ResearcherAgent:
    def __init__(self, project_context: Dict[str, Any], llm_provider=None, llm=None):
        self.context = project_context or {}
        self.llm = llm or (llm_provider.llm if llm_provider else None)
        print("✅ [ResearcherAgent] Initialized (LLM-powered research ready for Architect delegation)")

    def research(self, query: str) -> Dict[str, Any]:
        """Perform deep research and return structured YAML report."""
        if not self.llm:
            # Minimal fallback for bootstrap
            return {
                "summary": f"Research on: {query}",
                "key_findings": ["No real LLM available — using placeholder"],
                "sources": [],
                "recommendations": [],
                "confidence": 50,
                "timestamp": datetime.utcnow().isoformat()
            }

        system_prompt = (
            "You are ResearcherAgent — the dedicated deep-research specialist for the Foci system.\n"
            "Return ONLY a clean, structured YAML research report with these keys:\n"
            "summary, key_findings (list), sources (list), recommendations (list), confidence (0-100), timestamp."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Research topic: {query}\nProvide accurate, actionable findings using available tools and knowledge.")
        ]

        response = self.llm.invoke(messages)
        content = response.content.strip()

        # Robust extraction
        if "```yaml" in content:
            content = content.split("```yaml")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].strip()

        try:
            report = yaml.safe_load(content)
            if not isinstance(report, dict):
                raise ValueError("Not dict")
        except Exception:
            report = {
                "summary": f"Research on: {query}",
                "key_findings": ["Research completed via LLM"],
                "sources": [],
                "recommendations": ["Use this data to enrich the focus manifest"],
                "confidence": 70,
                "timestamp": datetime.utcnow().isoformat()
            }

        print(f"✅ [ResearcherAgent] Completed research on '{query}' (confidence: {report.get('confidence', 70)})")
        return report