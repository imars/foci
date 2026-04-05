# src/models/research_report.py
"""
Pydantic ResearchReport model — canonical structured output for ResearcherAgent v0.3.0
Clean, reusable, fully backward-compatible with existing YAML reports.
Used for structured LLM output + YamlValidator fallback.
Debug mode dumps raw .model_dump() before validation.
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from datetime import datetime

class ResearchReport(BaseModel):
    """Structured research report matching researcher.yaml output schema + new MA-RAG fields."""
    summary: str = Field(..., description="One-paragraph executive summary of the topic")
    key_findings: List[str] = Field(..., description="Bullet-style key facts (CoT-filtered)")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="External web sources with freshness")
    internal_sources: List[str] = Field(default_factory=list, description="VectorMemory / SimpleMemory hits")
    evidence_chain: List[str] = Field(default_factory=list, description="Step Definer CoT steps (for debug/traceability)")
    database_changes: List[str] = Field(default_factory=list, description="What was persisted (Coordinator-approved)")
    persisted_items: List[str] = Field(default_factory=list, description="High-value items actually written to DB/vector")
    recommendations: List[str] = Field(default_factory=list, description="Actionable next steps for Architect/Coder")
    confidence: int = Field(..., ge=0, le=100, description="0-100 overall confidence")
    freshness_score: float = Field(0.0, ge=0.0, le=1.0, description="Aggregate freshness of sources (0-1)")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_yaml(self) -> str:
        """Helper for clean YAML export (used in both structured and fallback paths)."""
        import yaml
        return yaml.dump(self.model_dump(), default_flow_style=False, sort_keys=False, allow_unicode=True)