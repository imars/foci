# src/types/signals.py
"""AgentSignal — data model for agent self-policing signals.

Agents emit signals when they detect systemic issues (not just task failures).
Systemic signals get filed as GitHub issues; task-specific ones are logged only.
"""
import time
from dataclasses import dataclass, field
from typing import Dict, Any

# Signal types that are systemic (filed as GitHub issues)
SYSTEMIC_TYPES = frozenset({
    "systemic_gap",
    "missing_dependency",
    "config_error",
    "knowledge_gap",
    "performance_degradation",
    "capability_gap",
})

# Signal types that are task-specific (logged but not filed)
TASK_TYPES = frozenset({
    "bad_llm_output",
    "task_timeout",
})


@dataclass
class AgentSignal:
    """A signal emitted by an agent when it detects an issue."""
    signal_type: str        # One of SYSTEMIC_TYPES or TASK_TYPES
    severity: str           # "low" | "medium" | "high" | "critical"
    source_agent: str       # "coder" | "tester" | "researcher" | "dependency_skill" etc.
    title: str              # Short description — becomes GitHub issue title
    description: str        # Detailed description — becomes issue body
    context: Dict[str, Any] = field(default_factory=dict)  # task_id, traceback, files, etc.
    suggested_fix: str = ""     # Agent's own suggestion for how to fix
    task_id: str = ""           # Current task (for correlation)
    timestamp: float = field(default_factory=time.time)

    def is_systemic(self) -> bool:
        """True if this signal represents a systemic issue (not task-specific)."""
        return self.signal_type in SYSTEMIC_TYPES

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for JSON storage or event emission."""
        return {
            "signal_type": self.signal_type,
            "severity": self.severity,
            "source_agent": self.source_agent,
            "title": self.title,
            "description": self.description,
            "context": self.context,
            "suggested_fix": self.suggested_fix,
            "task_id": self.task_id,
            "timestamp": self.timestamp,
        }
