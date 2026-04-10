# src/runtime/signal_bus.py
"""SignalBus — collects AgentSignals and dispatches them to handlers.

Default handlers:
1. GitHub issue filer — files systemic signals as GitHub issues (with dedup)
2. Event bridge — emits PipelineEvents for SSE visibility in the web UI
"""
import json
import threading
import time
from typing import Callable, List, Optional

from src.types.signals import AgentSignal


class SignalBus:
    """Thread-safe signal collection and dispatch."""

    def __init__(self):
        self._signals: List[AgentSignal] = []
        self._handlers: List[Callable[[AgentSignal], None]] = []
        self._lock = threading.Lock()
        print("📡 [SignalBus] Initialized")

    def emit(self, signal: AgentSignal) -> None:
        """Record a signal and notify all registered handlers."""
        with self._lock:
            self._signals.append(signal)
        label = "🔴" if signal.severity == "critical" else "🟡" if signal.severity == "high" else "🟢"
        print(f"{label} [SignalBus] {signal.source_agent} → {signal.signal_type}: {signal.title}")
        for handler in self._handlers:
            try:
                handler(signal)
            except Exception as e:
                print(f"⚠️ [SignalBus] Handler error: {e}")

    def on_signal(self, handler: Callable[[AgentSignal], None]) -> None:
        """Register a handler to be called for every signal."""
        self._handlers.append(handler)

    def get_signals(self, since: float = 0, severity: Optional[str] = None,
                    systemic_only: bool = False) -> List[AgentSignal]:
        """Query signals with optional filters."""
        with self._lock:
            signals = list(self._signals)
        if since > 0:
            signals = [s for s in signals if s.timestamp >= since]
        if severity:
            signals = [s for s in signals if s.severity == severity]
        if systemic_only:
            signals = [s for s in signals if s.is_systemic()]
        return signals

    def count_unresolved(self) -> int:
        """Count systemic signals (for Loki proactivity suggestions)."""
        with self._lock:
            return sum(1 for s in self._signals if s.is_systemic())

    def to_dict_list(self, since: float = 0, limit: int = 100,
                     severity: Optional[str] = None,
                     systemic_only: bool = False) -> list:
        """Serialize signals to dicts for API responses."""
        signals = self.get_signals(since=since, severity=severity,
                                   systemic_only=systemic_only)
        return [
            {
                "signal_type": s.signal_type,
                "severity": s.severity,
                "source_agent": s.source_agent,
                "title": s.title,
                "description": s.description[:200],
                "suggested_fix": s.suggested_fix[:200] if s.suggested_fix else "",
                "task_id": s.task_id,
                "timestamp": s.timestamp,
                "systemic": s.is_systemic(),
            }
            for s in signals[-limit:]
        ]

    def get_summary(self) -> dict:
        """Return counts by type and severity for dashboard display."""
        from collections import Counter
        with self._lock:
            signals = list(self._signals)
        return {
            "total": len(signals),
            "systemic": sum(1 for s in signals if s.is_systemic()),
            "by_severity": dict(Counter(s.severity for s in signals)),
            "by_type": dict(Counter(s.signal_type for s in signals)),
            "by_agent": dict(Counter(s.source_agent for s in signals)),
        }

    def clear(self) -> None:
        """Reset signals (e.g., after triage cycle)."""
        with self._lock:
            self._signals.clear()


def create_github_issue_handler() -> Callable[[AgentSignal], None]:
    """Create a handler that files systemic signals as GitHub issues.
    Includes dedup: searches for existing open issues with the same title."""

    def handler(signal: AgentSignal) -> None:
        if not signal.is_systemic():
            return  # Skip task-specific signals

        try:
            from src.skills.github_skill import get_github_skill
            gh = get_github_skill()
            if not gh._gh_available:
                print("⚠️ [SignalBus] GitHub handler: gh CLI not available, skipping issue creation")
                return

            # Dedup: check for existing open issue with same title
            existing = gh.search_issues(signal.title, limit=5)
            for issue in existing:
                if issue.get("title") == signal.title and issue.get("state") == "OPEN":
                    print(f"⚠️ [SignalBus] Duplicate issue skipped: #{issue['number']} '{signal.title}'")
                    # Add a comment instead
                    gh.add_comment(issue["number"],
                                   f"**Signal repeated** by `{signal.source_agent}` "
                                   f"(severity: {signal.severity}, task: {signal.task_id or 'N/A'})")
                    return

            # File new issue
            labels = ["agent-detected", signal.signal_type, signal.severity]
            body = _format_issue_body(signal)
            result = gh.create_issue(title=signal.title, body=body, labels=labels)
            if result.get("ok"):
                print(f"📋 [SignalBus] Filed issue #{result.get('number')}: {signal.title}")
            else:
                print(f"⚠️ [SignalBus] Issue creation failed: {result.get('error')}")
        except Exception as e:
            print(f"⚠️ [SignalBus] GitHub handler error: {e}")

    return handler


def _format_issue_body(signal: AgentSignal) -> str:
    """Format an AgentSignal as a GitHub issue body."""
    context_json = json.dumps(signal.context, indent=2, default=str) if signal.context else "N/A"
    fix_section = signal.suggested_fix or "No suggestion provided."
    return f"""## Agent Signal: {signal.signal_type}

**Source:** `{signal.source_agent}`
**Severity:** {signal.severity}
**Task:** {signal.task_id or 'N/A'}
**Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(signal.timestamp))}

### Description
{signal.description}

### Context
```json
{context_json}
```

### Suggested Fix
{fix_section}

---
*Auto-filed by Foci agent self-policing system*
"""


# Module-level singleton
_signal_bus_instance: Optional[SignalBus] = None


def get_signal_bus() -> SignalBus:
    global _signal_bus_instance
    if _signal_bus_instance is None:
        _signal_bus_instance = SignalBus()
    return _signal_bus_instance
