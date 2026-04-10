# src/reflection/journal.py
"""Reflection Journal — append-only log of pipeline outcomes for cross-session pattern detection."""
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


JOURNAL_FILENAME = "reflection_journal.json"
MAX_ENTRIES = 500


@dataclass
class JournalEntry:
    """Compact summary of a single pipeline run outcome."""
    timestamp: float
    task_id: str
    task_slug: str
    user_query: str           # first 120 chars
    output_type: str          # file extension: ".pdf", ".py", ".html", ""
    success: bool
    failure_category: str     # "none", "tester_loop", "timeout", "exception"
    model: str
    tester_iterations: int
    cycles: int
    duration_s: float
    signals: List[str] = field(default_factory=list)  # signal_type strings

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_output_type(result: Dict[str, Any]) -> str:
    """Derive file extension from target_filename or output_file."""
    for key in ("target_filename", "output_file"):
        val = result.get(key, "")
        if val:
            _, ext = os.path.splitext(val)
            if ext:
                return ext.lower()
    return ""


def _classify_failure(result: Dict[str, Any]) -> str:
    """Categorize why a task failed using a simple heuristic cascade."""
    if result.get("success", False):
        return "none"
    if result.get("tester_attempts", 0) >= 3:
        return "tester_loop"
    signals = result.get("agent_signals", [])
    for s in signals:
        st = s.get("signal_type", "") if isinstance(s, dict) else getattr(s, "signal_type", "")
        if st == "task_timeout":
            return "timeout"
    return "exception"


def append_entry(result: Dict[str, Any], duration_s: float) -> JournalEntry:
    """Build a JournalEntry from a pipeline result dict and append to journal."""
    signals_raw = result.get("agent_signals", [])
    signal_types = []
    for s in signals_raw:
        if isinstance(s, dict):
            signal_types.append(s.get("signal_type", "unknown"))
        else:
            signal_types.append(getattr(s, "signal_type", "unknown"))

    llm_stats = result.get("llm_stats", {})
    entry = JournalEntry(
        timestamp=time.time(),
        task_id=result.get("task_id", ""),
        task_slug=result.get("task_slug", ""),
        user_query=result.get("user_query", "")[:120],
        output_type=_extract_output_type(result),
        success=result.get("success", False),
        failure_category=_classify_failure(result),
        model=llm_stats.get("model", result.get("current_model", "") or ""),
        tester_iterations=result.get("tester_attempts", 0),
        cycles=result.get("cycles", 0),
        duration_s=round(duration_s, 1),
        signals=signal_types,
    )

    from src.skills.file_skill import get_file_skill
    from src.config.slate import slate_data_dir
    fs = get_file_skill()
    data_dir = str(slate_data_dir())
    journal = fs.read_json(JOURNAL_FILENAME, data_dir)
    if not isinstance(journal, dict) or "entries" not in journal:
        journal = {"entries": []}
    journal["entries"].append(entry.to_dict())
    journal["entries"] = journal["entries"][-MAX_ENTRIES:]
    fs.write_json(JOURNAL_FILENAME, journal, data_dir)
    print(f"📓 [Reflection] Journal entry: {entry.task_slug or entry.task_id[:8]} "
          f"{'✓' if entry.success else '✗'} ({entry.output_type or 'no ext'})")
    return entry


def read_entries(max_age_days: int = 7) -> List[Dict[str, Any]]:
    """Read journal entries from the last N days."""
    from src.skills.file_skill import get_file_skill
    from src.config.slate import slate_data_dir
    fs = get_file_skill()
    data_dir = str(slate_data_dir())
    journal = fs.read_json(JOURNAL_FILENAME, data_dir)
    if not isinstance(journal, dict):
        return []
    cutoff = time.time() - (max_age_days * 86400)
    return [e for e in journal.get("entries", []) if e.get("timestamp", 0) >= cutoff]
