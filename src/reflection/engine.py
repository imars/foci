# src/reflection/engine.py
"""Reflection Engine — heuristic pattern detection over the reflection journal.

Runs pure Python heuristics (no LLM calls) to detect recurring failures,
excessive effort, repeated signals, and model-specific issues across sessions.
"""
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

from src.reflection.journal import read_entries


@dataclass
class Reflection:
    """A cross-session observation with an actionable suggestion."""
    category: str       # "recurring_failure", "high_effort", "repeated_signal", "model_issue"
    evidence: str       # human-readable summary of what was detected
    suggestion: str     # actionable recommendation
    created_at: float = field(default_factory=time.time)
    ttl_days: int = 7

    def is_expired(self) -> bool:
        return time.time() > self.created_at + (self.ttl_days * 86400)

    def format_for_context(self) -> str:
        return f"[{self.category}] {self.evidence} — Suggestion: {self.suggestion}"


def analyze(max_age_days: int = 7) -> List[Reflection]:
    """Run all heuristic detectors over recent journal entries."""
    entries = read_entries(max_age_days=max_age_days)
    if not entries:
        return []

    reflections: List[Reflection] = []
    reflections.extend(_detect_recurring_output_type_failures(entries))
    reflections.extend(_detect_high_effort_tasks(entries))
    reflections.extend(_detect_repeated_signals(entries))
    reflections.extend(_detect_model_failures(entries))
    reflections.extend(_detect_learner_opportunities(entries))
    reflections.extend(_detect_transformer_opportunities(entries))
    return reflections


def format_reflections(reflections: List[Reflection]) -> str:
    """Format active (non-expired) reflections as a text block for Loki context."""
    active = [r for r in reflections if not r.is_expired()]
    if not active:
        return ""
    lines = ["Active reflections (cross-session pattern observations):"]
    for r in active:
        lines.append(f"  - {r.format_for_context()}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Heuristic 1: 3+ failures on same output type in window
# ---------------------------------------------------------------------------

_EXTENSION_SUGGESTIONS = {
    ".pdf": "Consider using a dedicated PDF library (WeasyPrint, ReportLab) or pre-validated templates instead of generating from scratch each time.",
    ".xlsx": "Consider using openpyxl with pre-built templates rather than generating complex spreadsheets from scratch.",
    ".png": "For complex image generation, consider using established libraries (Pillow, matplotlib) with tested patterns.",
    ".svg": "SVG generation may benefit from template-based approaches or dedicated libraries like svgwrite.",
    ".html": "Consider using a template engine (Jinja2) with validated base templates to reduce rendering failures.",
}


def _detect_recurring_output_type_failures(entries: List[Dict]) -> List[Reflection]:
    by_ext: Dict[str, List[Dict]] = defaultdict(list)
    for e in entries:
        ext = e.get("output_type", "")
        if ext and not e.get("success", True):
            by_ext[ext].append(e)

    results = []
    for ext, failures in by_ext.items():
        if len(failures) >= 3:
            queries = [f.get("user_query", "")[:60] for f in failures[-3:]]
            suggestion = _EXTENSION_SUGGESTIONS.get(
                ext,
                f"Review the common failure mode for {ext} generation and consider alternative approaches or pre-validated patterns.",
            )
            results.append(Reflection(
                category="recurring_failure",
                evidence=(f"{len(failures)} failed attempts to produce {ext} files in the last 7 days. "
                          f"Recent: {'; '.join(q for q in queries if q)}"),
                suggestion=suggestion,
            ))
    return results


# ---------------------------------------------------------------------------
# Heuristic 2: Avg tester iterations > 3 for a task class
# ---------------------------------------------------------------------------

def _detect_high_effort_tasks(entries: List[Dict]) -> List[Reflection]:
    by_ext: Dict[str, List[int]] = defaultdict(list)
    for e in entries:
        ext = e.get("output_type", "") or "general"
        iters = e.get("tester_iterations", 0)
        if iters > 0:
            by_ext[ext].append(iters)

    results = []
    for ext, iterations in by_ext.items():
        if len(iterations) >= 3:
            avg = sum(iterations) / len(iterations)
            if avg > 3.0:
                results.append(Reflection(
                    category="high_effort",
                    evidence=(f"{ext} tasks average {avg:.1f} tester iterations "
                              f"over {len(iterations)} runs (threshold: 3.0)."),
                    suggestion=(f"Tasks producing {ext} files consistently require many fix cycles. "
                                f"Consider adding task-specific knowledge rules, better initial prompts, "
                                f"or architectural constraints to reduce iteration count."),
                ))
    return results


# ---------------------------------------------------------------------------
# Heuristic 3: Same systemic signal type 3+ times
# ---------------------------------------------------------------------------

_SYSTEMIC_SIGNAL_TYPES = {"knowledge_gap", "capability_gap", "missing_dependency", "systemic_gap"}

_SIGNAL_SUGGESTIONS = {
    "knowledge_gap": "The system repeatedly lacks knowledge in a domain area. Consider adding a config/knowledge YAML with domain-specific rules.",
    "capability_gap": "A capability limitation has been hit multiple times. Consider adding a specialized skill or tool.",
    "missing_dependency": "A dependency is repeatedly missing. Consider adding it to the project setup or documenting the requirement.",
    "systemic_gap": "A systemic gap is recurring. Review the pipeline configuration for this class of tasks.",
}


def _detect_repeated_signals(entries: List[Dict]) -> List[Reflection]:
    signal_counts: Dict[str, int] = defaultdict(int)
    for e in entries:
        for sig in e.get("signals", []):
            if sig in _SYSTEMIC_SIGNAL_TYPES:
                signal_counts[sig] += 1

    results = []
    for sig_type, count in signal_counts.items():
        if count >= 3:
            suggestion = _SIGNAL_SUGGESTIONS.get(sig_type, f"The '{sig_type}' signal is recurring — investigate the root cause.")
            results.append(Reflection(
                category="repeated_signal",
                evidence=f"Signal '{sig_type}' emitted {count} times across recent pipeline runs.",
                suggestion=suggestion,
            ))
    return results


# ---------------------------------------------------------------------------
# Heuristic 4: Model-specific failure rate
# ---------------------------------------------------------------------------

def _detect_model_failures(entries: List[Dict]) -> List[Reflection]:
    by_model: Dict[str, Dict[str, int]] = defaultdict(lambda: {"success": 0, "failure": 0})
    for e in entries:
        model = e.get("model", "") or "unknown"
        if model == "unknown":
            continue
        if e.get("success", False):
            by_model[model]["success"] += 1
        else:
            by_model[model]["failure"] += 1

    results = []
    for model, counts in by_model.items():
        total = counts["success"] + counts["failure"]
        if total >= 5 and counts["failure"] / total > 0.6:
            results.append(Reflection(
                category="model_issue",
                evidence=(f"Model '{model}' has failed {counts['failure']}/{total} tasks "
                          f"({counts['failure']/total:.0%} failure rate)."),
                suggestion=(f"Consider switching away from '{model}' for these task types, "
                            f"or investigate if the model is suitable for the required output complexity."),
            ))
    return results


# ---------------------------------------------------------------------------
# Heuristic 5: Learner opportunities — knowledge gaps clustering
# ---------------------------------------------------------------------------

def _detect_learner_opportunities(entries: List[Dict]) -> List[Reflection]:
    """When 2+ knowledge_gap signals cluster around the same output_type,
    recommend dispatching the learner agent."""
    gap_by_type: Dict[str, int] = defaultdict(int)
    gap_queries: Dict[str, List[str]] = defaultdict(list)
    for e in entries:
        signals = e.get("signals", [])
        if "knowledge_gap" in signals:
            ext = e.get("output_type", "") or "general"
            gap_by_type[ext] += 1
            query = e.get("user_query", "")
            if query:
                gap_queries[ext].append(query[:60])

    results = []
    for ext, count in gap_by_type.items():
        if count >= 2:
            queries = gap_queries.get(ext, [])[-3:]
            results.append(Reflection(
                category="learner_opportunity",
                evidence=(f"{count} knowledge_gap signals for {ext} tasks. "
                          f"Recent queries: {'; '.join(queries)}"),
                suggestion=(f"Dispatch the learner agent to research {ext} domain patterns "
                            f"and write coder rules + tester checks. "
                            f'Use: {{"agent": "learner", "task": "{ext} best practices"}}'),
            ))
    return results


# ---------------------------------------------------------------------------
# Heuristic 6: Transformer opportunities — pattern recognition needs
# ---------------------------------------------------------------------------

def _detect_transformer_opportunities(entries: List[Dict]) -> List[Reflection]:
    """When capability_gap or knowledge_gap signals cluster around tasks
    involving pattern recognition, classification, or detection, suggest
    training a transformer model via the learner's neural mode."""
    _PATTERN_KEYWORDS = {"pattern", "detect", "classify", "recognize", "predict",
                         "grid", "puzzle", "arc", "transform", "symmetry",
                         "recursion", "tiling", "structure"}

    gap_count = 0
    pattern_queries: List[str] = []

    for e in entries:
        signals = e.get("signals", [])
        has_gap = any(s in signals for s in ("knowledge_gap", "capability_gap"))
        if not has_gap:
            continue

        query = (e.get("user_query", "") or "").lower()
        if any(kw in query for kw in _PATTERN_KEYWORDS):
            gap_count += 1
            pattern_queries.append(query[:60])

    results = []
    if gap_count >= 2:
        queries = pattern_queries[-3:]
        results.append(Reflection(
            category="transformer_opportunity",
            evidence=(f"{gap_count} gap signals related to pattern recognition tasks. "
                      f"Recent: {'; '.join(queries)}"),
            suggestion=(f"Dispatch the learner in neural mode to train a transformer "
                        f"for this pattern recognition domain. "
                        f'Use: {{"agent": "learner", "task": "pattern detection", "mode": "combined"}}'),
        ))
    return results
