# src/runtime/knowledge.py
"""Domain knowledge loader — scans config/knowledge/*.yaml and returns
rules matching the user's query. Used by coder and tester agents."""
import re
from pathlib import Path
from typing import Optional
import yaml

_KNOWLEDGE_DIR = Path("config/knowledge")
_cache: Optional[list[dict]] = None


def _load_all() -> list[dict]:
    """Load and cache all domain knowledge YAML files."""
    global _cache
    if _cache is not None:
        return _cache
    _cache = []
    if not _KNOWLEDGE_DIR.exists():
        return _cache
    for f in sorted(_KNOWLEDGE_DIR.glob("*.yaml")):
        try:
            with open(f, encoding="utf-8") as fh:
                domain = yaml.safe_load(fh)
            if domain and "detect_keywords" in domain:
                _cache.append(domain)
        except Exception as e:
            print(f"[knowledge] Failed to load {f.name}: {e}")
    return _cache


def match_domains(query: str) -> list[dict]:
    """Return all domains whose detect_keywords match the query."""
    query_lower = query.lower()
    return [d for d in _load_all()
            if any(kw in query_lower for kw in d.get("detect_keywords", []))]


def get_coder_rules(query: str) -> str:
    """Return coder rules for all matching domains, joined as numbered list."""
    rules = []
    for domain in match_domains(query):
        rules.extend(domain.get("coder_rules", []))
    if not rules:
        return ""
    lines = [f"  {i+1}. {r}" for i, r in enumerate(rules)]
    return "DOMAIN-SPECIFIC RULES (from knowledge base):\n" + "\n".join(lines)


def get_tester_checks(query: str) -> list[dict]:
    """Return tester checks for all matching domains."""
    checks = []
    for domain in match_domains(query):
        checks.extend(domain.get("tester_checks", []))
    return checks


def get_build_steps(query: str) -> list[dict]:
    """Return build_steps for matching domains/tasks. Empty list = use one-shot."""
    query_lower = query.lower()
    for domain in match_domains(query):
        steps_by_task = domain.get("build_steps", {})
        for task_key, steps in steps_by_task.items():
            if task_key in query_lower:
                print(f"📋 [Knowledge] Found {len(steps)} build steps for '{task_key}' domain")
                return steps
    return []


def validate_step_test(content: str, test_string: str) -> list[str]:
    """Validate file content against a step's test string.
    Test string is comma-separated list of required patterns/keywords."""
    issues = []
    for pattern in test_string.split(","):
        pattern = pattern.strip()
        if not pattern:
            continue
        if pattern not in content:
            issues.append(f"Missing: {pattern}")
    return issues


def apply_tester_checks(content: str, query: str) -> list[str]:
    """Run knowledge-driven tester checks against file content.
    Returns list of issue strings (empty = all passed)."""
    issues = []
    query_lower = query.lower()
    for check in get_tester_checks(query):
        pattern = check.get("pattern", "")
        error = check.get("error", "Knowledge check failed.")

        # Skip checks that only apply when query has specific keywords
        only_when = check.get("only_when_query_has", [])
        if only_when and not any(kw in query_lower for kw in only_when):
            continue

        found = bool(re.search(pattern, content))

        if check.get("must_not_exist") and found:
            # Check for exclusion pattern (e.g. "OrbitControls.js" is OK)
            exclude = check.get("exclude_pattern")
            if exclude and exclude in content:
                continue
            # Check for "unless_also_has" — if any of these exist, skip the issue
            unless = check.get("unless_also_has", [])
            if unless and any(u in content for u in unless):
                continue
            issues.append(error)

        elif check.get("must_exist") and not found:
            issues.append(error)

    return issues
