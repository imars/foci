# src/agents/learner.py
"""LearnerAgent — extracts domain knowledge from research reports and writes
validated config/knowledge/*.yaml files.

Closes the knowledge loop: signal → research → extract rules → write YAML →
next pipeline run benefits from new domain knowledge.
"""
import json
import re
from typing import Dict, Any, Optional, List

from src.runtime.knowledge import (
    validate_domain_schema, write_domain, list_existing_keywords,
    promote_draft, invalidate_cache,
)

# ---------------------------------------------------------------------------
# LLM prompt for rule extraction
# ---------------------------------------------------------------------------

_EXTRACTION_SYSTEM = """\
You are a domain knowledge extractor for a code generation system called Foci.
Your job: given research findings about a domain, extract structured rules that
help an LLM code generator produce correct output on the first attempt.

Output ONLY valid JSON with this exact schema:
{
  "name": "short-domain-name",
  "detect_keywords": ["keyword1", "keyword2", ...],
  "coder_rules": ["Rule 1.", "Rule 2.", ...],
  "tester_checks": [
    {"pattern": "regex_pattern", "must_exist": true, "error": "Human-readable error message"},
    {"pattern": "bad_pattern", "must_not_exist": true, "error": "Why this is wrong"}
  ]
}

Rules for each field:
- name: lowercase, hyphenated, 2-4 words (e.g. "canvas-2d-games", "data-visualization")
- detect_keywords: 3-8 lowercase strings that would appear in user queries for this domain
- coder_rules: 5-15 precise, actionable rules. Each rule MUST:
  * Be a single imperative sentence
  * Reference specific APIs, libraries, patterns, or constraints
  * Be falsifiable (a tester could check compliance)
  * Start with a verb: "Use...", "Do NOT...", "Always...", "CRITICAL:..."
- tester_checks: 3-10 regex-based validation checks. Each MUST have:
  * "pattern": a valid Python regex (escape special chars properly)
  * Exactly ONE of "must_exist": true OR "must_not_exist": true
  * "error": a clear message explaining what's wrong and how to fix it
  * Optionally "only_when_query_has": ["keyword"] to scope the check

Focus on MISTAKES that LLMs commonly make in this domain. The most valuable rules
prevent known failure modes. Prefer concrete patterns over vague guidelines."""


def _build_extraction_prompt(query: str, research_findings: str,
                             gap_issues: List[str]) -> str:
    """Build the user-message prompt for rule extraction."""
    parts = [f"Domain query: {query}"]

    if research_findings:
        parts.append(f"Research findings:\n{research_findings[:4000]}")

    if gap_issues:
        parts.append("Previous failure issues (from knowledge_gap signals):")
        for issue in gap_issues[:10]:
            parts.append(f"  - {issue}")

    parts.append("\nExtract domain knowledge as JSON:")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# LearnerAgent
# ---------------------------------------------------------------------------

class LearnerAgent:
    """Extracts structured domain knowledge from research reports."""

    def __init__(self, llm, signal_bus=None):
        self.llm = llm
        self.signal_bus = signal_bus

    def learn(self, query: str, research_report: Dict[str, Any],
              gap_context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Main entry point: research report → validated domain YAML dict.

        Returns the domain dict on success, None on failure.
        Writes the domain as a draft to config/knowledge/_drafts/.
        """
        # Assemble research findings
        findings_parts = []
        if research_report.get("key_findings"):
            findings_parts.append("Key findings:\n" + "\n".join(
                f"- {f}" for f in research_report["key_findings"]))
        if research_report.get("recommendations"):
            findings_parts.append("Recommendations:\n" + "\n".join(
                f"- {r}" for r in research_report["recommendations"]))
        if research_report.get("summary"):
            findings_parts.append(f"Summary: {research_report['summary']}")
        findings_text = "\n\n".join(findings_parts)

        # Gap context from knowledge_gap signals
        gap_issues = []
        if gap_context:
            gap_issues = gap_context.get("issues", [])
            if gap_context.get("user_query"):
                query = gap_context["user_query"]  # prefer the original failing query

        # Extract rules via LLM
        candidate = self._extract_rules(query, findings_text, gap_issues)
        if candidate is None:
            print("���️ [Learner] Rule extraction failed — no valid JSON from LLM")
            return None

        # Check for keyword collisions with existing domains
        candidate = self._check_collisions(candidate)

        # Validate schema
        errors = validate_domain_schema(candidate)
        if errors:
            print(f"⚠️ [Learner] Schema validation failed: {errors}")
            return None

        # Write as draft
        try:
            path = write_domain(candidate, draft=True)
            print(f"✅ [Learner] Wrote draft domain '{candidate['name']}' → {path}")
            return candidate
        except (ValueError, OSError) as e:
            print(f"⚠️ [Learner] Write failed: {e}")
            return None

    def _extract_rules(self, query: str, findings: str,
                       gap_issues: List[str]) -> Optional[Dict[str, Any]]:
        """LLM call: extract domain knowledge as JSON."""
        user_msg = _build_extraction_prompt(query, findings, gap_issues)

        try:
            response = self.llm.invoke(
                f"{_EXTRACTION_SYSTEM}\n\n{user_msg}"
            )
            raw = response.content.strip()
        except Exception as e:
            print(f"⚠️ [Learner] LLM invoke failed: {e}")
            return None

        return self._parse_json(raw)

    def _parse_json(self, raw: str) -> Optional[Dict[str, Any]]:
        """Robustly extract JSON from LLM response."""
        # Strip markdown fences
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        # Try direct parse
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON object from mixed text
        match = re.search(r'\{.*"name"\s*:', cleaned, re.DOTALL)
        if match:
            candidate = match.group()
            for end in range(len(candidate), max(len(candidate) - 200, 0), -1):
                try:
                    return json.loads(candidate[:end])
                except json.JSONDecodeError:
                    continue

        print(f"⚠️ [Learner] Could not parse JSON from LLM response ({len(raw)} chars)")
        return None

    def _check_collisions(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """Check keyword overlap with existing domains. Log warnings."""
        existing = list_existing_keywords()
        candidate_kws = set(candidate.get("detect_keywords", []))

        for domain_name, domain_kws in existing.items():
            overlap = candidate_kws & set(domain_kws)
            if overlap:
                overlap_pct = len(overlap) / max(len(candidate_kws), 1)
                if overlap_pct > 0.5:
                    print(f"⚠️ [Learner] High keyword overlap ({overlap_pct:.0%}) with "
                          f"existing domain '{domain_name}': {overlap}")
                    # Remove overlapping keywords to avoid hijacking existing domain
                    candidate["detect_keywords"] = [
                        k for k in candidate["detect_keywords"] if k not in overlap
                    ]
                    print(f"  → Removed overlapping keywords. Remaining: {candidate['detect_keywords']}")
                elif overlap:
                    print(f"ℹ️ [Learner] Minor keyword overlap with '{domain_name}': {overlap}")

        return candidate

    def promote(self, domain_name: str) -> bool:
        """Promote a draft to production. Returns True on success."""
        try:
            promote_draft(domain_name)
            return True
        except (FileNotFoundError, OSError) as e:
            print(f"⚠️ [Learner] Promote failed: {e}")
            return False
