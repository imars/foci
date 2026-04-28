# src/agents/learner.py
"""LearnerAgent — extracts domain knowledge and trains transformer models.

Learning pathways:
1. Symbolic: research report → LLM extraction → config/knowledge/*.yaml
2. Neural: signal/research → LLM-designed TransformerSpec → pipeline builds & trains
3. Combined: neural first, then symbolic rules documenting how to use the model

ARC puzzle solving lives in src/agents/arc_learner.py (ARCLearner subclass).

Closes the knowledge loop: signal → research → extract rules/train model →
next pipeline run benefits from new capabilities.
"""
import json
import re
from typing import Dict, Any, Optional, List

from src.runtime import knowledge as _knowledge
from src.runtime.knowledge import (
    validate_domain_schema, write_domain, list_existing_keywords,
    promote_draft,
)
from src.transformers.registry import get_model_registry
from src.transformers.model_handle import ModelHandle
from src.transformers.base import TransformerSpec

# ---------------------------------------------------------------------------
# LLM prompts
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


_TRIAGE_SYSTEM = """\
You are a learning opportunity classifier for the Foci AI system.
Given a description of a problem or knowledge gap, classify it into ONE category:

- "symbolic": The problem is about code generation rules, API patterns, constraints,
  or best practices that can be expressed as text rules. Examples: "always import X
  before Y", "use library Z for PDF generation", "avoid deprecated API W".

- "neural": The problem involves pattern recognition, classification, or detection
  in structured data where examples exist but rules are hard to articulate.
  Examples: "detect recursion in grid data", "classify puzzle types", "predict
  which test patterns will fail". Requires at least 3 concrete training examples.

- "combined": The problem needs BOTH a trained model AND text rules. This is common
  for new capabilities: the model does detection/classification, the rules teach
  agents how to invoke and interpret the model. Most new pattern-recognition
  capabilities should be "combined".

- "skip": The signal doesn't warrant learning — it's noise, too vague, already
  covered by existing knowledge/models, or a one-off issue.

Consider:
- Does the problem involve classifying, detecting, or predicting something in
  structured numeric/grid/visual data? → neural or combined
- Are there at least 3 concrete examples available? No examples → symbolic only
- Is this about code patterns or API usage? → symbolic
- Is this a new capability that agents need to learn to use? → combined

Output ONLY a JSON object:
{"triage": "symbolic|neural|combined|skip", "reason": "brief explanation"}"""


_SPEC_DESIGN_SYSTEM = """\
You are a transformer model architect for the Foci AI system.
Given a problem description, design a TransformerSpec that defines a small,
targeted transformer model to solve it.

Output ONLY valid JSON matching this schema:
{
  "name": "kebab-case-name",
  "purpose": "what this model detects/classifies",
  "domain": "arc|performance|code-quality|...",
  "input_dim": <int>,
  "d_model": 64|128|256,
  "nhead": 2|4|8,
  "num_layers": 1|2|3,
  "num_classes": 1|<N>,
  "task_type": "binary_classification|multi_class|regression",
  "framework": "pytorch|keras|tensorflow",
  "capabilities": ["capability_1", "capability_2"],
  "tags": ["tag1", "tag2"],
  "data_source": {
    "type": "github_fetch|signal_history|inline",
    "params": {}
  },
  "training_config": {
    "epochs": 100,
    "batch_size": 2,
    "learning_rate": 0.001,
    "validation_split": 0.2,
    "early_stopping_patience": 10
  }
}

Design principles:
- Keep models SMALL: d_model <= 256, num_layers <= 3. These are targeted detectors.
- input_dim = total size of flattened input features. For grid pairs: input + output flattened.
- For binary detection tasks: num_classes=1, task_type=binary_classification.
- Default to PyTorch unless the user or context specifies Keras/TF.
- data_source.type:
  - "github_fetch": for ARC puzzles or datasets hosted on GitHub
  - "signal_history": for learning from system signals/metrics
  - "inline": for small datasets provided in the research"""


_FAILURE_ANALYSIS_SYSTEM = """\
You are analyzing failures from a learning task. Given a set of failed cases — each
with the rule/strategy that was attempted and the predicted vs expected outputs —
extract strategy improvements.

Output ONLY valid JSON:
{
  "patterns": ["pattern1", "pattern2"],
  "new_rules": ["Rule 1.", "Rule 2."],
  "categories": {"category_name": ["case_id_1", "case_id_2"]}
}

- patterns: common failure patterns you observe across the failures
- new_rules: actionable strategy hints for the solver (imperative sentences)
- categories: group failed cases by failure type (e.g. "color_mapping", "spatial_transform")"""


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
    """Extracts domain knowledge and orchestrates transformer training."""

    def __init__(self, llm, signal_bus=None):
        self.llm = llm
        self.signal_bus = signal_bus
        self._model_cache: Dict[str, ModelHandle] = {}

    # --- Main entry points ---

    def learn(self, query: str, research_report: Dict[str, Any],
              gap_context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Main entry point: triage → symbolic, neural, combined, or skip.

        Returns:
            For symbolic: the domain dict
            For neural/combined: dict with spec + pipeline_query for dispatch
            For skip: None
        """
        # Assemble research findings
        findings_text = self._assemble_findings(research_report)

        # Gap context from knowledge_gap signals
        gap_issues = []
        if gap_context:
            gap_issues = gap_context.get("issues", [])
            if gap_context.get("user_query"):
                query = gap_context["user_query"]

        # Triage: decide learning pathway
        triage_result = self.triage(query, findings_text, gap_issues)
        pathway = triage_result.get("triage", "symbolic")
        print(f"🧠 [Learner] Triage: {pathway} — {triage_result.get('reason', '')}")

        if pathway == "skip":
            return None
        elif pathway == "symbolic":
            return self._learn_symbolic(query, findings_text, gap_issues)
        elif pathway == "neural":
            return self.learn_neural(query, findings_text, gap_issues)
        elif pathway == "combined":
            # Neural first, then symbolic
            neural_result = self.learn_neural(query, findings_text, gap_issues)
            if neural_result:
                # Also generate symbolic rules about how to use the model
                model_usage_query = (
                    f"Using the trained {neural_result['spec']['name']} model "
                    f"for {neural_result['spec']['purpose']} in {neural_result['spec']['domain']} domain"
                )
                symbolic_result = self._learn_symbolic(
                    model_usage_query, findings_text, gap_issues)
                neural_result["symbolic_rules"] = symbolic_result
            return neural_result
        else:
            print(f"⚠️ [Learner] Unknown triage result: {pathway}, falling back to symbolic")
            return self._learn_symbolic(query, findings_text, gap_issues)

    def triage(self, query: str, findings: str = "",
               gap_issues: List[str] = None) -> Dict[str, str]:
        """Classify a learning opportunity as symbolic/neural/combined/skip."""
        context_parts = [f"Problem/query: {query}"]
        if findings:
            context_parts.append(f"Research findings:\n{findings[:2000]}")
        if gap_issues:
            context_parts.append(f"Gap issues: {', '.join(gap_issues[:5])}")

        # Check existing models to avoid duplicates
        registry = get_model_registry()
        existing = registry.list_models()
        if existing:
            context_parts.append(
                f"Existing models: {', '.join(m['name'] for m in existing)}")

        user_msg = "\n\n".join(context_parts)

        try:
            response = self.llm.invoke(f"{_TRIAGE_SYSTEM}\n\n{user_msg}")
            return self._parse_json(response.content.strip()) or {"triage": "symbolic"}
        except Exception as e:
            print(f"⚠️ [Learner] Triage LLM failed: {e}, defaulting to symbolic")
            return {"triage": "symbolic", "reason": f"LLM error: {e}"}

    def learn_neural(self, query: str, findings: str = "",
                     gap_issues: List[str] = None) -> Optional[Dict[str, Any]]:
        """Design a transformer spec and compose a pipeline query.

        Returns dict with 'spec', 'pipeline_query', and 'mode' for runtime dispatch.
        The actual pipeline run is triggered by runtime_wrapper.
        """
        # Design the spec via LLM
        spec_dict = self._design_spec(query, findings, gap_issues)
        if spec_dict is None:
            print("⚠️ [Learner] Spec design failed")
            return None

        # Validate
        spec = TransformerSpec.from_dict(spec_dict)
        errors = spec.validate()
        if errors:
            print(f"⚠️ [Learner] Spec validation failed: {errors}")
            return None

        # Compose pipeline query
        pipeline_query = (
            f"Build a {spec.name} transformer that {spec.purpose}. "
            f"Extend BaseDetector from src/transformers/base.py using the "
            f"{spec.framework} backend. "
            f"Input dimension: {spec.input_dim}, d_model: {spec.d_model}, "
            f"nhead: {spec.nhead}, num_layers: {spec.num_layers}. "
            f"Task type: {spec.task_type}. "
        )

        if spec.data_source:
            ds = spec.data_source
            if ds.get("type") == "github_fetch":
                pipeline_query += (
                    f"Fetch training data from GitHub: {ds.get('params', {})}. ")
            elif ds.get("type") == "signal_history":
                pipeline_query += "Collect training data from system signal history. "
            elif ds.get("type") == "inline":
                pipeline_query += "Training data is provided inline in the spec. "

        pipeline_query += (
            f"Train for {spec.training_config.get('epochs', 100) if spec.training_config else 100} epochs. "
            f"Save the trained model to models/{spec.name}.pth. "
            f"Print ACCURACY and MODEL_SAVED markers for validation."
        )

        print(f"✅ [Learner] Designed spec: {spec.name} ({spec.framework}, "
              f"input_dim={spec.input_dim}, d_model={spec.d_model})")

        return {
            "mode": "neural",
            "spec": spec.to_dict(),
            "pipeline_query": pipeline_query,
        }

    # --- Model broker ---

    def get_model(self, domain: Optional[str] = None,
                  capability: Optional[str] = None,
                  name: Optional[str] = None) -> Optional[ModelHandle]:
        """Get a trained model handle. Loads lazily, caches.

        Args:
            domain: Filter by domain (e.g. "arc")
            capability: Filter by capability (e.g. "recursion_detection")
            name: Get by exact name

        Returns:
            ModelHandle or None if not found.
        """
        registry = get_model_registry()

        if name:
            entry = registry.get(name)
            if not entry:
                return None
            cache_key = name
        else:
            models = registry.list_models(
                domain=domain, capability=capability, status="promoted")
            if not models:
                return None
            entry = models[0]  # first match
            cache_key = entry["name"]

        if cache_key not in self._model_cache:
            self._model_cache[cache_key] = ModelHandle(entry)

        return self._model_cache[cache_key]

    def list_models(self, domain: Optional[str] = None,
                    status: Optional[str] = None) -> List[dict]:
        """List models from the registry."""
        return get_model_registry().list_models(domain=domain, status=status)

    def promote_model(self, name: str) -> bool:
        """Promote a validated model to production."""
        return get_model_registry().promote(name)

    # --- Internal: symbolic path (existing) ---

    def _learn_symbolic(self, query: str, findings: str,
                        gap_issues: List[str]) -> Optional[Dict[str, Any]]:
        """Original symbolic learning: research → LLM extraction → YAML."""
        candidate = self._extract_rules(query, findings, gap_issues)
        if candidate is None:
            print("⚠️ [Learner] Rule extraction failed — no valid JSON from LLM")
            return None

        candidate = self._check_collisions(candidate)

        errors = validate_domain_schema(candidate)
        if errors:
            print(f"⚠️ [Learner] Schema validation failed: {errors}")
            return None

        try:
            path = write_domain(candidate, draft=True)
            print(f"✅ [Learner] Wrote draft domain '{candidate['name']}' → {path}")
            return candidate
        except (ValueError, OSError) as e:
            print(f"⚠️ [Learner] Write failed: {e}")
            return None

    # --- Internal: neural spec design ---

    def _design_spec(self, query: str, findings: str,
                     gap_issues: List[str] = None) -> Optional[Dict[str, Any]]:
        """LLM call: design a TransformerSpec from problem description."""
        parts = [f"Problem: {query}"]
        if findings:
            parts.append(f"Research:\n{findings[:3000]}")
        if gap_issues:
            parts.append(f"Known issues: {', '.join(gap_issues[:5])}")

        user_msg = "\n\n".join(parts)

        try:
            response = self.llm.invoke(f"{_SPEC_DESIGN_SYSTEM}\n\n{user_msg}")
            return self._parse_json(response.content.strip())
        except Exception as e:
            print(f"⚠️ [Learner] Spec design LLM failed: {e}")
            return None

    # --- Internal: helpers ---

    def _assemble_findings(self, research_report: Dict[str, Any]) -> str:
        """Assemble research findings into text."""
        parts = []
        if research_report.get("key_findings"):
            parts.append("Key findings:\n" + "\n".join(
                f"- {f}" for f in research_report["key_findings"]))
        if research_report.get("recommendations"):
            parts.append("Recommendations:\n" + "\n".join(
                f"- {r}" for r in research_report["recommendations"]))
        if research_report.get("summary"):
            parts.append(f"Summary: {research_report['summary']}")
        return "\n\n".join(parts)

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
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        match = re.search(r'\{.*"(?:name|triage)"\s*:', cleaned, re.DOTALL)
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
        """Check keyword overlap with existing domains."""
        existing = list_existing_keywords()
        candidate_kws = set(candidate.get("detect_keywords", []))

        for domain_name, domain_kws in existing.items():
            overlap = candidate_kws & set(domain_kws)
            if overlap:
                overlap_pct = len(overlap) / max(len(candidate_kws), 1)
                if overlap_pct > 0.5:
                    print(f"⚠️ [Learner] High keyword overlap ({overlap_pct:.0%}) with "
                          f"existing domain '{domain_name}': {overlap}")
                    candidate["detect_keywords"] = [
                        k for k in candidate["detect_keywords"] if k not in overlap
                    ]
                    print(f"  → Removed overlapping keywords. Remaining: {candidate['detect_keywords']}")
                elif overlap:
                    print(f"ℹ️ [Learner] Minor keyword overlap with '{domain_name}': {overlap}")

        return candidate

    def promote(self, domain_name: str) -> bool:
        """Promote a draft YAML domain to production."""
        try:
            promote_draft(domain_name)
            return True
        except (FileNotFoundError, OSError) as e:
            print(f"⚠️ [Learner] Promote failed: {e}")
            return False

    # --- Knowledge gap detection ---

    def detect_knowledge_gaps(self, failure_summary: str, *,
                              domain: str) -> Optional[Dict[str, Any]]:
        """Analyse a batch of failures via LLM, append new rules to a domain YAML.

        Args:
            failure_summary: LLM-readable description of failed cases. Caller
                formats this — different task types describe failures differently
                (ARC: puzzle_id + rule + grids; code-gen: query + error trace; etc.).
            domain: name of the domain YAML in config/knowledge/<domain>.yaml.

        Returns the parsed analysis dict {patterns, new_rules, categories} or
        None if the LLM call failed or produced no usable JSON.
        """
        try:
            response = self.llm.invoke(
                f"{_FAILURE_ANALYSIS_SYSTEM}\n\n{failure_summary}")
            analysis = self._parse_json(response.content.strip())
        except Exception as e:
            print(f"⚠️ [Learner] Failure analysis LLM failed: {e}")
            return None

        if not analysis:
            return None

        added = self._append_rules_to_domain(domain, analysis.get("new_rules", []))
        if added > 0:
            print(f"✅ [Learner] Added {added} new strategy rules to {domain}.yaml")

        patterns = analysis.get("patterns", [])
        if patterns:
            print(f"📊 [Learner] Failure patterns: {', '.join(patterns[:5])}")

        categories = analysis.get("categories", {})
        if categories:
            for cat, ids in categories.items():
                print(f"  {cat}: {len(ids)} cases")

        return analysis

    def _append_rules_to_domain(self, domain: str,
                                new_rules: List[str]) -> int:
        """Append rules to config/knowledge/<domain>.yaml, dedup against existing.

        Returns the number of rules actually added.
        """
        if not new_rules:
            return 0
        import yaml
        path = _knowledge._KNOWLEDGE_DIR / f"{domain}.yaml"
        try:
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        except (FileNotFoundError, OSError):
            data = {"name": domain, "detect_keywords": [],
                    "coder_rules": [], "tester_checks": []}

        existing = set(data.get("coder_rules", []))
        added = 0
        for rule in new_rules:
            if rule not in existing:
                data.setdefault("coder_rules", []).append(rule)
                added += 1

        if added > 0:
            with open(path, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        return added

    def emit_knowledge_gap_signal(self, *, title: str, description: str,
                                  context: Dict[str, Any],
                                  suggested_fix: str,
                                  severity: str = "medium",
                                  source_agent: str = "learner") -> None:
        """Emit a knowledge_gap signal on the signal bus, if one is attached."""
        if not self.signal_bus:
            return
        try:
            from src.types.signals import AgentSignal
            signal = AgentSignal(
                signal_type="knowledge_gap",
                severity=severity,
                source_agent=source_agent,
                title=title,
                description=description,
                context=context,
                suggested_fix=suggested_fix,
            )
            self.signal_bus.emit(signal)
        except Exception as e:
            print(f"⚠️ [Learner] Signal emission failed: {e}")

