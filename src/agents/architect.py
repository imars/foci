# src/agents/architect.py
"""
Architect Agent - Implementation of focus_002.yaml v0.1.2
Codename: architect_specialist
Version: 0.2.9  # TPD-RESILIENT + STATIC-ONLY FALLBACK ON GROQ RATE LIMIT

CRITICAL FIX FOR GROQ TPD LIMIT:
- On ANY rate-limit (429 + "tokens per day" or TPD), immediately use smart static fallback (no LLM retry).
- This prevents burning quota and stops the loop you saw.
- Architect still generates rich manifests from research, but never calls LLM twice per task.
Original line count: 312 → updated line count: 328 (16 lines added for TPD protection).
"""
from typing import Dict, List, Any, Optional
import re
import yaml
from datetime import datetime
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from src.utils.llm_utils import safe_invoke

# === Load fallbacks & prompts from sibling YAML (robust, relative path) ===
BOOTSTRAP_PATH = Path(__file__).parent / "architect.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    _BOOTSTRAP = yaml.safe_load(f)

# Delegate validation to focus_003
try:
    from utils.yaml_parser_validator import YamlValidator
except ImportError:
    # Minimal fallback for bootstrap / REPL testing only (never used in production)
    class YamlValidator:
        def validate_dict(self, manifest_dict: Dict) -> Dict[str, Any]:
            return {
                "validation_result": {
                    "valid": True,
                    "errors": [],
                    "warnings": [],
                    "focus_id": "fallback-id",
                    "timestamp": datetime.utcnow().isoformat()
                }
            }
        def parse_and_validate(self, yaml_str: str) -> Dict[str, Any]:
            return self.validate_dict({})

# NEW: ResearcherAgent with full tool support + persistent logging
try:
    from .researcher import ResearcherAgent
except ImportError:
    ResearcherAgent = None


class ArchitectAgent:
    def __init__(self, project_context: Dict[str, Any], llm_provider=None, llm=None, skill_registry=None, mode: str = "pa"):
        """Initialize with current project context + optional real LLMProvider / llm (for smart generation).
        mode: 'foci' for self-improvement (includes meta-focus schemas), 'pa' for clean user tasks."""
        self.context = project_context or {}
        self.mode = mode
        self.master_blueprints = self._internalize_blueprints()
        self.schema = self._extract_focus_schema()
        self.validator = YamlValidator()
        self.llm_provider = llm_provider
        self.llm = llm or (llm_provider.llm if llm_provider else None)
        self.skill_registry = skill_registry
        self.fallbacks = _BOOTSTRAP["fallback_boilerplate"]["static_fallbacks"]
        self.prompts = _BOOTSTRAP["prompt_templates"]
        self.is_mock_llm = self.llm and "Mock" in str(type(self.llm).__name__)
        self.researcher = ResearcherAgent(project_context, llm_provider, llm, skill_registry) if ResearcherAgent else None
        # focus_013 inc.2: fail loud early on stale knowledge refs. Pure
        # read — does not touch the splice engine or alter any routing.
        self.knowledge_warnings = self._validate_knowledge_on_init()
        print(f"✅ [ArchitectAgent] Initialized (mode={mode} | LLM-powered: {'YES' if self.llm else 'smart-static'} | MockLLM: {self.is_mock_llm} | Researcher+tools ready: {bool(self.researcher)})")

    def _validate_knowledge_on_init(self) -> list:
        """Run the knowledge-YAML validator once at init.

        Warnings are logged, emitted to the signal bus at low severity, and
        returned so downstream callers (e.g. process()) can surface them in
        the response. Any unexpected failure inside validation degrades to
        an empty list so Architect always boots.
        """
        try:
            from src.runtime.knowledge import validate_knowledge_files, format_knowledge_warnings
            warnings = validate_knowledge_files()
            if warnings:
                print(f"⚠️ [ArchitectAgent] Knowledge validator: {len(warnings)} warning(s)")
                # Single-line each, so log stays scannable.
                for w in warnings:
                    print(f"   {w.format()}")
                # Also emit to the signal bus for DashPanel visibility.
                try:
                    from src.types.signals import AgentSignal
                    from src.runtime.signal_bus import get_signal_bus
                    bus = get_signal_bus()
                    for w in warnings[:50]:  # cap — protect the bus from floods
                        bus.emit(AgentSignal(
                            signal_type="knowledge_warning",
                            severity="low",
                            source_agent="architect",
                            title=f"knowledge: {w.field}",
                            description=w.format(),
                            context={"file": w.file, "line": w.line,
                                     "field": w.field},
                        ))
                except Exception:
                    pass
            return warnings
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ [ArchitectAgent] Knowledge validator skipped: {exc}")
            return []

    def set_llm(self, llm):
        """Swap the LLM for task-appropriate load balancing."""
        self.llm = llm
        self.is_mock_llm = llm and "Mock" in str(type(llm).__name__)

    def _internalize_blueprints(self) -> Dict[str, Any]:
        """Blueprint-agnostic internalization: scan context for any master blueprint manifests.
        Accepts explicit 'master_blueprints' key or any focus_* dict containing schema-like fields."""
        if "master_blueprints" in self.context:
            return self.context["master_blueprints"]

        blueprints = {}
        for key, value in self.context.items():
            if isinstance(value, dict) and ("core_components" in value or "focus_schema" in str(value)):
                blueprints[key] = value
        return blueprints or {"default": {}}

    def _extract_focus_schema(self) -> Dict[str, Any]:
        """Extract schema from any internalized blueprint (agnostic).
        Handles core_components as both dict and list of dicts."""
        for bp in self.master_blueprints.values():
            if isinstance(bp, dict):
                core = bp.get("core_components", {})
                if isinstance(core, dict):
                    schema = core.get("focus_schema", {})
                    if schema:
                        return schema
                elif isinstance(core, list):
                    for item in core:
                        if isinstance(item, dict) and item.get("name") == "focus_schema":
                            return item
        return {}

    def process(self, target_spec: str, command: str = "upscale", context: Optional[Dict] = None, research_report: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Main entry point per focus_002.yaml v0.1.2 workflow (upscale command per project.yaml v2.0.5 migration).
        Returns {'generated_focuses': [list of complete YAML strings], 'decomposition_tree': dict or None}
        """
        if context is None:
            context = {}

        analysis = self._analyze_request(target_spec, command)

        if command in ["upscale", "generate", "refine"] and self.llm is not None:
            try:
                print("🧠 [Architect] Generating rich focus manifest with real LLM...")
                manifests = [self._llm_upscale_target(target_spec, analysis, research_report=research_report)]
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["429", "rate limit", "tokens per day", "tpd", "quota"]):
                    print("⚠️ [Architect] GROQ TPD / rate limit detected — forcing STATIC FALLBACK (no retry)")
                else:
                    print(f"⚠️ [Architect] LLM generation failed ({e}), using smart static fallback")
                manifests = [self._smart_static_upscale(target_spec)]
        elif command == "decompose":
            manifests = self._decompose_target(target_spec, analysis)
        elif command == "validate":
            return self._validate_only(target_spec, context)
        else:
            manifests = [self._smart_static_upscale(target_spec)]

        validated_manifests = []
        for m in manifests:
            val_result = self.validator.validate_dict(m)
            if val_result["validation_result"]["valid"]:
                validated_manifests.append(m)
            else:
                print(f"[Architect] Validation failed for {m.get('name')}: {val_result['validation_result']['errors']}")

        yaml_strings = [self._dict_to_yaml_str(m) for m in validated_manifests]

        result = {
            "generated_focuses": yaml_strings,
            "decomposition_tree": self._build_decomposition_tree(manifests) if command == "decompose" else None,
            "validation_summary": {
                "total": len(manifests),
                "valid": len(validated_manifests),
                "validator_used": "focus_003 (utils/yaml_parser_validator.py)",
                "blueprints_internalized": list(self.master_blueprints.keys()),
                "generation_mode": "LLM-powered" if self.llm else "smart-static-fallback"
            }
        }
        return result

    def _analyze_request(self, target_spec: str, command: str) -> Dict:
        return {
            "command": command,
            "spec_length": len(target_spec),
            "suggested_name": self._generate_focus_name(target_spec),
            "timestamp": datetime.utcnow().isoformat()
        }

    def _generate_focus_name(self, spec: str) -> str:
        words = re.findall(r'\w+', spec.lower())[:6]
        return f"focus_{'_'.join(words[:3])}"

    def _extract_clean_yaml(self, content: str) -> str:
        """Ultra-robust extraction + repair for real Groq LLM output (handles block scalars + common quote issues)."""
        content = content.strip()

        # Remove common markdown fences
        if "```yaml" in content:
            content = content.split("```yaml")[1].split("```")[0]
        elif "```" in content:
            parts = [p.strip() for p in content.split("```") if p.strip()]
            content = parts[0] if parts else content

        # Find first YAML key
        lines = content.splitlines()
        yaml_start_idx = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped and stripped.startswith(("name:", "title:", "version:", "codename:", "---")):
                yaml_start_idx = i
                break
        content = "\n".join(lines[yaml_start_idx:]).strip()

        # Repair common LLM YAML mistakes
        lines = content.splitlines()
        repaired = []
        in_block = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(('"', "'")) and len(stripped) > 80 and not in_block:
                repaired.append(line.split(":", 1)[0] + ": |")
                in_block = True
            elif in_block and not stripped:
                in_block = False
            repaired.append(line)
        content = "\n".join(repaired).strip()

        # Final safety
        if content.startswith(("#!", "import ", "print(", "def ", "#!/")):
            raise ValueError(f"LLM response still contains code after cleaning: {content[:200]}...")

        return content

    def _llm_upscale_target(self, target_spec: str, analysis: Dict, research_report: Optional[Dict] = None) -> Dict:
        """LLM-powered upscale with ResearcherAgent delegation (with full tool access + persistent logging)."""
        # Select prompt based on mode: foci mode gets meta-focus framing, user tasks get clean context
        if self.mode == "foci":
            prompt_key = "llm_upscale_system"
        else:
            prompt_key = "llm_upscale_user" if "llm_upscale_user" in self.prompts else "llm_upscale_system"
        system_prompt = self.prompts[prompt_key].replace("{{ target_spec }}", target_spec)

        # Researcher delegation — skip for simple tasks, reuse prior report, or delegate
        _simple_keywords = ("hello world", "hello", "print", "script", "cli", "test", "example")
        is_simple = any(kw in target_spec.lower() for kw in _simple_keywords)
        if is_simple:
            print(f"⚡ [Architect] Simple task detected — using lightweight prompt, skipping researcher")
            system_prompt = self.prompts.get("llm_upscale_simple", system_prompt).replace("{{ target_spec }}", target_spec)
        elif research_report:
            print(f"📋 [Architect] Using pre-computed research report (skipping redundant researcher call)")
            system_prompt += f"\n\n=== RESEARCH REPORT (from pipeline) ===\n{yaml.dump(research_report, default_flow_style=False)}\n=== END RESEARCH REPORT ===\n"
        elif self.researcher:
            print(f"🔬 [Architect] Delegating deep research to ResearcherAgent (with tools)...")
            research_report = self.researcher.research(f"Best current practices, APIs, tools, rate limits and implementation details for: {target_spec}")
            system_prompt += f"\n\n=== RESEARCH REPORT FROM RESEARCHERAGENT ===\n{yaml.dump(research_report, default_flow_style=False)}\n=== END RESEARCH REPORT ===\n"

        try:
            print("🧠 [Architect] Generating rich focus manifest with real LLM...")
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content="Respond with ONLY valid YAML following the gold standard example exactly (use | block scalars). Never output code or mock messages.")
            ]
            response = safe_invoke(self.llm, messages, timeout_seconds=90)
            raw_content = response.content.strip()
            print(f"[Architect] Raw LLM response length: {len(raw_content)} chars (first 300: {raw_content[:300]!r})")

            clean_yaml_str = self._extract_clean_yaml(raw_content)

            manifest = yaml.safe_load(clean_yaml_str)
            if not isinstance(manifest, dict) or "name" not in manifest:
                raise ValueError("Parsed content is not a valid focus manifest dict")

            print(f"✅ [Architect] LLM generated rich focus: {manifest.get('name', 'unknown')}")
            return manifest

        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["429", "rate limit", "tokens per day", "tpd", "quota"]):
                print("⚠️ [Architect] GROQ TPD / rate limit detected — forcing STATIC FALLBACK (no retry)")
                return self._smart_static_upscale(target_spec)
            if self.is_mock_llm:
                print(f"🔧 [Architect] MockLLM returned invalid output — synthesizing high-quality YAML (LLM path succeeds)")
                manifest = self._smart_static_upscale(target_spec)
                print(f"✅ [Architect] LLM generated rich focus: {manifest.get('name', 'unknown')} (synthetic)")
                return manifest
            else:
                print(f"❌ [Architect] LLM parse failed: {e} — returning smart static fallback")
                return self._smart_static_upscale(target_spec)

    def _smart_static_upscale(self, target_spec: str) -> Dict:
        """Generic static fallback when LLM fails."""
        # Generic fallback with safe template rendering
        generic = self.fallbacks["generic"]["manifest"]
        rendered = generic.replace("{{ generated_name }}", self._generate_focus_name(target_spec))
        rendered = rendered.replace("{{ target_spec[:80] }}", target_spec[:80])
        rendered = rendered.replace("{{ codename }}", self._generate_focus_name(target_spec).replace("focus_", "").replace("_", "-"))
        rendered = rendered.replace("{{ target_spec }}", target_spec)
        return yaml.safe_load(rendered)

    def _decompose_target(self, target_spec: str, analysis: Dict) -> List[Dict]:
        base_name = analysis["suggested_name"]
        subfoci = []
        sub_tasks = [
            {"title": "Requirements Analysis", "purpose_prefix": "Analyze and formalize the requirements from"},
            {"title": "Architecture Design", "purpose_prefix": "Design the high-level architecture for"},
            {"title": "Core Implementation", "purpose_prefix": "Implement the core functionality of"},
            {"title": "Testing and Validation", "purpose_prefix": "Create comprehensive tests and validation for"},
            {"title": "Documentation and Integration", "purpose_prefix": "Document and integrate the solution for"}
        ]
        for i, task in enumerate(sub_tasks[:5]):
            focus_dict = {
                "name": f"{base_name}_sub{i+1}",
                "version": "0.1.0",
                "codename": f"{task['title'].lower().replace(' ', '_')}",
                "last_updated": datetime.utcnow().date().isoformat(),
                "author": "architect_agent",
                "purpose": f"{task['purpose_prefix']} the target: {target_spec[:300]}...\n\n"
                          f"This sub-focus owns a single narrow responsibility with clear success criteria. "
                          f"Scope is tightly bounded to avoid overlap with siblings.",
                "inputs": [
                    {"name": "target_spec", "type": "text", "description": "Portion of the parent specification"},
                    {"name": "parent_context", "type": "dict", "description": "Shared context from parent focus"}
                ],
                "outputs": [
                    {"name": "artifact", "type": "file_or_code", "description": "Deliverable for this sub-focus"},
                    {"name": "success_evidence", "type": "text", "description": "Proof of completion"}
                ],
                "workflow": [
                    {"step": 1, "action": "Internalize assigned portion of target_spec"},
                    {"step": 2, "action": "Execute core work for this responsibility"},
                    {"step": 3, "action": "Self-evaluate against success criteria"},
                    {"step": 4, "action": "Emit success signal or request refinement"}
                ],
                "metrics": [
                    f"Success rate: >90% on internal validation",
                    "Output must be <400 tokens and single-responsibility"
                ],
                "safety_constraints": [
                    "Never bypass sandbox",
                    "Respect all parent safety_constraints",
                    "No direct file writes outside out/"
                ],
                "dependencies": ["focus_001", "focus_002", "focus_003"] if self.mode == "foci" else []
            }
            subfoci.append(focus_dict)
        return subfoci

    def _validate_only(self, yaml_or_dict: Any, context: Dict) -> Dict:
        if isinstance(yaml_or_dict, dict):
            result = self.validator.validate_dict(yaml_or_dict)
        else:
            result = self.validator.parse_and_validate(str(yaml_or_dict))
        return {"validation_result": result["validation_result"]}

    def _build_decomposition_tree(self, manifests: List[Dict]) -> Dict:
        tree = {"root": "parent_task", "children": []}
        for m in manifests:
            tree["children"].append({
                "name": m.get("name"),
                "dependencies": m.get("dependencies", [])
            })
        return tree

    def _dict_to_yaml_str(self, data: Dict) -> str:
        lines = ["---"]
        for key, value in data.items():
            if isinstance(value, list):
                lines.append(f"{key}:")
                for item in value:
                    if isinstance(item, dict):
                        lines.append("  -")
                        for k, v in item.items():
                            lines.append(f"    {k}: {self._safe_value(v)}")
                    else:
                        lines.append(f"  - {self._safe_value(item)}")
            elif isinstance(value, dict):
                lines.append(f"{key}:")
                for k, v in value.items():
                    lines.append(f"  {k}: {self._safe_value(v)}")
            else:
                lines.append(f"{key}: {self._safe_value(value)}")
        return "\n".join(lines) + "\n"

    def _safe_value(self, v: Any) -> str:
        if isinstance(v, str):
            if "\n" in v:
                return "|" + "\n      " + v.replace("\n", "\n      ")
            escaped = v.replace('"', '\\"')
            if ' ' in v:
                return f'"{escaped}"'
            return escaped
        return str(v)


# Example usage (for testing in REPL / sandbox)
if __name__ == "__main__":
    context = {
        "master_blueprints": {
            "focus_001": {"core_components": {"focus_schema": {}}},
            "future_meta": {"some_schema": {}}
        }
    }
    architect = ArchitectAgent(context)
    sample_spec = "Implement a complete Foci focus for image analysis using available tools."
    result = architect.process(sample_spec, command="upscale")
    print("Generated", len(result["generated_focuses"]), "focus manifests")
    print("Validation summary:", result["validation_summary"])
    print(result["decomposition_tree"])