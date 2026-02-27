# yaml_parser_validator.py
"""
Yaml Parser & Validator - Implementation of focus_003.yaml
Codename: yaml_parser_validator
Version: 0.1.0
Author: systems_architect (via team)
Last updated: 2026-02-27

Owns parsing, schema validation, linting of all focus_*.yaml / project.yaml.
Critical foundation for bootstrap, Architect (focus_002), and all self-modification.
Uses PyYAML via safe_load (available in runtime REPL).
"""

import yaml
import hashlib
from datetime import datetime
from typing import Dict, Any, List


class YamlValidator:
    def __init__(self):
        """Load minimal core schema from focus_001 (hard-coded for bootstrap)"""
        self.schema = {
            "required_fields": ["name", "version", "purpose", "inputs", "outputs", "workflow"],
            "purpose_min_length": 150,  # ~3 sentences
            "recommended": ["metrics", "safety_constraints", "dependencies"]
        }

    def parse_and_validate(self, yaml_content: str) -> Dict[str, Any]:
        """
        Full workflow per focus_003.yaml:
          - Load safely with PyYAML
          - Validate against core schema (focus_001)
          - Run custom FociLinter
          - Compute content-addressable focus_id
        """
        result = {
            "parsed_manifest": None,
            "validation_result": {
                "valid": False,
                "errors": [],
                "warnings": [],
                "focus_id": None,
                "timestamp": datetime.utcnow().isoformat()
            }
        }

        try:
            # Step 1: Load YAML safely
            manifest = yaml.safe_load(yaml_content)
            if not isinstance(manifest, dict):
                raise ValueError("Root must be a YAML mapping (dict)")

            result["parsed_manifest"] = manifest

            # Step 2: Schema validation
            schema_result = self._run_schema_validation(manifest)
            result["validation_result"]["errors"].extend(schema_result["errors"])
            result["validation_result"]["warnings"].extend(schema_result["warnings"])

            # Step 3: Custom FociLinter
            linter_result = self._run_foci_linter(manifest)
            result["validation_result"]["errors"].extend(linter_result["errors"])
            result["validation_result"]["warnings"].extend(linter_result["warnings"])

            # Step 4: Content-addressable ID (hash of raw content)
            focus_id = hashlib.sha256(yaml_content.encode("utf-8")).hexdigest()[:16]
            result["validation_result"]["focus_id"] = focus_id

            if not result["validation_result"]["errors"]:
                result["validation_result"]["valid"] = True

        except Exception as e:
            result["validation_result"]["errors"].append(f"Parse/validate error: {str(e)}")

        return result

    def _run_schema_validation(self, manifest: Dict) -> Dict[str, List[str]]:
        """Validate required fields + basic types per focus_001.core_components.focus_schema"""
        errors = []
        warnings = []

        for field in self.schema["required_fields"]:
            if field not in manifest or manifest[field] is None or manifest[field] == "":
                errors.append(f"Missing or empty required field: {field}")

        if "purpose" in manifest:
            purpose = str(manifest["purpose"]).strip()
            if len(purpose) < self.schema["purpose_min_length"]:
                errors.append(f"Purpose too short ({len(purpose)} chars). Must be >= {self.schema['purpose_min_length']} chars (~3+ sentences)")

        for field in ["inputs", "outputs", "workflow"]:
            if field in manifest and not isinstance(manifest[field], list):
                errors.append(f"{field} must be a list of items")

        return {"errors": errors, "warnings": warnings}

    def _run_foci_linter(self, manifest: Dict) -> Dict[str, List[str]]:
        """Custom FociLinter rules (narrow scope, single responsibility, metrics, safety)"""
        errors = []
        warnings = []

        purpose = str(manifest.get("purpose", "")).lower()
        word_count = len(purpose.split())

        if word_count > 800:
            warnings.append("Purpose exceeds recommended <800 token limit – consider decomposition via Architect")

        # Single-responsibility heuristic
        if purpose.count(" and ") > 3 or "also " in purpose or "in addition" in purpose:
            warnings.append("Potential scope creep (multiple responsibilities detected)")

        # Safety guardrail check
        safety = manifest.get("safety_constraints", [])
        if not any("sandbox" in str(s).lower() or "out/" in str(s) for s in safety):
            warnings.append("Missing explicit sandbox/out/ safety constraint")

        # Versioning
        ver = str(manifest.get("version", ""))
        if ver and ver.count(".") < 1:
            warnings.append("Version should follow semantic (major.minor.patch)")

        return {"errors": errors, "warnings": warnings}

    def validate_dict(self, manifest_dict: Dict) -> Dict[str, Any]:
        """Convenience: validate in-memory dict (used by Architect)"""
        yaml_str = self._dict_to_yaml_str(manifest_dict)
        return self.parse_and_validate(yaml_str)

    def _dict_to_yaml_str(self, data: Dict) -> str:
        """Minimal dict→YAML (no external deps beyond stdlib; used internally)"""
        import io
        stream = io.StringIO()
        yaml.dump(data, stream, default_flow_style=False, sort_keys=False)
        return stream.getvalue()


# REPL / test entry point
if __name__ == "__main__":
    validator = YamlValidator()
    test_yaml = """name: test_focus
version: "0.1.0"
purpose: |
  This is a minimal test focus to validate the parser.
  It meets the minimum purpose length with multiple sentences.
  Single narrow responsibility: testing validation.
inputs:
  - name: test_input
    type: string
outputs:
  - name: test_output
    type: string
workflow:
  - step: 1
    action: "Test"
"""
    result = validator.parse_and_validate(test_yaml)
    print("VALID:", result["validation_result"]["valid"])
    print("FOCUS_ID:", result["validation_result"]["focus_id"])
    print("ERRORS:", result["validation_result"]["errors"])
    print("WARNINGS:", result["validation_result"]["warnings"])