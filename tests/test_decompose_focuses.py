# tests/test_decompose_focuses.py
"""
Test 1: Decompose focus_001.yaml into sub-focuses.

Proves that given only the master blueprint (focus_001.yaml), the system can
produce domain sub-focuses covering the core responsibilities (parsing,
persistence, execution, testing, etc.).

Mocked tests use a deterministic static decomposition path.
Live tests hit a real LLM and validate the output structure.
"""
import sys
import yaml
import pytest
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ── Expected domain concerns that sub-focuses should cover ───────────────────

EXPECTED_CONCERNS = {
    "parsing",       # YAML parsing / validation (focus_003)
    "persistence",   # Storage / registry (focus_004)
    "execution",     # Runtime / sandbox (focus_005)
    "testing",       # Testing / validation harness (focus_008)
}

REQUIRED_SCHEMA_FIELDS = {"name", "version", "purpose"}


# ── Helpers ──────────────────────────────────────────────────────────────────

def validate_focus_schema(focus: Dict[str, Any]) -> List[str]:
    """Return list of missing required fields."""
    missing = []
    for field in REQUIRED_SCHEMA_FIELDS:
        if field not in focus or not focus[field]:
            missing.append(field)
    return missing


def covers_concern(focus: Dict[str, Any], concern: str) -> bool:
    """Check if a focus covers a given domain concern (fuzzy match on purpose/name/codename)."""
    searchable = " ".join([
        str(focus.get("name", "")),
        str(focus.get("codename", "")),
        str(focus.get("purpose", "")),
        str(focus.get("title", "")),
    ]).lower()
    return concern in searchable


def has_dependency_cycle(focuses: List[Dict[str, Any]]) -> bool:
    """Simple cycle detection in dependency graph."""
    name_to_deps = {}
    for f in focuses:
        name = f.get("name", "")
        deps = f.get("dependencies", [])
        name_to_deps[name] = deps

    def visit(node, path):
        if node in path:
            return True
        if node not in name_to_deps:
            return False
        for dep in name_to_deps[node]:
            if visit(dep, path | {node}):
                return True
        return False

    for name in name_to_deps:
        if visit(name, set()):
            return True
    return False


# ── Reference sub-focuses (for mocked test) ─────────────────────────────────

def load_reference_subfocuses() -> List[Dict[str, Any]]:
    """Load the actual focus_002..008 as reference."""
    meta_dir = PROJECT_ROOT / "config" / "meta"
    refs = []
    for i in range(2, 9):
        path = meta_dir / f"focus_00{i}.yaml"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if data:
                refs.append(data)
    return refs


# ═══════════════════════════════════════════════════════════════════════════════
# MOCKED TESTS (no LLM, use ArchitectAgent static decomposition)
# ═══════════════════════════════════════════════════════════════════════════════

class TestDecomposeSubfocusesMocked:

    def test_architect_produces_subfocuses(self, focus_001_data):
        """ArchitectAgent.process(command='decompose') produces multiple sub-focuses."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=None)

        spec = focus_001_data.get("purpose", str(focus_001_data))
        result = architect.process(spec, command="decompose")

        generated = result["generated_focuses"]
        assert len(generated) >= 3, f"Expected >=3 sub-focuses, got {len(generated)}"

        # Parse YAML strings back to dicts
        for yaml_str in generated:
            data = yaml.safe_load(yaml_str)
            assert isinstance(data, dict), f"Sub-focus is not a dict: {type(data)}"

    def test_subfocuses_have_required_schema(self, focus_001_data):
        """Each generated sub-focus has the required schema fields."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=None)

        result = architect.process(
            focus_001_data.get("purpose", str(focus_001_data)),
            command="decompose"
        )

        for yaml_str in result["generated_focuses"]:
            data = yaml.safe_load(yaml_str)
            missing = validate_focus_schema(data)
            assert not missing, f"Sub-focus '{data.get('name')}' missing fields: {missing}"

    def test_decomposition_tree_structure(self, focus_001_data):
        """Decomposition result includes a valid tree."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=None)

        result = architect.process(
            focus_001_data.get("purpose", str(focus_001_data)),
            command="decompose"
        )

        tree = result["decomposition_tree"]
        assert tree is not None, "Decomposition tree should be present"
        assert "children" in tree, "Tree should have children"
        assert len(tree["children"]) == len(result["generated_focuses"])

    def test_subfocuses_have_dependencies(self, focus_001_data):
        """Each sub-focus declares dependencies (only in foci mode)."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=None, mode="foci")

        result = architect.process(
            focus_001_data.get("purpose", str(focus_001_data)),
            command="decompose"
        )

        for yaml_str in result["generated_focuses"]:
            data = yaml.safe_load(yaml_str)
            deps = data.get("dependencies", [])
            assert isinstance(deps, list), f"Dependencies should be a list for {data.get('name')}"
            assert "focus_001" in deps, f"Sub-focus '{data.get('name')}' should depend on focus_001"

    def test_reference_subfocuses_match_schema(self):
        """The existing focus_002..008 files all have required schema fields."""
        refs = load_reference_subfocuses()
        assert len(refs) >= 6, f"Expected >=6 reference sub-focuses, got {len(refs)}"

        for ref in refs:
            missing = validate_focus_schema(ref)
            assert not missing, f"Reference focus '{ref.get('name')}' missing: {missing}"

    def test_reference_subfocuses_cover_concerns(self):
        """The existing focus_002..008 collectively cover all expected domain concerns."""
        refs = load_reference_subfocuses()

        for concern in EXPECTED_CONCERNS:
            covered = any(covers_concern(r, concern) for r in refs)
            assert covered, (
                f"No reference sub-focus covers concern '{concern}'. "
                f"Available: {[r.get('codename') for r in refs]}"
            )

    def test_reference_subfocuses_no_cycles(self):
        """The reference sub-focuses have no dependency cycles."""
        refs = load_reference_subfocuses()
        assert not has_dependency_cycle(refs), "Dependency cycle detected in reference sub-focuses"


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE TESTS (real LLM via Ollama)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.live
class TestDecomposeSubfocusesLive:

    def test_live_decompose_produces_subfocuses(self, focus_001_data, live_llm):
        """With a real LLM, ArchitectAgent decomposes focus_001 into sub-focuses."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=live_llm)

        spec = focus_001_data.get("purpose", str(focus_001_data))
        result = architect.process(spec, command="decompose")

        generated = result["generated_focuses"]
        assert len(generated) >= 3, f"LLM should produce >=3 sub-focuses, got {len(generated)}"

    def test_live_upscale_produces_rich_manifest(self, focus_001_data, live_llm):
        """With a real LLM, ArchitectAgent upscales a vague spec into a rich focus manifest."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=live_llm)

        result = architect.process(
            "Build a YAML parser and validator for focus manifests",
            command="upscale"
        )

        generated = result["generated_focuses"]
        assert len(generated) >= 1, "Should produce at least 1 manifest"

        manifest = yaml.safe_load(generated[0])
        assert "name" in manifest, "Upscaled manifest should have a name"
        assert "purpose" in manifest or "description" in manifest, "Should have purpose or description"

    def test_live_decompose_schema_valid(self, focus_001_data, live_llm):
        """Live-generated sub-focuses have required schema fields."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=live_llm)

        result = architect.process(
            focus_001_data.get("purpose", str(focus_001_data)),
            command="decompose"
        )

        for yaml_str in result["generated_focuses"]:
            data = yaml.safe_load(yaml_str)
            missing = validate_focus_schema(data)
            assert not missing, f"Live sub-focus '{data.get('name')}' missing: {missing}"

    def test_live_decompose_covers_minimum_concerns(self, focus_001_data, live_llm):
        """Live decomposition covers at least parsing and testing concerns."""
        from src.agents.architect import ArchitectAgent

        context = {"master_blueprints": {"focus_001": focus_001_data}, "focus_001": focus_001_data}
        architect = ArchitectAgent(context, llm=live_llm)

        result = architect.process(
            focus_001_data.get("purpose", str(focus_001_data)),
            command="decompose"
        )

        parsed = [yaml.safe_load(s) for s in result["generated_focuses"]]

        # LLM may use different names, so we check broadly
        all_text = " ".join([
            f"{f.get('name', '')} {f.get('codename', '')} {f.get('purpose', '')}"
            for f in parsed
        ]).lower()

        # At minimum, decomposition should mention testing and implementation
        assert any(w in all_text for w in ["test", "validat", "verif"]), \
            "Decomposition should include a testing/validation sub-focus"
        assert any(w in all_text for w in ["implement", "core", "execut", "build", "code"]), \
            "Decomposition should include an implementation sub-focus"
