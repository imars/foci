# tests/test_learner.py
"""Tests for the LearnerAgent and knowledge write/validate/promote functions."""
import json
import os
import sys
import shutil
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import knowledge as K
from src.agents.learner import LearnerAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_knowledge_dir(tmp_path):
    """Redirect knowledge module to use a temp directory for writes."""
    orig_dir = K._KNOWLEDGE_DIR
    orig_drafts = K._DRAFTS_DIR
    orig_cache = K._cache

    K._KNOWLEDGE_DIR = tmp_path / "knowledge"
    K._DRAFTS_DIR = K._KNOWLEDGE_DIR / "_drafts"
    K._KNOWLEDGE_DIR.mkdir(parents=True)
    K._DRAFTS_DIR.mkdir(parents=True)
    K._cache = None

    yield K._KNOWLEDGE_DIR

    # Restore
    K._KNOWLEDGE_DIR = orig_dir
    K._DRAFTS_DIR = orig_drafts
    K._cache = orig_cache


@pytest.fixture
def valid_domain():
    return {
        "name": "canvas-2d",
        "detect_keywords": ["canvas", "2d game", "html5 canvas"],
        "coder_rules": [
            "Use requestAnimationFrame for the game loop, not setInterval.",
            "Always call ctx.clearRect(0, 0, canvas.width, canvas.height) at the start of each frame.",
            "Set canvas.width and canvas.height in JavaScript, not just CSS, to avoid blurry rendering.",
        ],
        "tester_checks": [
            {
                "pattern": "requestAnimationFrame",
                "must_exist": True,
                "error": "Missing requestAnimationFrame. Use it for the game loop instead of setInterval.",
            },
            {
                "pattern": "setInterval.*draw|setInterval.*render",
                "must_not_exist": True,
                "error": "Do not use setInterval for rendering. Use requestAnimationFrame instead.",
            },
        ],
    }


@pytest.fixture
def mock_research_report():
    return {
        "summary": "Canvas 2D is the standard API for 2D graphics in HTML5.",
        "key_findings": [
            "requestAnimationFrame is preferred over setInterval for smooth animation",
            "Canvas dimensions must be set via JavaScript attributes, not CSS",
            "clearRect must be called each frame to prevent ghosting",
            "ctx.save()/ctx.restore() should bracket complex transformations",
        ],
        "recommendations": [
            "Use requestAnimationFrame for game loops",
            "Set canvas.width/height in JS for proper resolution",
        ],
        "sources": [{"title": "MDN Canvas API", "url": "https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API"}],
    }


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestValidateDomainSchema:

    def test_valid_domain(self, valid_domain):
        errors = K.validate_domain_schema(valid_domain)
        assert errors == []

    def test_missing_name(self, valid_domain):
        del valid_domain["name"]
        errors = K.validate_domain_schema(valid_domain)
        assert any("name" in e for e in errors)

    def test_empty_keywords(self, valid_domain):
        valid_domain["detect_keywords"] = []
        errors = K.validate_domain_schema(valid_domain)
        assert any("detect_keywords" in e for e in errors)

    def test_keywords_not_list(self, valid_domain):
        valid_domain["detect_keywords"] = "canvas"
        errors = K.validate_domain_schema(valid_domain)
        assert any("detect_keywords" in e for e in errors)

    def test_too_many_coder_rules(self, valid_domain):
        valid_domain["coder_rules"] = [f"Rule {i}" for i in range(25)]
        errors = K.validate_domain_schema(valid_domain)
        assert any("exceeds max" in e for e in errors)

    def test_too_many_tester_checks(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"pattern": f"p{i}", "must_exist": True, "error": f"err{i}"}
            for i in range(20)
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("exceeds max" in e for e in errors)

    def test_invalid_regex_in_tester_check(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"pattern": "[invalid(regex", "must_exist": True, "error": "bad regex"}
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("invalid regex" in e for e in errors)

    def test_tester_check_missing_pattern(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"must_exist": True, "error": "no pattern"}
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("pattern" in e for e in errors)

    def test_tester_check_missing_error(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"pattern": "foo", "must_exist": True}
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("error" in e.lower() for e in errors)

    def test_tester_check_both_exist_flags(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"pattern": "foo", "must_exist": True, "must_not_exist": True, "error": "conflict"}
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("both" in e for e in errors)

    def test_tester_check_no_exist_flag(self, valid_domain):
        valid_domain["tester_checks"] = [
            {"pattern": "foo", "error": "no flag"}
        ]
        errors = K.validate_domain_schema(valid_domain)
        assert any("must_exist" in e for e in errors)

    def test_minimal_valid_domain(self):
        """Minimal domain with just name and keywords passes."""
        errors = K.validate_domain_schema({
            "name": "test",
            "detect_keywords": ["test"],
        })
        assert errors == []

    def test_build_steps_validation(self):
        domain = {
            "name": "test",
            "detect_keywords": ["test"],
            "build_steps": {
                "task1": [
                    {"step": "Do something", "test": "check_something"},
                    {"step": "Do more"},  # missing test
                ],
            },
        }
        errors = K.validate_domain_schema(domain)
        assert any("test" in e and "required" in e for e in errors)


# ---------------------------------------------------------------------------
# Write / promote tests
# ---------------------------------------------------------------------------

class TestWriteDomain:

    def test_write_draft(self, tmp_knowledge_dir, valid_domain):
        path = K.write_domain(valid_domain, draft=True)
        assert path.exists()
        assert "_drafts" in str(path)
        loaded = yaml.safe_load(path.read_text())
        assert loaded["name"] == "canvas-2d"

    def test_write_production(self, tmp_knowledge_dir, valid_domain):
        path = K.write_domain(valid_domain, draft=False)
        assert path.exists()
        assert "_drafts" not in str(path)

    def test_write_rejects_invalid(self, tmp_knowledge_dir):
        with pytest.raises(ValueError, match="validation failed"):
            K.write_domain({"name": ""}, draft=True)

    def test_write_invalidates_cache(self, tmp_knowledge_dir, valid_domain):
        K._cache = ["something"]
        K.write_domain(valid_domain, draft=True)
        assert K._cache is None

    def test_draft_not_in_match_domains(self, tmp_knowledge_dir, valid_domain):
        """Drafts should NOT be returned by match_domains."""
        K.write_domain(valid_domain, draft=True)
        K._cache = None  # force reload
        matched = K.match_domains("canvas 2d game")
        assert len(matched) == 0

    def test_production_in_match_domains(self, tmp_knowledge_dir, valid_domain):
        """Production domains should be found by match_domains."""
        K.write_domain(valid_domain, draft=False)
        K._cache = None
        matched = K.match_domains("canvas 2d game")
        assert len(matched) == 1
        assert matched[0]["name"] == "canvas-2d"

    def test_promote_draft(self, tmp_knowledge_dir, valid_domain):
        K.write_domain(valid_domain, draft=True)
        prod_path = K.promote_draft("canvas-2d")
        assert prod_path.exists()
        assert "_drafts" not in str(prod_path)
        # Draft should be gone
        assert not (K._DRAFTS_DIR / "canvas-2d.yaml").exists()

    def test_promote_nonexistent(self, tmp_knowledge_dir):
        with pytest.raises(FileNotFoundError):
            K.promote_draft("nonexistent")

    def test_promote_then_match(self, tmp_knowledge_dir, valid_domain):
        K.write_domain(valid_domain, draft=True)
        K.promote_draft("canvas-2d")
        K._cache = None
        matched = K.match_domains("html5 canvas game")
        assert len(matched) == 1


class TestListExistingKeywords:

    def test_lists_production_domains(self, tmp_knowledge_dir, valid_domain):
        K.write_domain(valid_domain, draft=False)
        K._cache = None
        kws = K.list_existing_keywords()
        assert "canvas-2d" in kws
        assert "canvas" in kws["canvas-2d"]


# ---------------------------------------------------------------------------
# LearnerAgent tests
# ---------------------------------------------------------------------------

class TestLearnerAgent:

    def test_extract_rules_mock_llm(self, tmp_knowledge_dir, mock_research_report):
        """Mock LLM returns parseable JSON → learner writes draft."""
        mock_response = json.dumps({
            "name": "canvas-2d",
            "detect_keywords": ["canvas", "2d game"],
            "coder_rules": [
                "Use requestAnimationFrame for the game loop.",
                "Call clearRect at the start of each frame.",
            ],
            "tester_checks": [
                {"pattern": "requestAnimationFrame", "must_exist": True,
                 "error": "Use requestAnimationFrame for game loop."},
            ],
        })

        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM(mock_response)
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(
            query="canvas 2d game development",
            research_report=mock_research_report,
        )

        assert result is not None
        assert result["name"] == "canvas-2d"
        assert len(result["coder_rules"]) == 2
        assert (K._DRAFTS_DIR / "canvas-2d.yaml").exists()

    def test_extract_rules_bad_json(self, tmp_knowledge_dir, mock_research_report):
        """LLM returns garbage → learner returns None gracefully."""
        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM("This is not JSON at all.")
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(
            query="something",
            research_report=mock_research_report,
        )
        assert result is None

    def test_extract_rules_invalid_schema(self, tmp_knowledge_dir, mock_research_report):
        """LLM returns JSON but missing required fields → learner returns None."""
        mock_response = json.dumps({"name": "", "detect_keywords": []})

        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM(mock_response)
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(query="test", research_report=mock_research_report)
        assert result is None

    def test_collision_detection(self, tmp_knowledge_dir, valid_domain, mock_research_report):
        """When keywords overlap an existing domain, overlapping ones are removed."""
        # Write an existing domain with overlapping keywords
        K.write_domain(valid_domain, draft=False)
        K._cache = None

        # LLM returns domain with overlapping keywords
        mock_response = json.dumps({
            "name": "canvas-games",
            "detect_keywords": ["canvas", "2d game", "sprite"],  # canvas and 2d game overlap
            "coder_rules": ["Rule 1."],
            "tester_checks": [],
        })

        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM(mock_response)
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(query="canvas sprite game", research_report=mock_research_report)
        # Should still succeed but with reduced keywords
        assert result is not None
        # Overlapping keywords should be removed
        assert "canvas" not in result["detect_keywords"]
        assert "2d game" not in result["detect_keywords"]
        assert "sprite" in result["detect_keywords"]

    def test_promote(self, tmp_knowledge_dir):
        """Promote moves draft to production."""
        domain = {
            "name": "test-domain",
            "detect_keywords": ["test"],
            "coder_rules": ["Rule 1."],
        }
        K.write_domain(domain, draft=True)

        learner = LearnerAgent(llm=None)  # no LLM needed for promote
        assert learner.promote("test-domain") is True
        assert not (K._DRAFTS_DIR / "test-domain.yaml").exists()
        assert (K._KNOWLEDGE_DIR / "test-domain.yaml").exists()

    def test_promote_nonexistent(self, tmp_knowledge_dir):
        learner = LearnerAgent(llm=None)
        assert learner.promote("nonexistent") is False

    def test_gap_context_overrides_query(self, tmp_knowledge_dir, mock_research_report):
        """gap_context with user_query should be used as the query."""
        mock_response = json.dumps({
            "name": "svg-charts",
            "detect_keywords": ["svg", "chart"],
            "coder_rules": ["Use SVG viewBox attribute."],
            "tester_checks": [
                {"pattern": "viewBox", "must_exist": True, "error": "Missing viewBox."},
            ],
        })

        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM(mock_response)
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(
            query="generic query",
            research_report=mock_research_report,
            gap_context={
                "user_query": "create an svg bar chart",
                "issues": ["Missing viewBox", "No axis labels"],
            },
        )
        assert result is not None
        assert result["name"] == "svg-charts"

    def test_json_in_markdown_fences(self, tmp_knowledge_dir, mock_research_report):
        """LLM wraps JSON in markdown code fences → still parsed."""
        inner = json.dumps({
            "name": "test-md",
            "detect_keywords": ["test"],
            "coder_rules": ["Rule."],
        })
        mock_response = f"```json\n{inner}\n```"

        from tests.conftest import DecompositionMockLLM
        mock_llm = DecompositionMockLLM(mock_response)
        learner = LearnerAgent(llm=mock_llm)

        result = learner.learn(query="test", research_report=mock_research_report)
        assert result is not None
        assert result["name"] == "test-md"


class TestDetectKnowledgeGaps:
    """detect_knowledge_gaps is the domain-agnostic version of ARC failure analysis."""

    def test_appends_new_rules_to_domain_yaml(self, tmp_knowledge_dir):
        """Given an LLM analysis with new_rules, they're appended to <domain>.yaml."""
        # Seed an existing domain with one rule; the new one should be added next to it.
        seed = {"name": "test-task", "detect_keywords": ["test"],
                "coder_rules": ["Existing rule."], "tester_checks": []}
        (tmp_knowledge_dir / "test-task.yaml").write_text(yaml.dump(seed))

        analysis = json.dumps({
            "patterns": ["off-by-one indexing"],
            "new_rules": ["Always use 0-based indexing.",
                          "Existing rule."],  # duplicate, should not be re-added
            "categories": {"indexing": ["case_a", "case_b"]},
        })
        from tests.conftest import DecompositionMockLLM
        learner = LearnerAgent(llm=DecompositionMockLLM(analysis))

        result = learner.detect_knowledge_gaps(
            "Two cases failed with off-by-one errors.",
            domain="test-task",
        )

        assert result is not None
        assert "off-by-one indexing" in result["patterns"]

        written = yaml.safe_load((tmp_knowledge_dir / "test-task.yaml").read_text())
        assert written["coder_rules"] == [
            "Existing rule.",
            "Always use 0-based indexing.",
        ]

    def test_creates_yaml_if_missing(self, tmp_knowledge_dir):
        """If the target domain YAML doesn't exist, it's created."""
        analysis = json.dumps({
            "patterns": [],
            "new_rules": ["Validate inputs at boundaries."],
            "categories": {},
        })
        from tests.conftest import DecompositionMockLLM
        learner = LearnerAgent(llm=DecompositionMockLLM(analysis))

        learner.detect_knowledge_gaps("a failure summary", domain="brand-new")

        written = yaml.safe_load((tmp_knowledge_dir / "brand-new.yaml").read_text())
        assert written["name"] == "brand-new"
        assert written["coder_rules"] == ["Validate inputs at boundaries."]

    def test_returns_none_on_unparseable_llm_response(self, tmp_knowledge_dir):
        """Garbage from the LLM → returns None, no YAML written."""
        from tests.conftest import DecompositionMockLLM
        learner = LearnerAgent(llm=DecompositionMockLLM("not JSON"))

        result = learner.detect_knowledge_gaps("a failure summary", domain="nope")

        assert result is None
        assert not (tmp_knowledge_dir / "nope.yaml").exists()
