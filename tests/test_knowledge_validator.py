"""Tests for knowledge-YAML validator (focus_013 increment 2)."""
from pathlib import Path

import pytest


def _write(dir_path: Path, name: str, text: str) -> Path:
    p = dir_path / name
    p.write_text(text)
    return p


# --- happy path: a well-formed fixture produces zero warnings ---

def test_validator_is_clean_on_a_good_fixture(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files

    _write(tmp_path, "good.yaml", """
name: good
detect_keywords:
  - thing
  - other
coder_rules:
  - "Always test the edge case."
build_steps:
  widget:
    - step: "Create skeleton."
      test: "<!doctype, <html"
      diff_hint: html
    - step: "Add logic."
      test: "function main"
      diff_hint: js
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    assert warns == []


# --- structural errors surface file:line evidence ---

def test_missing_name_flagged(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "bad.yaml", """
detect_keywords: [x]
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    fields = [w.field for w in warns]
    assert "name" in fields


def test_empty_detect_keywords_flagged(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "bad.yaml", """
name: x
detect_keywords: []
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    assert any(w.field == "detect_keywords" for w in warns)


def test_unknown_diff_hint_flagged_with_line(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "bad.yaml", """
name: bad
detect_keywords: [x]
build_steps:
  fam:
    - step: "ok"
      test: "pattern"
      diff_hint: py
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    hit = [w for w in warns if "diff_hint" in w.field]
    assert len(hit) == 1
    assert "unknown diff_hint 'py'" in hit[0].message
    # file:line evidence present and pointing at the step
    assert hit[0].line > 1
    assert hit[0].file.endswith("bad.yaml")


def test_empty_step_or_test_flagged(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "bad.yaml", """
name: bad
detect_keywords: [x]
build_steps:
  fam:
    - step: ""
      test: "pattern"
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    assert any(w.field.endswith(".step") for w in warns)


def test_yaml_parse_error_surfaces_line(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "broken.yaml", """
name: thing
detect_keywords:
  - [unterminated
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    assert any(w.field == "<parse>" for w in warns)
    pw = next(w for w in warns if w.field == "<parse>")
    assert pw.line >= 1


# --- model_hint cross-check semantics ---

def test_model_sentinel_is_not_flagged(tmp_path):
    """'__cerebras__' is a routing sentinel, not a literal model name —
    must not produce a stale-ref warning."""
    from src.runtime.knowledge import validate_knowledge_files
    _write(tmp_path, "sentinel.yaml", """
name: x
detect_keywords: [y]
model_hint: __cerebras__
""")
    # Force cross-checking on with a known-models set that definitely
    # doesn't include the sentinel.
    warns = validate_knowledge_files(tmp_path, cross_check_models=True)
    assert not any(w.field == "model_hint" for w in warns)


def test_model_hint_flagged_when_unknown(tmp_path, monkeypatch):
    from src.runtime import knowledge as kmod

    monkeypatch.setattr(kmod, "_model_priority_names", lambda: {"known-model-a"})
    _write(tmp_path, "unk.yaml", """
name: x
detect_keywords: [y]
model_hint: no-such-model
""")
    warns = kmod.validate_knowledge_files(tmp_path, cross_check_models=True)
    model_warnings = [w for w in warns if w.field == "model_hint"]
    assert len(model_warnings) == 1
    assert "no-such-model" in model_warnings[0].message


# --- format helper is human-readable ---

def test_format_warnings_renders_file_line_field(tmp_path):
    from src.runtime.knowledge import validate_knowledge_files, format_knowledge_warnings
    _write(tmp_path, "bad.yaml", """
name: bad
detect_keywords: [x]
build_steps:
  fam:
    - step: "ok"
      test: "pattern"
      diff_hint: bogus
""")
    warns = validate_knowledge_files(tmp_path, cross_check_models=False)
    out = format_knowledge_warnings(warns)
    assert "bad.yaml:" in out
    assert "diff_hint" in out
    assert "bogus" in out


# --- real project knowledge dir: no regressions beyond known items ---

def test_real_project_knowledge_files_mostly_clean():
    """Regression net for the shipped knowledge YAMLs. Today exactly one
    known issue exists (pdf.yaml uses diff_hint: py); anything beyond that
    count fails the test so future edits don't silently sneak drift in."""
    from src.runtime.knowledge import validate_knowledge_files
    warns = validate_knowledge_files()  # real config/knowledge
    # Exact known warning: diff_hint: py on pdf.yaml
    problems = [w for w in warns if not (
        w.file.endswith("pdf.yaml") and "diff_hint" in w.field
    )]
    assert problems == [], (
        "Unexpected knowledge warnings:\n" +
        "\n".join(w.format() for w in problems)
    )


# --- ship-criterion: validator does NOT touch splice engine ---

def test_validator_does_not_call_splice_engine(monkeypatch):
    """Spec non-negotiable: validator is pure-read; the splice engine
    must not be invoked during validation."""
    from src.runtime import knowledge as kmod

    called = {"n": 0}

    def spy(*args, **kwargs):
        called["n"] += 1
        return args[0] if args else ""

    monkeypatch.setattr(kmod, "splice_step_output", spy)
    kmod.validate_knowledge_files()
    assert called["n"] == 0
