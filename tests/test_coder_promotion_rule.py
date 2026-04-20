"""Regression guard for the output-file-exists promotion.

Asserts the rule promoted in M2 (PR #355) survives into the coder's
rendered system prompt. If this breaks, the promotion is not actually
changing coder behaviour and the whole M2 loop is broken.

Companion to tests/test_promotions.py which tests the *mechanism* in
isolation (synthetic YAML). This file tests the *landed state* in the
real repo.
"""
from __future__ import annotations


def test_output_file_exists_rule_in_coder_prompt():
    from src.agents.coder import CODER_SYSTEM_PROMPT
    # Distinguishing phrases from the miner's draft rule — see
    # out/miner/reports/2026-04-20-01-34.md Candidate 1.
    assert "MUST emit that exact filename" in CODER_SYSTEM_PROMPT
    assert "tester cannot infer" in CODER_SYSTEM_PROMPT
    # id tag survives — provenance for reviewers reading the prompt.
    assert "[output-file-exists]" in CODER_SYSTEM_PROMPT
    # Block framing survives — regression if the resolver ever drops it.
    assert "Invariants (promoted" in CODER_SYSTEM_PROMPT


def test_promotions_yaml_declares_output_file_exists_rule():
    """Second half of the guard — the on-disk yaml has the entry. If
    only the prompt test passes, something else is injecting the text;
    if only this passes, the resolver isn't wiring it in."""
    import yaml
    from pathlib import Path
    yml = Path(__file__).resolve().parents[1] / "src" / "agents" / "coder_promotions.yaml"
    data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
    ids = [e.get("id") for e in data.get("invariants") or []]
    assert "output-file-exists" in ids
