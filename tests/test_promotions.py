"""Tests for src/learner/promotions.py (M2 of self_improvement_loop.md).

Scope: verify the promotion mechanism lands a candidate's rule into
coder_promotions.yaml, renders it into the coder's system prompt, and
writes a provenance record. We do NOT test the LLM's behaviour — only
that the rule survives into the prompt text.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.learner.promotions import (
    CANDIDATES,
    promote,
    load_promotions,
    render_invariants_block,
)


# ---------------------------------------------------------------------------
# Candidate registry sanity
# ---------------------------------------------------------------------------

def test_output_file_exists_candidate_registered():
    assert "output-file-exists" in CANDIDATES
    c = CANDIDATES["output-file-exists"]
    assert c.kind == "coder_negative_example"
    # Exact wording from miner report 2026-04-20-01-34.md is load-bearing —
    # the PR description quotes this verbatim.
    assert "named output file" in c.rule
    assert "display-tex.html" in c.rule
    assert "MUST emit that exact filename" in c.rule
    assert "tester cannot infer" in c.rule
    # Provenance must be complete — the record is how we answer
    # "was this rule effective?" later.
    assert c.source_report.endswith("2026-04-20-01-34.md")
    assert len(c.source_sessions) == 4
    assert c.observed_count == 4


# ---------------------------------------------------------------------------
# YAML write / load round-trip
# ---------------------------------------------------------------------------

def test_promote_writes_yaml_entry(tmp_path: Path):
    yml = tmp_path / "coder_promotions.yaml"
    prov = tmp_path / "promotions"
    result = promote(
        "output-file-exists",
        promotions_path=yml,
        provenance_dir=prov,
        baseline_metric={"sessions_total": 10, "sessions_with_regression": 3},
    )
    assert result.already_present is False
    assert result.invariants_after == 1

    data = yaml.safe_load(yml.read_text(encoding="utf-8"))
    invs = data["invariants"]
    assert len(invs) == 1
    entry = invs[0]
    assert entry["id"] == "output-file-exists"
    assert entry["kind"] == "coder_negative_example"
    assert "display-tex.html" in entry["rule"]
    assert entry["source_report"].endswith("2026-04-20-01-34.md")
    assert entry["observed_count"] == 4


def test_promote_is_idempotent(tmp_path: Path):
    yml = tmp_path / "coder_promotions.yaml"
    prov = tmp_path / "promotions"
    promote("output-file-exists", promotions_path=yml, provenance_dir=prov)
    r2 = promote("output-file-exists", promotions_path=yml, provenance_dir=prov)
    assert r2.already_present is True
    data = yaml.safe_load(yml.read_text(encoding="utf-8"))
    assert len(data["invariants"]) == 1  # no dup


def test_promote_unknown_candidate_raises(tmp_path: Path):
    with pytest.raises(KeyError):
        promote(
            "made-up-id",
            promotions_path=tmp_path / "x.yaml",
            provenance_dir=tmp_path / "p",
        )


def test_promote_writes_provenance_record(tmp_path: Path):
    yml = tmp_path / "coder_promotions.yaml"
    prov = tmp_path / "promotions"
    baseline = {"window": "7d", "sessions_total": 18, "sessions_with_regression": 4, "regression_rate": 0.2222}
    result = promote(
        "output-file-exists",
        promotions_path=yml,
        provenance_dir=prov,
        baseline_metric=baseline,
        pr_link="https://github.com/example/foci/pull/999",
    )
    assert result.provenance_path is not None
    body = result.provenance_path.read_text(encoding="utf-8")
    assert "output-file-exists" in body
    assert "display-tex.html" in body
    assert "2026-04-20-01-34.md" in body
    # PR link recorded so reviewers can cross-link.
    assert "pull/999" in body
    # Baseline metric captured so M3+ can compare.
    assert "sessions_total" in body
    assert "0.2222" in body


def test_promote_dry_run_does_not_write(tmp_path: Path):
    yml = tmp_path / "coder_promotions.yaml"
    prov = tmp_path / "promotions"
    promote(
        "output-file-exists",
        promotions_path=yml,
        provenance_dir=prov,
        dry_run=True,
    )
    assert not yml.exists()
    assert not prov.exists() or not any(prov.iterdir())


# ---------------------------------------------------------------------------
# Rendering — the one thing that MUST reach the coder prompt
# ---------------------------------------------------------------------------

def test_render_invariants_block_empty():
    assert render_invariants_block([]) == ""


def test_render_invariants_block_flattens_multiline_rule():
    block = render_invariants_block([
        {"id": "demo", "rule": "line one\n  line two\nline three"},
    ])
    # Whitespace normalised so the prompt stays compact and single-line
    # per rule — keeps the coder prompt's budget under control.
    assert "[demo]" in block
    assert "line one line two line three" in block
    assert "Invariants (promoted" in block


def test_render_invariants_block_includes_id_tag():
    block = render_invariants_block([
        {"id": "output-file-exists", "rule": "emit exact filename"},
    ])
    assert "[output-file-exists]" in block


# ---------------------------------------------------------------------------
# Integration — the mechanism as wired into the coder
# ---------------------------------------------------------------------------

def test_coder_prompt_resolver_appends_invariants(tmp_path: Path, monkeypatch):
    """The resolver must merge promoted invariants into the coder prompt.

    We swap out the on-disk promotions file with a synthetic one so the
    test is independent of whatever's currently landed in this repo —
    commit-3 provenance is asserted separately in
    tests/test_coder_promotion_rule.py.
    """
    fake_yaml = tmp_path / "coder_promotions.yaml"
    fake_yaml.write_text(
        "invariants:\n"
        "  - id: demo-rule\n"
        "    rule: demo invariant body\n",
        encoding="utf-8",
    )
    import src.agents.coder as coder_mod
    monkeypatch.setattr(coder_mod, "_PROMOTIONS_PATH", fake_yaml)
    merged = coder_mod._resolve_system_prompt(
        "SYSTEM BASE\nrest of prompt\n",
        {"skills": {"eager_load": True}},
    )
    assert "SYSTEM BASE" in merged
    assert "Invariants (promoted" in merged
    assert "[demo-rule]" in merged
    assert "demo invariant body" in merged


def test_coder_prompt_resolver_noop_when_file_missing(tmp_path: Path, monkeypatch):
    import src.agents.coder as coder_mod
    monkeypatch.setattr(coder_mod, "_PROMOTIONS_PATH", tmp_path / "missing.yaml")
    merged = coder_mod._resolve_system_prompt(
        "SYSTEM BASE\n",
        {"skills": {"eager_load": True}},
    )
    assert merged == "SYSTEM BASE\n"


def test_coder_prompt_resolver_noop_when_empty_list(tmp_path: Path, monkeypatch):
    fake_yaml = tmp_path / "coder_promotions.yaml"
    fake_yaml.write_text("invariants: []\n", encoding="utf-8")
    import src.agents.coder as coder_mod
    monkeypatch.setattr(coder_mod, "_PROMOTIONS_PATH", fake_yaml)
    merged = coder_mod._resolve_system_prompt(
        "SYSTEM BASE\n",
        {"skills": {"eager_load": True}},
    )
    assert "Invariants (promoted" not in merged
