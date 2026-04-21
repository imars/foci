"""Tests for src/learner/eval.py — M3 of self_improvement_loop.md.

Scope:
  * replay-set loading (shape + error cases)
  * metric-delta math (compute_verdict — pure function, no I/O)
  * historical-slice math over a synthetic observation log
  * authority-level gate behaviour
  * one end-to-end integration test against a synthetic log (no network)

No LLM is invoked. No real localhost:7860 is dialled. These tests should
run in <1s and stay deterministic.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from src.learner.eval import (
    AUTHORITY_GATE_ELIGIBLE,
    DEFAULT_REPLAY_SET_DIR,
    EvalVerdict,
    ReplaySet,
    ReplayTask,
    SliceResult,
    compute_verdict,
    evaluate,
    gate_decision,
    historical_slice,
    live_replay_slice,
    load_replay_set,
    render_report,
)


# ---------------------------------------------------------------------------
# Replay-set loader
# ---------------------------------------------------------------------------

def test_replay_set_from_dict_minimal():
    rs = ReplaySet.from_dict({
        "name": "tiny",
        "description": "",
        "tasks": [{"id": "t1", "summary": "one"}],
    })
    assert rs.name == "tiny"
    assert len(rs.tasks) == 1
    assert rs.tasks[0].id == "t1"
    assert rs.tasks[0].prompt is None
    assert rs.tasks[0].session_ref is None


def test_replay_set_from_dict_rejects_duplicate_task_ids():
    with pytest.raises(ValueError, match="duplicated"):
        ReplaySet.from_dict({
            "name": "bad",
            "tasks": [
                {"id": "t1", "summary": "one"},
                {"id": "t1", "summary": "dup"},
            ],
        })


def test_replay_set_from_dict_rejects_missing_name():
    with pytest.raises(ValueError, match="missing required field 'name'"):
        ReplaySet.from_dict({"tasks": []})


def test_replay_set_from_dict_rejects_missing_task_id():
    with pytest.raises(ValueError, match="missing 'id'"):
        ReplaySet.from_dict({
            "name": "bad",
            "tasks": [{"summary": "no id"}],
        })


def test_load_replay_set_by_path(tmp_path: Path):
    p = tmp_path / "custom.yaml"
    p.write_text(yaml.safe_dump({
        "name": "custom",
        "description": "test",
        "tasks": [
            {"id": "a", "summary": "foo", "prompt": "do foo"},
            {"id": "b", "summary": "bar", "session_ref": "sess-xyz"},
        ],
    }), encoding="utf-8")
    rs = load_replay_set(str(p))
    assert rs.name == "custom"
    assert rs.source_path == p
    assert rs.tasks[0].prompt == "do foo"
    assert rs.tasks[1].session_ref == "sess-xyz"


def test_load_replay_set_by_name(tmp_path: Path):
    (tmp_path / "myset.yaml").write_text(yaml.safe_dump({
        "name": "myset",
        "tasks": [{"id": "t1", "summary": "x"}],
    }), encoding="utf-8")
    rs = load_replay_set("myset", search_dir=tmp_path)
    assert rs.name == "myset"


def test_load_replay_set_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_replay_set("does-not-exist", search_dir=tmp_path)


def test_shipped_default_replay_set_parses():
    """The shipped replay set under data/eval/replay_sets/ must load clean
    — it's the canonical input the CLI uses when no --replay-set is passed."""
    rs = load_replay_set("default", search_dir=DEFAULT_REPLAY_SET_DIR)
    assert rs.name == "default"
    assert len(rs.tasks) >= 5   # design mandate
    # Every task must have an id and summary for the report to be readable.
    for t in rs.tasks:
        assert t.id
        assert t.summary
    # At least one live-capable task (has a prompt) and one historical-
    # capable task (has a session_ref). That split is the point of the set.
    assert any(t.prompt for t in rs.tasks)
    assert any(t.session_ref for t in rs.tasks)


# ---------------------------------------------------------------------------
# compute_verdict — pure delta math, no I/O
# ---------------------------------------------------------------------------

def _slice(label: str, total: int, hits: int) -> SliceResult:
    return SliceResult(
        label=label, window="7d", start_iso="", end_iso="",
        sessions_total=total, sessions_with_regression=hits,
        regression_rate=round(hits / total, 4) if total else 0.0,
    )


def test_compute_verdict_clear_pass():
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 10, 4),    # 0.4
        post=_slice("post", 120, 1),           # ~0.0083
    )
    assert v.passes is True
    assert v.partial is False
    # Delta is post - baseline; negative = improvement.
    assert v.delta < 0
    assert "≤" in v.reason or "clears" in v.reason.lower() or "post rate" in v.reason


def test_compute_verdict_regression_blocks():
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 100, 5),   # 0.05
        post=_slice("post", 100, 20),          # 0.20
    )
    assert v.passes is False
    assert v.partial is False
    assert v.delta > 0
    assert "regressed" in v.reason


def test_compute_verdict_threshold_allows_small_regression():
    # Allow up to +0.01 post-over-baseline.
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 100, 5),     # 0.05
        post=_slice("post", 100, 6),             # 0.06
        max_post_rate_delta=0.01,
    )
    assert v.passes is True


def test_compute_verdict_threshold_rejects_above_tolerance():
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 100, 5),
        post=_slice("post", 100, 10),
        max_post_rate_delta=0.01,
    )
    assert v.passes is False


def test_compute_verdict_partial_when_baseline_empty():
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 0, 0),
        post=_slice("post", 10, 0),
    )
    assert v.partial is True
    assert v.passes is False
    assert "baseline" in v.reason


def test_compute_verdict_partial_when_post_empty():
    v = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 10, 3),
        post=_slice("post", 0, 0),
    )
    assert v.partial is True
    assert v.passes is False
    assert "post" in v.reason


# ---------------------------------------------------------------------------
# Authority-level gate
# ---------------------------------------------------------------------------

def test_gate_blocks_only_eligible_kinds():
    verdict = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 100, 5),
        post=_slice("post", 100, 50),              # massive regression
    )
    # Eligible: blocks.
    g = gate_decision(verdict, "coder_negative_example")
    assert g["gate_eligible"] is True
    assert g["blocks_promotion"] is True
    # Ineligible categories (skill, architect prior, L1 core prompt) record
    # verdict but NEVER block — per design §6 they are human-only in M3 v1.
    for kind in ("skill", "architect_decomposition_prior", "l1_core_prompt_refinement"):
        g = gate_decision(verdict, kind)
        assert g["gate_eligible"] is False
        assert g["blocks_promotion"] is False


def test_gate_clears_on_improvement():
    verdict = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 100, 50),
        post=_slice("post", 100, 2),
    )
    g = gate_decision(verdict, "tester_rule")
    assert g["gate_eligible"] is True
    assert g["blocks_promotion"] is False


def test_gate_blocks_partial_for_eligible_kind():
    verdict = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 0, 0),
        post=_slice("post", 0, 0),
    )
    g = gate_decision(verdict, "coder_negative_example")
    assert g["blocks_promotion"] is True


def test_authority_gate_eligible_set_matches_design_doc():
    # Acts as a tripwire: if someone adds an eligible category without
    # thinking about design §6, this test will fail and they have to
    # justify it in the PR.
    assert AUTHORITY_GATE_ELIGIBLE == {"coder_negative_example", "tester_rule"}


# ---------------------------------------------------------------------------
# Historical slice over a synthetic observation log
# ---------------------------------------------------------------------------

def _event(session_id: str, event_type: str, ts: str, **payload) -> dict:
    return {
        "timestamp": ts,
        "layer": "L2",
        "event_type": event_type,
        "schema_version": 1,
        "session_id": session_id,
        "turn_id": None,
        "project_slug": "test-project",
        "payload": payload,
        "raw_ref": None,
    }


@pytest.fixture
def synthetic_log(tmp_path: Path) -> Path:
    """Synthetic corpus split around 2026-04-20 — 3 pre-sessions (2 with
    regression), 4 post-sessions (0 with regression). Mirrors the shape
    the output-file-exists promotion produced in reality."""
    log_dir = tmp_path / "observations" / "2026-04"
    log_dir.mkdir(parents=True)
    log = log_dir / "events.jsonl"
    records = [
        # --- pre (< 2026-04-20) ---
        _event("pre-a", "tester_verdict", "2026-04-18T10:00:00Z",
               success=False,
               error_sig="Output file foo.html does not exist. Coder must create it."),
        _event("pre-b", "tester_verdict", "2026-04-19T11:00:00Z",
               success=False,
               error_sig="Output file bar.html does not exist."),
        _event("pre-c", "tester_verdict", "2026-04-19T12:00:00Z",
               success=True),  # clean
        # --- post (>= 2026-04-20) ---
        _event("post-a", "tester_verdict", "2026-04-20T09:00:00Z", success=True),
        _event("post-b", "tester_verdict", "2026-04-20T10:00:00Z", success=True),
        _event("post-c", "tester_verdict", "2026-04-21T11:00:00Z", success=True),
        _event("post-d", "tester_verdict", "2026-04-21T12:00:00Z", success=True),
    ]
    with open(log, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return tmp_path / "observations"


def test_historical_slice_splits_around_cut_date(synthetic_log: Path):
    cut = datetime(2026, 4, 20, tzinfo=timezone.utc)
    slices = historical_slice(
        metric_id="output_file_exists",
        cut_date=cut,
        pre_window=timedelta(days=7),
        post_window=timedelta(days=7),
        window_str_pre="7d",
        window_str_post="7d",
        log_paths=[synthetic_log],
    )
    baseline = slices["baseline"]
    post = slices["post"]
    # Pre: 3 sessions, 2 hits.
    assert baseline.sessions_total == 3
    assert baseline.sessions_with_regression == 2
    assert baseline.regression_rate == pytest.approx(2 / 3, rel=1e-3)
    # Post: 4 sessions, 0 hits.
    assert post.sessions_total == 4
    assert post.sessions_with_regression == 0
    assert post.regression_rate == 0.0


def test_historical_slice_end_to_end_verdict(synthetic_log: Path):
    """One integration test that drives the full stack: historical slice
    → compute_verdict → gate_decision. Uses the real dispatch path."""
    cut = datetime(2026, 4, 20, tzinfo=timezone.utc)
    slices = historical_slice(
        metric_id="output_file_exists",
        cut_date=cut,
        pre_window=timedelta(days=7),
        post_window=timedelta(days=7),
        window_str_pre="7d",
        window_str_post="7d",
        log_paths=[synthetic_log],
    )
    verdict = compute_verdict(
        candidate_id="output-file-exists",
        metric_id="output_file_exists",
        mode="historical",
        baseline=slices["baseline"],
        post=slices["post"],
    )
    assert verdict.passes is True
    assert verdict.delta < 0                    # rate fell
    g = gate_decision(verdict, "coder_negative_example")
    assert g["blocks_promotion"] is False


# ---------------------------------------------------------------------------
# Live-replay plumbing with a fake submit_fn
# ---------------------------------------------------------------------------

def test_live_replay_slice_with_fake_submit():
    rs = ReplaySet(
        name="fake",
        description="",
        tasks=[
            ReplayTask(id="t1", summary="a", prompt="do a"),
            ReplayTask(id="t2", summary="b", prompt="do b"),
            ReplayTask(id="t3", summary="c", prompt="do c"),
            ReplayTask(id="t-hist", summary="skip me", session_ref="x"),  # no prompt
        ],
    )
    # Fake: t1 and t3 regress; t2 is clean.
    def fake_submit(task: ReplayTask):
        regressed = task.id in {"t1", "t3"}
        return {"has_regression": regressed, "session_id": f"sess-{task.id}"}

    result = live_replay_slice(
        metric_id="output_file_exists",
        replay_set=rs,
        apply_candidate=False,
        submit_fn=fake_submit,
    )
    assert result.sessions_total == 3           # the historical-only task is skipped
    assert result.sessions_with_regression == 2
    assert result.regression_rate == pytest.approx(2 / 3, rel=1e-3)
    assert set(result.session_refs) == {"sess-t1", "sess-t3"}


def test_live_replay_slice_records_health_on_exception():
    rs = ReplaySet(
        name="fake", description="",
        tasks=[
            ReplayTask(id="t1", summary="a", prompt="do a"),
            ReplayTask(id="t2", summary="b", prompt="do b"),
        ],
    )
    def flaky(task: ReplayTask):
        if task.id == "t2":
            raise RuntimeError("provider 402'd")
        return {"has_regression": False, "session_id": "ok"}

    health: list = []
    result = live_replay_slice(
        metric_id="output_file_exists",
        replay_set=rs, apply_candidate=False,
        submit_fn=flaky, health_events=health,
    )
    assert result.sessions_total == 1           # t2 didn't count — it errored
    assert len(health) == 1
    assert health[0]["task"] == "t2"
    assert "provider 402" in health[0]["error"]


def test_live_replay_default_submit_not_implemented_in_v1():
    """Default live-submit refuses to run — v1 can't safely toggle the
    coder prompt against a running server. This test pins that contract
    so a future PR that wires live-submit has to delete or replace it."""
    from src.learner.eval import _default_live_submit
    with pytest.raises(NotImplementedError, match="module import"):
        _default_live_submit(apply_candidate=False)(ReplayTask(id="x", summary="", prompt="p"))


# ---------------------------------------------------------------------------
# Top-level evaluate() — rejects misconfiguration
# ---------------------------------------------------------------------------

def test_evaluate_rejects_unknown_candidate():
    with pytest.raises(KeyError):
        evaluate(candidate_id="bogus-id", mode="historical")


def test_evaluate_rejects_historical_without_cut_date(tmp_path: Path):
    """If the candidate isn't in coder_promotions.yaml AND no --cut-date
    is given, we have to error — there's nothing to slice around."""
    empty_prom = tmp_path / "empty_promotions.yaml"
    empty_prom.write_text("invariants: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cut date"):
        evaluate(
            candidate_id="output-file-exists",
            mode="historical",
            promotions_path=empty_prom,
        )


def test_evaluate_historical_end_to_end(synthetic_log: Path, tmp_path: Path):
    """End-to-end integration: point evaluate() at the synthetic log and
    a stub promotions.yaml, and confirm we get a full EvalReport with
    the gate decision wired."""
    # Synthetic promotions file so evaluate() picks up promoted_at from it.
    prom = tmp_path / "coder_promotions.yaml"
    prom.write_text(yaml.safe_dump({
        "invariants": [{
            "id": "output-file-exists",
            "kind": "coder_negative_example",
            "rule": "fake",
            "promoted_at": "2026-04-20",
        }],
    }), encoding="utf-8")

    report = evaluate(
        candidate_id="output-file-exists",
        mode="historical",
        window="7d",
        log_paths=[synthetic_log],
        promotions_path=prom,
    )
    assert report.verdict.passes is True
    assert report.gate["blocks_promotion"] is False
    # Round-trip the rendered report to make sure it doesn't crash on
    # any field; we don't assert the full body, just that the headline
    # numbers appear.
    body = render_report(report)
    assert "output-file-exists" in body
    assert "PASS" in body
    assert f"{report.verdict.baseline.regression_rate:.4f}" in body


def test_promotions_cli_eval_gate_blocks_on_regression(synthetic_log: Path, tmp_path: Path, capsys, monkeypatch):
    """Integration test for the --eval-gate flag wired in promotions.main().

    We flip the candidate's metric to measure a WORSE post window than
    baseline (by narrowing the post window so no recovery events land
    in it), forcing the gate to block. The real output-file-exists
    synthetic log is clean post-cut, so we rebuild an inverted corpus.
    """
    # Inverted synthetic log: regressions AFTER 2026-04-20, clean before.
    log_dir = tmp_path / "obs" / "2026-04"
    log_dir.mkdir(parents=True)
    records = [
        _event("pre-a", "tester_verdict", "2026-04-18T10:00:00Z", success=True),
        _event("pre-b", "tester_verdict", "2026-04-19T11:00:00Z", success=True),
        _event("post-a", "tester_verdict", "2026-04-20T10:00:00Z",
               success=False, error_sig="Output file foo.html does not exist."),
        _event("post-b", "tester_verdict", "2026-04-21T11:00:00Z",
               success=False, error_sig="Output file bar.html does not exist."),
    ]
    with open(log_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    log_root = tmp_path / "obs"

    # Force the miner's log discovery to point at our synthetic root only.
    # `_candidate_roots()` consults cwd-relative and repo-relative dirs — we
    # override with a one-item tuple via monkeypatch.
    monkeypatch.setattr(
        "src.learner.miner._candidate_roots",
        lambda: [log_root],
    )

    # Synthetic promotions file with the candidate promoted on 2026-04-20.
    prom = tmp_path / "coder_promotions.yaml"
    prom.write_text(yaml.safe_dump({
        "invariants": [{
            "id": "output-file-exists",
            "kind": "coder_negative_example",
            "rule": "fake",
            "promoted_at": "2026-04-20",
        }],
    }), encoding="utf-8")
    prov = tmp_path / "prov"

    from src.learner.promotions import main as promotions_main
    rc = promotions_main([
        "--candidate", "output-file-exists",
        "--promotions-path", str(prom),
        "--provenance-dir", str(prov),
        "--skip-baseline",
        "--eval-gate",
        "--eval-window", "7d",
        "--eval-report-root", str(tmp_path / "eval_reports"),
        "--dry-run",                # dry-run still runs the gate
    ])
    assert rc == 1                              # blocked
    out = capsys.readouterr()
    assert "BLOCKED" in out.err or "blocks_promotion=True" in out.out


def test_render_report_partial_shows_warning():
    verdict = compute_verdict(
        candidate_id="x", metric_id="m", mode="historical",
        baseline=_slice("baseline", 0, 0),
        post=_slice("post", 5, 0),
    )
    from src.learner.eval import EvalReport
    report = EvalReport(
        generated_at="2026-04-21T00:00:00Z",
        candidate_id="x",
        candidate_kind="coder_negative_example",
        metric_id="m",
        mode="historical",
        replay_set=None,
        verdict=verdict,
        gate=gate_decision(verdict, "coder_negative_example"),
    )
    body = render_report(report)
    assert "PARTIAL" in body
