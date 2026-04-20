"""Tests for the miner (Milestone 1 of the self-improvement loop).

Scope: verify the mechanical parts — log reading, sessionisation,
aggregation, budget gate, and report shape. Does NOT test Claude's prose
output, only that the miner calls the LLM with the right structural
context and surfaces the response in the right place.

A golden fixture is built from the M0→M3.1 cascade we know happened in
the real corpus (see docs/design/m0_findings.md and PRs #337/#343/#344/
#346/#347/#348): multiple equation-solver sessions, recurring
"Output file display-tex.html does not exist" failures, one outright
build_outcome failure, and several clean successes. The miner must
produce 11 sessions over this corpus and hit each of the four categories.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import pytest

from src.learner.miner import (
    CATEGORY_ORDER,
    CATEGORY_TITLE,
    DEFAULT_MODEL,
    MinerReport,
    SessionSummary,
    _candidate_roots,
    _find_log_files,
    _parse_window,
    corpus_stats,
    load_events,
    render_report,
    run_miner,
    sessionize,
    write_report,
)


# ---------------------------------------------------------------------------
# Fixture corpus — shaped like the real M0 cascade so the miner has to
# deal with the same messiness (null session_ids, repeated error_sigs
# across sessions, some failures, multiple projects).
# ---------------------------------------------------------------------------

def _ev(ts: str, layer: str, event_type: str, **kw) -> dict:
    return {
        "timestamp": ts,
        "layer": layer,
        "event_type": event_type,
        "schema_version": 1,
        "session_id": kw.pop("session_id", None),
        "turn_id": kw.pop("turn_id", None),
        "project_slug": kw.pop("project_slug", None),
        "payload": kw.pop("payload", {}),
        "raw_ref": kw.pop("raw_ref", None),
    }


@pytest.fixture
def cascade_events() -> List[dict]:
    """Synthetic but realistic M0 cascade: three equation-solver sessions,
    one failure, and a hello-world success — mirrors the real corpus."""
    events = []

    # Session A: eq-solver succeeds after 5 retries with a known regression class.
    for i, (et, payload) in enumerate([
        ("user_utterance", {"utterance_length": 100, "proactivity": 2}),
        ("dispatched_task", {"target_mode": "sandbox"}),
        ("architect_decomposition", {"manifest_name": "update_tex_formula_in_html", "build_steps_count": 0}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": False, "tester_attempts": 1, "error_sig":
                            "TESTER FEEDBACK: Output file display-tex.html does not exist. Coder must create it.",
                            "current_model": "__cerebras__"}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": False, "tester_attempts": 2, "error_sig":
                            "TESTER FEEDBACK: JavaScript runtime error: MathJax is not defined.",
                            "current_model": "__cerebras__"}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": True, "tester_attempts": 3,
                            "current_model": "__cerebras__"}),
        ("build_outcome", {"success": True, "duration_s": 110.0, "tester_attempts": 3,
                           "cycles": 12, "current_model": "__cerebras__",
                           "output_file": "out/equation-solver/display-tex/v1/display-tex.html"}),
    ]):
        layer = "L1" if et in ("user_utterance", "dispatched_task", "build_outcome") else "L2"
        events.append(_ev(f"2026-04-19T10:{i:02d}:00Z", layer, et,
                          session_id="cascade-A", turn_id="turn-A",
                          project_slug=("equation-solver" if et != "user_utterance" else None),
                          payload=payload))

    # Session B: same regression recurs in a new session.
    for i, (et, payload) in enumerate([
        ("user_utterance", {"utterance_length": 90, "proactivity": 2}),
        ("dispatched_task", {"target_mode": "sandbox"}),
        ("architect_decomposition", {"manifest_name": "update_tex_formula_in_html", "build_steps_count": 0}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": False, "tester_attempts": 1, "error_sig":
                            "TESTER FEEDBACK: Output file display-tex.html does not exist. Coder must create it.",
                            "current_model": "__cerebras__"}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": True, "tester_attempts": 2,
                            "current_model": "__cerebras__"}),
        ("build_outcome", {"success": True, "duration_s": 70.0, "tester_attempts": 2,
                           "cycles": 9, "current_model": "__cerebras__",
                           "output_file": "out/equation-solver/display-tex/v2/display-tex.html"}),
    ]):
        layer = "L1" if et in ("user_utterance", "dispatched_task", "build_outcome") else "L2"
        events.append(_ev(f"2026-04-19T11:{i:02d}:00Z", layer, et,
                          session_id="cascade-B", turn_id="turn-B",
                          project_slug=("equation-solver" if et != "user_utterance" else None),
                          payload=payload))

    # Session C: outright failure — BrokenPipeError, never recovers.
    for i, (et, payload) in enumerate([
        ("user_utterance", {"utterance_length": 80, "proactivity": 2}),
        ("dispatched_task", {"target_mode": "sandbox"}),
        ("coder_run", {"current_model": "__cerebras__"}),
        ("tester_verdict", {"success": False, "tester_attempts": 1, "error_sig":
                            "TESTER FEEDBACK: Output file display-tex.html does not exist. Coder must create it.",
                            "current_model": "__cerebras__"}),
        ("build_outcome", {"success": False, "duration_s": 60.0, "failure_type": "BrokenPipeError"}),
    ]):
        layer = "L1" if et in ("user_utterance", "dispatched_task", "build_outcome") else "L2"
        events.append(_ev(f"2026-04-19T12:{i:02d}:00Z", layer, et,
                          session_id="cascade-C", turn_id="turn-C",
                          project_slug="equation-solver",
                          payload=payload))

    # Session D: hello-world clean first-try success (candidate-skill material).
    for i, (et, payload) in enumerate([
        ("user_utterance", {"utterance_length": 40, "proactivity": 1}),
        ("dispatched_task", {"target_mode": "sandbox"}),
        ("coder_run", {"current_model": "qwen3:1.7b"}),
        ("tester_verdict", {"success": True, "tester_attempts": 1, "current_model": "qwen3:1.7b"}),
        ("build_outcome", {"success": True, "duration_s": 35.0, "tester_attempts": 1,
                           "cycles": 5, "current_model": "qwen3:1.7b",
                           "output_file": "out/hello-world-app/v1/hello-world-app.html"}),
    ]):
        layer = "L1" if et in ("user_utterance", "dispatched_task", "build_outcome") else "L2"
        events.append(_ev(f"2026-04-19T13:{i:02d}:00Z", layer, et,
                          session_id="cascade-D", turn_id="turn-D",
                          project_slug="hello-world-app",
                          payload=payload))

    return events


# ---------------------------------------------------------------------------
# Round-trip: schema handling
# ---------------------------------------------------------------------------

def test_load_events_roundtrip(tmp_path: Path, cascade_events):
    """Round-trip: JSONL → load_events() → same count, dedup intact."""
    month = tmp_path / "2026-04"
    month.mkdir()
    f = month / "events.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        for e in cascade_events:
            fh.write(json.dumps(e) + "\n")
    # Write the file twice to exercise dedup.
    with open(f, "a", encoding="utf-8") as fh:
        for e in cascade_events:
            fh.write(json.dumps(e) + "\n")

    loaded = load_events([f])
    assert len(loaded) == len(cascade_events), "dedup should collapse duplicates"
    # Sorted by timestamp.
    assert loaded[0]["timestamp"] == cascade_events[0]["timestamp"]
    assert loaded[-1]["timestamp"] == cascade_events[-1]["timestamp"]


def test_load_events_since_filter(tmp_path: Path, cascade_events):
    """Time window filter drops out-of-window events."""
    f = tmp_path / "events.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in cascade_events) + "\n", encoding="utf-8")
    since = datetime(2026, 4, 19, 12, 0, 0, tzinfo=timezone.utc)
    loaded = load_events([f], since=since)
    # Sessions C and D are at 12:xx and 13:xx.
    assert all(e["timestamp"] >= "2026-04-19T12:00:00" for e in loaded)
    assert any(e.get("session_id") == "cascade-C" for e in loaded)
    assert any(e.get("session_id") == "cascade-D" for e in loaded)
    assert not any(e.get("session_id") in ("cascade-A", "cascade-B") for e in loaded)


def test_load_events_project_filter(tmp_path: Path, cascade_events):
    f = tmp_path / "events.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in cascade_events) + "\n", encoding="utf-8")
    loaded = load_events([f], project_slug="hello-world-app")
    assert len(loaded) > 0
    assert all(e.get("project_slug") == "hello-world-app" for e in loaded)


# ---------------------------------------------------------------------------
# Sessionisation + aggregation
# ---------------------------------------------------------------------------

def test_sessionize_cascade(cascade_events):
    summaries = sessionize(cascade_events)
    ids = [s.session_id for s in summaries]
    assert set(ids) == {"cascade-A", "cascade-B", "cascade-C", "cascade-D"}

    by_id = {s.session_id: s for s in summaries}
    a = by_id["cascade-A"]
    assert a.final_success is True
    assert a.final_tester_attempts == 3
    assert "update_tex_formula_in_html" in a.architect_manifests
    # Two distinct error sigs.
    assert len(a.error_sigs) == 2
    assert any("display-tex.html does not exist" in s for s in a.error_sigs)

    c = by_id["cascade-C"]
    assert c.final_success is False

    d = by_id["cascade-D"]
    assert d.model == "qwen3:1.7b"
    assert d.final_tester_attempts == 1


def test_corpus_stats_matches_cascade(cascade_events):
    summaries = sessionize(cascade_events)
    stats = corpus_stats(cascade_events, summaries)
    assert stats["event_count"] == len(cascade_events)
    assert stats["session_count"] == 4
    assert stats["success_count"] == 3
    assert stats["failure_count"] == 1
    assert stats["project_counts"]["equation-solver"] == 3
    assert stats["project_counts"]["hello-world-app"] == 1


def test_sessionize_handles_null_session_id():
    """An event with null session_id but real turn_id still clusters."""
    events = [
        _ev("2026-04-19T10:00:00Z", "L1", "user_utterance", turn_id="t1", payload={"utterance_length": 10}),
        _ev("2026-04-19T10:01:00Z", "L2", "coder_run", turn_id="t1", project_slug="x", payload={}),
        _ev("2026-04-19T10:02:00Z", "L2", "tester_verdict", turn_id="t1", project_slug="x",
             payload={"success": True}),
    ]
    summaries = sessionize(events)
    assert len(summaries) == 1
    # Null session_id sessions get a synthetic `[unkn:<turn>]` label.
    assert summaries[0].session_id.startswith("[unkn:")


# ---------------------------------------------------------------------------
# Budget gate + runner
# ---------------------------------------------------------------------------

def _make_fake_llm(tokens_in: int, tokens_out: int):
    """Factory for a fake LLM that records every call it receives."""
    calls: List[Tuple[str, str, int]] = []

    def llm(system: str, user: str, max_tokens: int):
        calls.append((system, user, max_tokens))
        # Return the category name embedded so tests can distinguish per-category output.
        # The prompts contain a "## Category:" line we can echo.
        cat_line = next((ln for ln in user.splitlines() if ln.startswith("## Category:")), "## Category: unknown")
        return (f"{cat_line}\n### Candidate 1: fake\n- Confidence: speculative", tokens_in, tokens_out)

    return llm, calls


def test_run_miner_calls_llm_once_per_category(cascade_events):
    llm, calls = _make_fake_llm(tokens_in=1000, tokens_out=200)
    report = run_miner(cascade_events, llm=llm, token_ceiling=100_000)
    assert not report.aborted
    assert len(report.categories) == len(CATEGORY_ORDER)
    assert [c.name for c in report.categories] == CATEGORY_ORDER
    assert len(calls) == len(CATEGORY_ORDER)
    # Each call includes the session summaries in its user prompt.
    for _, user, _ in calls:
        assert "cascade-A" in user
        assert "cascade-D" in user


def test_run_miner_respects_token_ceiling(cascade_events):
    # Ceiling small enough that only 2 categories run.
    llm, calls = _make_fake_llm(tokens_in=10_000, tokens_out=5_000)
    report = run_miner(cascade_events, llm=llm, token_ceiling=20_000)
    assert report.aborted
    # First two categories ran; remaining two aborted before the call.
    succeeded = [c for c in report.categories if not c.error]
    failed = [c for c in report.categories if c.error]
    assert len(succeeded) >= 1
    assert len(failed) >= 1
    # The LLM was not called for aborted categories.
    assert len(calls) == len(succeeded)


def test_run_miner_dry_run_skips_llm(cascade_events):
    report = run_miner(cascade_events, dry_run=True, token_ceiling=0)
    assert report.total_input_tokens == 0
    assert report.total_output_tokens == 0
    assert len(report.categories) == len(CATEGORY_ORDER)
    for c in report.categories:
        assert "dry-run" in c.markdown


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def test_render_report_structure(cascade_events):
    """Report must contain all four category headings, token table, and session index."""
    llm, _ = _make_fake_llm(tokens_in=100, tokens_out=50)
    report = run_miner(cascade_events, llm=llm, token_ceiling=10_000)
    summaries = sessionize(cascade_events)
    md = render_report(report, summaries)

    # All category headings present.
    for name in CATEGORY_ORDER:
        assert f"## {CATEGORY_TITLE[name]}" in md

    # Session index present.
    assert "## Session index" in md
    assert "cascade-A" in md
    assert "cascade-D" in md

    # Per-category token spend table.
    assert "## Per-category token spend" in md
    assert "| category | input | output | total |" in md

    # Run metadata and corpus present.
    assert "## Run metadata" in md
    assert "## Corpus" in md
    assert "Events: **" in md


def test_write_report_places_file(tmp_path: Path, cascade_events):
    llm, _ = _make_fake_llm(tokens_in=10, tokens_out=5)
    report = run_miner(cascade_events, llm=llm, token_ceiling=10_000)
    summaries = sessionize(cascade_events)
    path = write_report(report, summaries, report_root=tmp_path / "reports")
    assert path.exists()
    assert path.suffix == ".md"
    body = path.read_text(encoding="utf-8")
    assert "Miner report" in body


# ---------------------------------------------------------------------------
# Golden-fixture extraction: structural properties of what the miner saw.
# We don't assert on Claude's prose. We assert that the prompts fed to the
# LLM contain the facts the miner SHOULD notice, which is the only part
# the miner controls.
# ---------------------------------------------------------------------------

def test_regression_prompt_surfaces_repeat_errors(cascade_events):
    """The "display-tex.html does not exist" signature appears in 3 sessions;
    the regression-classes prompt must include that signature, not sample it
    away, so the model can actually see the repeat."""
    from src.learner.miner import _prompt_regression_classes

    summaries = sessionize(cascade_events)
    prompt = _prompt_regression_classes(summaries)
    assert prompt.count("Output file display-tex.html does not exist") >= 3


def test_candidate_skills_prompt_surfaces_clean_successes(cascade_events):
    """Clean first-try successes (cascade-D hello-world) must reach the
    skills prompt as an explicit session line with outcome=True, low attempts."""
    from src.learner.miner import _prompt_candidate_skills

    summaries = sessionize(cascade_events)
    prompt = _prompt_candidate_skills(summaries)
    assert "cascade-D" in prompt
    assert "outcome=True" in prompt
    assert "hello-world-app" in prompt


def test_decomposition_prompt_surfaces_manifests(cascade_events):
    """Architect manifests (update_tex_formula_in_html) must reach the
    decomposition-priors prompt so candidates can tie them to outcomes."""
    from src.learner.miner import _prompt_decomposition_priors

    summaries = sessionize(cascade_events)
    prompt = _prompt_decomposition_priors(summaries)
    assert "update_tex_formula_in_html" in prompt


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def test_parse_window():
    from datetime import timedelta
    assert _parse_window("7d") == timedelta(days=7)
    assert _parse_window("24h") == timedelta(hours=24)
    assert _parse_window("90m") == timedelta(minutes=90)
    with pytest.raises(Exception):
        _parse_window("seven days")


def test_find_log_files_empty_when_no_roots(tmp_path: Path):
    assert _find_log_files([tmp_path / "nowhere"]) == []


def test_find_log_files_finds_monthly_dirs(tmp_path: Path):
    (tmp_path / "2026-04").mkdir()
    (tmp_path / "2026-04" / "events.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "2026-03").mkdir()
    (tmp_path / "2026-03" / "events.jsonl").write_text("", encoding="utf-8")
    files = _find_log_files([tmp_path])
    assert len(files) == 2
    assert all(f.name == "events.jsonl" for f in files)
