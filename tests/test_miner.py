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
    LLM_ERROR_PREFIX,
    MIN_OUTPUT_TOKENS,
    MinerReport,
    SessionSummary,
    _candidate_roots,
    _find_log_files,
    _parse_window,
    _repo_root,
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


def test_run_miner_propagates_llm_error_sentinel(cascade_events):
    """If the caller returns the LLM_ERROR_PREFIX sentinel, the category's
    ``error`` field must be set — otherwise the per-category token table
    reads as falsely clean (0/0) next to an error body."""

    def llm(system: str, user: str, max_tokens: int):
        return (f"{LLM_ERROR_PREFIX}fake provider error 402", 0, 0)

    report = run_miner(cascade_events, llm=llm, token_ceiling=50_000)
    assert len(report.categories) == len(CATEGORY_ORDER)
    for c in report.categories:
        assert c.error is not None
        assert "fake provider error 402" in c.error
        # Token spend is zero (caller reported it) and that matches the body.
        assert c.input_tokens == 0
        assert c.output_tokens == 0


def test_run_miner_clamps_max_tokens_to_remaining(cascade_events):
    """On the last call, the caller must receive a max_tokens clamped to
    the remaining budget — never larger than what's left."""
    seen_max: List[int] = []

    def llm(system: str, user: str, max_tokens: int):
        seen_max.append(max_tokens)
        # Each call burns 3000 tokens total.
        return ("### Candidate 1: fake\n- Confidence: speculative", 1500, 1500)

    # Ceiling=10_000, per-call=3000, max_output cap=5000.
    # Call 1: remaining=10_000, mx=min(5000, 10000)=5000
    # Call 2: remaining=7_000,  mx=min(5000, 7000)=5000
    # Call 3: remaining=4_000,  mx=min(5000, 4000)=4000   ← clamped
    # Call 4: remaining=1_000,  remaining<MIN_OUTPUT_TOKENS(256)? no — 1000>=256, mx=1000
    report = run_miner(
        cascade_events, llm=llm, token_ceiling=10_000, max_output_tokens=5_000,
    )
    assert len(seen_max) >= 3
    assert seen_max[0] == 5000
    assert seen_max[1] == 5000
    assert seen_max[2] == 4000
    # Never exceeds the user-supplied cap.
    assert all(m <= 5000 for m in seen_max)


def test_run_miner_aborts_when_remaining_below_min(cascade_events):
    """When remaining budget < MIN_OUTPUT_TOKENS, the category aborts
    without making a doomed API call."""
    call_count = [0]

    def llm(system: str, user: str, max_tokens: int):
        call_count[0] += 1
        return ("ok", 500, 500)

    # Per-call burns 1000; ceiling=1100 means call 1 works (remaining=1100>=256),
    # call 2 sees remaining=100<256 and aborts.
    report = run_miner(cascade_events, llm=llm, token_ceiling=1100)
    assert report.aborted
    assert call_count[0] == 1
    # Remaining categories marked with error.
    errored = [c for c in report.categories if c.error]
    assert len(errored) == len(CATEGORY_ORDER) - 1


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def test_load_events_skips_malformed_lines(tmp_path: Path, cascade_events):
    """A corrupt JSONL line (e.g. truncated mid-write) must be skipped
    silently — the miner can't crash on a partial append."""
    f = tmp_path / "events.jsonl"
    lines = [json.dumps(cascade_events[0])]
    lines.append("{not valid json at all")                 # malformed
    lines.append("")                                       # blank (already handled)
    lines.append(json.dumps(cascade_events[1]))
    lines.append('{"timestamp":"2026-04-19T10:00:00Z"')    # truncated
    lines.append(json.dumps(cascade_events[2]))
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_events([f])
    assert len(loaded) == 3
    assert loaded[0]["timestamp"] == cascade_events[0]["timestamp"]


def test_load_events_no_source_file_annotation(tmp_path: Path, cascade_events):
    """Loaded records must not carry internal annotations — the M0 schema
    is public and should round-trip cleanly."""
    f = tmp_path / "events.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in cascade_events) + "\n", encoding="utf-8")
    loaded = load_events([f])
    for e in loaded:
        assert "_source_file" not in e


# ---------------------------------------------------------------------------
# Repo-root discovery (replaces the old hardcoded /Users/ian/... literal)
# ---------------------------------------------------------------------------

def test_repo_root_found_via_script_location():
    """``_repo_root()`` should locate the foci repo from the module file
    itself, with no hardcoded user path. Must work inside both the main
    checkout and any git worktree."""
    repo = _repo_root()
    assert repo is not None
    # The miner module lives at <repo>/src/learner/miner.py; the resolved
    # repo must contain it.
    from src.learner import miner as _miner_mod
    assert Path(_miner_mod.__file__).resolve().is_relative_to(repo.resolve())


def test_repo_root_honours_env_override(monkeypatch, tmp_path: Path):
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("FOCI_REPO_ROOT", str(tmp_path))
    assert _repo_root() == tmp_path


def test_candidate_roots_includes_cwd_relative():
    """``_candidate_roots`` always includes the cwd-relative path so a
    miner invoked mid-worktree with local data is discovered."""
    roots = _candidate_roots()
    assert any(str(r) == "data/observations" for r in roots)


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
    assert _parse_window("7d") == ("7d", timedelta(days=7))
    assert _parse_window("24h") == ("24h", timedelta(hours=24))
    assert _parse_window("90m") == ("90m", timedelta(minutes=90))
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


# ---------------------------------------------------------------------------
# Provider-level token spend (schema v2)
# ---------------------------------------------------------------------------

def _pc(ts: str, provider: str, model: str, caller: str, *,
        in_tok: int = 0, out_tok: int = 0, cache_rd: int = 0, cache_wr: int = 0,
        session_id: str = "s-pc", status: str = "ok", latency_ms: int = 100) -> dict:
    return {
        "timestamp": ts,
        "layer": "L2",
        "event_type": "provider_call",
        "schema_version": 2,
        "session_id": session_id,
        "turn_id": None,
        "project_slug": None,
        "payload": {
            "provider": provider, "model": model, "caller": caller,
            "input_tokens": in_tok, "output_tokens": out_tok,
            "cache_read_tokens": cache_rd, "cache_creation_tokens": cache_wr,
            "latency_ms": latency_ms, "status": status, "error_type": None,
        },
    }


def test_provider_spend_aggregates_by_provider_model_caller():
    from src.learner.miner import provider_spend_stats
    events = [
        _pc("2026-04-20T12:00:00Z", "cerebras", "llama-3.3-70b", "coder", in_tok=1000, out_tok=200, session_id="s1"),
        _pc("2026-04-20T12:01:00Z", "cerebras", "llama-3.3-70b", "coder", in_tok=500, out_tok=100, session_id="s1", status="rate_limit"),
        _pc("2026-04-20T12:02:00Z", "cerebras", "llama-3.3-70b", "coder", in_tok=300, out_tok=50, session_id="s2"),
        _pc("2026-04-20T12:03:00Z", "anthropic", "claude-sonnet-4.5", "tester",
            in_tok=100, out_tok=20, cache_rd=50, session_id="s1"),
    ]
    rows = provider_spend_stats(events)
    assert len(rows) == 2
    cere = next(r for r in rows if r.provider == "cerebras")
    assert cere.calls == 3
    assert cere.ok == 2
    assert cere.rate_limit == 1
    assert cere.input_tokens == 1800
    assert cere.output_tokens == 350
    assert cere.sessions == 2
    anth = next(r for r in rows if r.provider == "anthropic")
    assert anth.cache_read_tokens == 50
    # Sorted by total tokens desc.
    assert rows[0].provider == "cerebras"


def test_provider_spend_handles_missing_attribution():
    """Events without caller/model/session must still aggregate."""
    from src.learner.miner import provider_spend_stats
    events = [
        _pc("2026-04-20T12:00:00Z", "groq", "mixtral", "coder", in_tok=100, out_tok=20),
        {
            "timestamp": "2026-04-20T12:01:00Z", "layer": "L2",
            "event_type": "provider_call", "schema_version": 2,
            "session_id": None, "turn_id": None, "project_slug": None,
            "payload": {
                "provider": None, "model": None, "caller": None,
                "input_tokens": 0, "output_tokens": 0,
                "cache_read_tokens": None, "cache_creation_tokens": None,
                "latency_ms": 0, "status": "error", "error_type": "unknown",
            },
        },
    ]
    rows = provider_spend_stats(events)
    assert len(rows) == 2
    unk = next(r for r in rows if r.provider == "(unknown)")
    assert unk.caller is None and unk.model is None
    assert unk.other_failures == 1


def test_provider_spend_empty_without_events():
    from src.learner.miner import provider_spend_stats
    assert provider_spend_stats([]) == []


def test_render_report_includes_provider_section_when_events_present():
    """Provider-spend section must render when the corpus has provider_call events."""
    events = [
        _pc("2026-04-20T12:00:00Z", "cerebras", "llama-3.3-70b", "coder", in_tok=1000, out_tok=200),
    ]
    report = run_miner(events, dry_run=True, window="24h")
    md = render_report(report, summaries=[])
    assert "## Provider-level token spend" in md
    assert "cerebras" in md
    assert "llama-3.3-70b" in md
    assert "coder" in md
    assert "**total**" in md


def test_render_report_skips_provider_section_on_empty(cascade_events):
    """Old logs without provider_call events — section must be absent,
    not an empty table. Cascade fixture predates schema v2."""
    report = run_miner(cascade_events, dry_run=True, window="24h")
    md = render_report(report, summaries=sessionize(cascade_events))
    assert "## Provider-level token spend" not in md
