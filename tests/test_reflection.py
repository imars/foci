# tests/test_reflection.py
"""Tests for the reflection journal and pattern detection engine."""
import time
import pytest
from pathlib import Path
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def journal_dir(tmp_path):
    """Monkeypatch slate_data_dir and FileSkill to use a temp directory."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with patch("src.config.slate.slate_data_dir", return_value=data_dir):
        yield data_dir


@pytest.fixture
def engine_dir(tmp_path):
    """Monkeypatch for engine tests (patches both journal and engine imports)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with patch("src.config.slate.slate_data_dir", return_value=data_dir):
        yield data_dir


def _make_result(**overrides):
    """Build a minimal pipeline result dict."""
    base = {
        "task_id": "test-task-001",
        "task_slug": "test-app",
        "user_query": "Build a test application",
        "success": True,
        "tester_attempts": 1,
        "cycles": 3,
        "agent_signals": [],
        "llm_stats": {"model": "qwen3:4b", "calls": 5, "total_tokens": 2000},
        "current_model": "qwen3:4b",
        "target_filename": "test.html",
        "output_file": "out/test.html",
        "coding_mode": "full",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Journal tests
# ---------------------------------------------------------------------------

class TestJournalEntry:
    def test_extract_output_type_from_target_filename(self):
        from src.reflection.journal import _extract_output_type
        assert _extract_output_type({"target_filename": "report.pdf"}) == ".pdf"

    def test_extract_output_type_from_output_file(self):
        from src.reflection.journal import _extract_output_type
        assert _extract_output_type({"output_file": "out/app.html"}) == ".html"

    def test_extract_output_type_empty(self):
        from src.reflection.journal import _extract_output_type
        assert _extract_output_type({}) == ""

    def test_extract_output_type_no_extension(self):
        from src.reflection.journal import _extract_output_type
        assert _extract_output_type({"target_filename": "Makefile"}) == ""

    def test_classify_failure_success(self):
        from src.reflection.journal import _classify_failure
        assert _classify_failure({"success": True}) == "none"

    def test_classify_failure_tester_loop(self):
        from src.reflection.journal import _classify_failure
        assert _classify_failure({"success": False, "tester_attempts": 5}) == "tester_loop"

    def test_classify_failure_timeout(self):
        from src.reflection.journal import _classify_failure
        result = {"success": False, "tester_attempts": 1,
                  "agent_signals": [{"signal_type": "task_timeout"}]}
        assert _classify_failure(result) == "timeout"

    def test_classify_failure_exception(self):
        from src.reflection.journal import _classify_failure
        assert _classify_failure({"success": False, "tester_attempts": 1,
                                  "agent_signals": []}) == "exception"


class TestJournalAppendRead:
    def test_append_and_read_roundtrip(self, journal_dir):
        from src.reflection.journal import append_entry, read_entries
        result = _make_result()
        entry = append_entry(result, duration_s=42.5)

        assert entry.success is True
        assert entry.output_type == ".html"
        assert entry.model == "qwen3:4b"
        assert entry.duration_s == 42.5

        entries = read_entries(max_age_days=1)
        assert len(entries) == 1
        assert entries[0]["task_id"] == "test-task-001"
        assert entries[0]["output_type"] == ".html"

    def test_append_multiple(self, journal_dir):
        from src.reflection.journal import append_entry, read_entries
        for i in range(5):
            append_entry(_make_result(task_id=f"task-{i}"), duration_s=10.0)
        entries = read_entries()
        assert len(entries) == 5

    def test_max_entries_cap(self, journal_dir):
        from src.reflection.journal import append_entry, read_entries, JOURNAL_FILENAME
        from src.skills.file_skill import get_file_skill
        # Pre-populate with 500 entries
        fs = get_file_skill()
        journal = {"entries": [{"timestamp": time.time(), "task_id": f"old-{i}",
                                "success": True} for i in range(500)]}
        fs.write_json(JOURNAL_FILENAME, journal, str(journal_dir))

        # Add one more
        append_entry(_make_result(task_id="new-one"), duration_s=1.0)
        entries = read_entries(max_age_days=1)
        # All 501 are recent, but file is capped at 500
        data = fs.read_json(JOURNAL_FILENAME, str(journal_dir))
        assert len(data["entries"]) == 500
        assert data["entries"][-1]["task_id"] == "new-one"

    def test_read_entries_age_filter(self, journal_dir):
        from src.reflection.journal import append_entry, read_entries, JOURNAL_FILENAME
        from src.skills.file_skill import get_file_skill
        # Add an old entry directly
        fs = get_file_skill()
        old_entry = {"timestamp": time.time() - 86400 * 10, "task_id": "old",
                     "success": True}
        fs.write_json(JOURNAL_FILENAME, {"entries": [old_entry]}, str(journal_dir))

        # Add a recent one via append
        append_entry(_make_result(task_id="recent"), duration_s=1.0)

        entries = read_entries(max_age_days=7)
        assert len(entries) == 1
        assert entries[0]["task_id"] == "recent"

    def test_read_entries_empty_journal(self, journal_dir):
        from src.reflection.journal import read_entries
        entries = read_entries()
        assert entries == []

    def test_failure_entry(self, journal_dir):
        from src.reflection.journal import append_entry, read_entries
        result = _make_result(success=False, tester_attempts=5,
                              target_filename="report.pdf")
        entry = append_entry(result, duration_s=120.0)
        assert entry.success is False
        assert entry.failure_category == "tester_loop"
        assert entry.output_type == ".pdf"


# ---------------------------------------------------------------------------
# Engine tests
# ---------------------------------------------------------------------------

class TestRecurringFailureDetection:
    def test_detects_3_failures_same_type(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(3):
            append_entry(_make_result(
                task_id=f"pdf-fail-{i}",
                success=False,
                tester_attempts=1,
                target_filename=f"report{i}.pdf",
            ), duration_s=60.0)

        reflections = analyze()
        recurring = [r for r in reflections if r.category == "recurring_failure"]
        assert len(recurring) == 1
        assert ".pdf" in recurring[0].evidence

    def test_no_detection_below_threshold(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(2):
            append_entry(_make_result(
                task_id=f"pdf-fail-{i}",
                success=False,
                target_filename="report.pdf",
            ), duration_s=60.0)

        reflections = analyze()
        recurring = [r for r in reflections if r.category == "recurring_failure"]
        assert len(recurring) == 0

    def test_successes_not_counted(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(5):
            append_entry(_make_result(
                task_id=f"pdf-ok-{i}",
                success=True,
                target_filename="report.pdf",
            ), duration_s=30.0)

        reflections = analyze()
        recurring = [r for r in reflections if r.category == "recurring_failure"]
        assert len(recurring) == 0


class TestHighEffortDetection:
    def test_detects_high_iteration_average(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(4):
            append_entry(_make_result(
                task_id=f"html-{i}",
                tester_attempts=4,
                target_filename="app.html",
            ), duration_s=90.0)

        reflections = analyze()
        high_effort = [r for r in reflections if r.category == "high_effort"]
        assert len(high_effort) == 1
        assert "4.0" in high_effort[0].evidence

    def test_no_detection_below_average(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(3):
            append_entry(_make_result(
                task_id=f"html-{i}",
                tester_attempts=2,
                target_filename="app.html",
            ), duration_s=30.0)

        reflections = analyze()
        high_effort = [r for r in reflections if r.category == "high_effort"]
        assert len(high_effort) == 0


class TestRepeatedSignalDetection:
    def test_detects_repeated_knowledge_gap(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(3):
            append_entry(_make_result(
                task_id=f"sig-{i}",
                agent_signals=[{"signal_type": "knowledge_gap"}],
            ), duration_s=30.0)

        reflections = analyze()
        repeated = [r for r in reflections if r.category == "repeated_signal"]
        assert len(repeated) == 1
        assert "knowledge_gap" in repeated[0].evidence

    def test_ignores_task_signals(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(5):
            append_entry(_make_result(
                task_id=f"sig-{i}",
                agent_signals=[{"signal_type": "bad_llm_output"}],
            ), duration_s=30.0)

        reflections = analyze()
        repeated = [r for r in reflections if r.category == "repeated_signal"]
        assert len(repeated) == 0


class TestModelFailureDetection:
    def test_detects_high_failure_rate(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        for i in range(4):
            append_entry(_make_result(
                task_id=f"fail-{i}",
                success=False,
                tester_attempts=1,
                llm_stats={"model": "bad-model:1b"},
            ), duration_s=30.0)
        append_entry(_make_result(
            task_id="ok-1",
            success=True,
            llm_stats={"model": "bad-model:1b"},
        ), duration_s=30.0)

        reflections = analyze()
        model_issues = [r for r in reflections if r.category == "model_issue"]
        assert len(model_issues) == 1
        assert "bad-model:1b" in model_issues[0].evidence
        assert "80%" in model_issues[0].evidence

    def test_no_detection_below_threshold(self, engine_dir):
        from src.reflection.journal import append_entry
        from src.reflection.engine import analyze

        # 3 runs is below the 5 minimum
        for i in range(3):
            append_entry(_make_result(
                task_id=f"few-{i}",
                success=False,
                llm_stats={"model": "small-model:2b"},
            ), duration_s=30.0)

        reflections = analyze()
        model_issues = [r for r in reflections if r.category == "model_issue"]
        assert len(model_issues) == 0


class TestReflectionFormatting:
    def test_format_reflections(self):
        from src.reflection.engine import Reflection, format_reflections
        reflections = [
            Reflection(category="recurring_failure",
                       evidence="3 PDF failures",
                       suggestion="Use ReportLab"),
        ]
        text = format_reflections(reflections)
        assert "Active reflections" in text
        assert "recurring_failure" in text
        assert "Use ReportLab" in text

    def test_format_excludes_expired(self):
        from src.reflection.engine import Reflection, format_reflections
        expired = Reflection(
            category="old_issue",
            evidence="ancient problem",
            suggestion="fix it",
            created_at=time.time() - 86400 * 10,
            ttl_days=7,
        )
        assert expired.is_expired()
        text = format_reflections([expired])
        assert text == ""

    def test_format_empty_list(self):
        from src.reflection.engine import format_reflections
        assert format_reflections([]) == ""

    def test_analyze_empty_journal(self, engine_dir):
        from src.reflection.engine import analyze
        assert analyze() == []


# ---------------------------------------------------------------------------
# Loki context integration tests
# ---------------------------------------------------------------------------

class TestLokiContextIntegration:
    def test_build_context_with_reflections(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context([], [], [],
                             reflections_text="Active reflections:\n  - [test] something")
        assert "Active reflections" in ctx

    def test_build_context_without_reflections(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context([], [], [], reflections_text="")
        assert "Active reflections" not in ctx

    def test_build_context_reflections_after_other_sections(self):
        from src.api.loki_planner import _build_context
        ctx = _build_context(
            [{"role": "user", "content": "hello"}],
            ["note1"],
            [],
            reflections_text="Active reflections:\n  - [test] pattern",
        )
        # Reflections should come after notes
        notes_pos = ctx.index("Notes:")
        refl_pos = ctx.index("Active reflections")
        assert refl_pos > notes_pos
