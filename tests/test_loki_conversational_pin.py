"""Tests for the conversational path pin (2026-05-07).

When Loki's reply mentions a specific local file path, the runtime
saves that path as the "pinned path" for this session. On the next
turn, a bare-pronoun follow-up like "show me the text" / "what does
it say" / "open it" gets the pin injected as a planner note so the
L1 routes to the right file instead of guessing.

GENERAL across project file types — covers articles, source code,
configs, tests, research reports, and any other file that matches
loki_planner._FILE_PATH_RE (the same allowlist the researcher-redirect
guard uses).

Tests cover:
  * Path-extraction reuses _FILE_PATH_RE — articles AND source files
    AND configs AND tests all pin
  * Wrong-directory paths rejected (consistent with researcher guard)
  * _scan_for_path_pin returns the LAST occurrence so multi-mention
    replies pin the latest reference
  * _maybe_pin_path doesn't update on no-match (preserves prior pin)
  * Save / load / clear helpers round-trip per session
"""
import pytest


# ── Lightweight runtime fixture ────────────────────────────────────────────

@pytest.fixture
def runtime():
    """Build the smallest EventEmittingRuntime instance the pin
    helpers need: just _get_memory() and _ctx_key. Full runtime boot
    pulls in LLM provider pool + skill registries which are irrelevant
    for these unit tests."""
    from src.api.runtime_wrapper import EventEmittingRuntime

    rt = EventEmittingRuntime.__new__(EventEmittingRuntime)
    storage = {}

    class _Mem:
        def get(self, key, default=None):
            return storage.get(key, default)
        def set(self, key, value):
            storage[key] = value

    rt._get_memory = lambda: _Mem()
    rt._ctx_key = lambda base, sid=None: f"{base}::{sid}" if sid else base
    return rt


# ── _scan_for_path_pin: general path types ─────────────────────────────────

class TestScanForPathPin:
    @pytest.mark.parametrize("text,expected", [
        # Articles (loki-site/articles/news/)
        ("I read loki-site/articles/news/2026-05-06-foo.md and...",
         "loki-site/articles/news/2026-05-06-foo.md"),
        # Source code
        ("Look at src/api/loki_planner.py for the routing logic.",
         "src/api/loki_planner.py"),
        # Tests
        ("The pin is tested in tests/test_loki_conversational_pin.py.",
         "tests/test_loki_conversational_pin.py"),
        # Config
        ("Updated config/model_priority.yaml with grok-4.3.",
         "config/model_priority.yaml"),
        # Docs
        ("See docs/architecture.md for the full picture.",
         "docs/architecture.md"),
        # Research reports
        ("Audit out/loki/research_reports/2026-05-04.yaml first.",
         "out/loki/research_reports/2026-05-04.yaml"),
        # Scripts
        ("Run scripts/regression_session.py to reproduce.",
         "scripts/regression_session.py"),
    ])
    def test_general_path_types_pin(self, runtime, text, expected):
        result = runtime._scan_for_path_pin(text)
        assert result == expected, (
            f"expected to pin {expected!r}, got {result!r}")

    def test_returns_none_on_empty(self, runtime):
        assert runtime._scan_for_path_pin("") is None
        assert runtime._scan_for_path_pin("", None) is None

    def test_returns_none_when_no_match(self, runtime):
        # No path-like reference at all.
        assert runtime._scan_for_path_pin(
            "I don't know the answer to that.") is None

    def test_rejects_unscoped_paths(self, runtime):
        """Paths outside the allowlist (e.g. /etc/, ~/, random) should
        NOT pin — keeps the runtime from latching onto noise."""
        # The c9553c93/380ba179 hallucinated path was at out/articles/
        # which IS in the allowlist (out/), but the file extension and
        # subpath shape don't match the regex. We test a few unscoped
        # cases here.
        assert runtime._scan_for_path_pin(
            "the file at /etc/passwd") is None
        assert runtime._scan_for_path_pin(
            "see ~/.bashrc") is None
        assert runtime._scan_for_path_pin(
            "README.md is at the root") is None  # no dir prefix

    def test_returns_last_occurrence(self, runtime):
        """Multiple paths in one reply: the LAST one wins. The L1's
        usual pattern is to mention prior context first, then focus
        on what's currently relevant — so the last mention is the
        most likely antecedent for a bare-pronoun follow-up."""
        result = runtime._scan_for_path_pin(
            "src/api/loki_planner.py is referenced in "
            "tests/test_loki_grounding_followup.py")
        assert result == "tests/test_loki_grounding_followup.py"

    def test_scans_multiple_text_args(self, runtime):
        """reply + last_result both scanned — last_result mention also
        pins. Lets a tool-result echo carry the pin even if the L1's
        prose reply doesn't."""
        result = runtime._scan_for_path_pin(
            "no path in reply",
            "tool result: src/utils/helper.py:42",
        )
        assert result == "src/utils/helper.py"


# ── Save / load / clear ────────────────────────────────────────────────────

class TestPinPersistence:
    def test_save_and_load(self, runtime):
        runtime._save_pinned_path(
            "session-1", "src/api/loki_planner.py", "the planner module")
        loaded = runtime._load_pinned_path("session-1")
        assert loaded == {
            "path": "src/api/loki_planner.py",
            "headline": "the planner module",
        }

    def test_load_default_is_none(self, runtime):
        assert runtime._load_pinned_path("nonexistent-session") is None

    def test_clear(self, runtime):
        runtime._save_pinned_path(
            "session-1", "src/api/foo.py")
        runtime._clear_pinned_path("session-1")
        assert runtime._load_pinned_path("session-1") is None

    def test_per_session_isolation(self, runtime):
        runtime._save_pinned_path(
            "sess-A", "loki-site/articles/news/2026-05-06-a.md")
        runtime._save_pinned_path(
            "sess-B", "src/api/runtime_wrapper.py")
        a = runtime._load_pinned_path("sess-A")
        b = runtime._load_pinned_path("sess-B")
        assert a["path"].endswith("-a.md")
        assert b["path"] == "src/api/runtime_wrapper.py"


# ── _maybe_pin_path ────────────────────────────────────────────────────────

class TestMaybePinPath:
    def test_pins_article(self, runtime):
        runtime._maybe_pin_path(
            "sess",
            reply="Reading loki-site/articles/news/2026-05-06-foo.md...",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin is not None
        assert pin["path"].endswith("loki-site/articles/news/2026-05-06-foo.md")

    def test_pins_source_file(self, runtime):
        """Critical: NOT specialised to articles. Source code paths
        also pin so 'show me the code' follow-ups work."""
        runtime._maybe_pin_path(
            "sess",
            reply="The routing lives in src/api/loki_planner.py.",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin is not None
        assert pin["path"] == "src/api/loki_planner.py"

    def test_pins_config_file(self, runtime):
        runtime._maybe_pin_path(
            "sess",
            reply="Check config/model_priority.yaml for the chain.",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin is not None
        assert pin["path"] == "config/model_priority.yaml"

    def test_keeps_prior_pin_when_no_match(self, runtime):
        """Critical: a turn with no path reference must NOT clear
        the pin. The user's next bare-pronoun follow-up still needs it."""
        runtime._save_pinned_path(
            "sess", "src/api/loki_planner.py", "Old")
        runtime._maybe_pin_path(
            "sess",
            reply="Just a chat reply with no path mention.",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin is not None
        assert pin["path"] == "src/api/loki_planner.py"

    def test_overwrites_when_new_path_mentioned(self, runtime):
        runtime._save_pinned_path(
            "sess", "src/api/old.py", "Old")
        runtime._maybe_pin_path(
            "sess",
            reply="Actually you want src/api/new.py instead.",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin["path"] == "src/api/new.py"

    def test_cross_type_pin_swap(self, runtime):
        """Discuss an article, then a source file: pin updates to the
        source file. No special handling for path 'kind'."""
        runtime._maybe_pin_path(
            "sess",
            reply="Read loki-site/articles/news/2026-05-06-foo.md.",
            last_result=None,
        )
        runtime._maybe_pin_path(
            "sess",
            reply="The bug is in src/api/runtime_wrapper.py line 42.",
            last_result=None,
        )
        pin = runtime._load_pinned_path("sess")
        assert pin["path"] == "src/api/runtime_wrapper.py"
