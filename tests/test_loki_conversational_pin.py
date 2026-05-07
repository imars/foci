"""Tests for the conversational article pin (2026-05-07).

When Loki's reply mentions a specific article path from
loki-site/articles/news/, the runtime saves that path as the
"pinned article" for this session. On the next turn, a bare-pronoun
follow-up like "show me the text" gets the pinned path injected as
a planner note so the L1 routes to the right file instead of guessing.

Tests cover:
  * The path-extraction regex catches loki-site article paths and
    rejects unrelated paths
  * _scan_for_article_pin returns the LAST occurrence (so a reply
    that mentions multiple articles pins the latest one — usually
    the one the L1 just chose to highlight)
  * _maybe_pin_article doesn't update the pin when the reply has
    no article reference (preserves the prior pin)
  * Save / load / clear helpers round-trip correctly through mem
"""
from unittest.mock import MagicMock

import pytest


# ── Lightweight runtime stub ───────────────────────────────────────────────

@pytest.fixture
def runtime():
    """Build the smallest EventEmittingRuntime instance the pin
    helpers need: just a working _get_memory(). The full runtime
    boot is heavy (LLM provider pool + skill registries) and not
    relevant to these unit tests."""
    from src.api.runtime_wrapper import EventEmittingRuntime

    rt = EventEmittingRuntime.__new__(EventEmittingRuntime)
    # Minimal in-memory backing for _get_memory().
    storage = {}

    class _Mem:
        def get(self, key, default=None):
            return storage.get(key, default)
        def set(self, key, value):
            storage[key] = value

    rt._get_memory = lambda: _Mem()
    # _ctx_key is needed; copy the real implementation behavior.
    rt._ctx_key = lambda base, sid=None: f"{base}::{sid}" if sid else base
    return rt


# ── _ARTICLE_PATH_RE ───────────────────────────────────────────────────────

class TestArticlePathRegex:
    def setup_method(self):
        from src.api.runtime_wrapper import EventEmittingRuntime
        self.pat = EventEmittingRuntime._ARTICLE_PATH_RE

    def test_matches_canonical_path(self):
        assert self.pat.findall(
            "I read loki-site/articles/news/2026-05-06-loki-steady-state.md"
        ) == ["loki-site/articles/news/2026-05-06-loki-steady-state.md"]

    def test_matches_inside_prose(self):
        text = ("Per the article at "
                "loki-site/articles/news/2026-05-04-phase-3-streaming-works.md, "
                "streaming works.")
        assert self.pat.findall(text) == [
            "loki-site/articles/news/2026-05-04-phase-3-streaming-works.md"]

    def test_rejects_wrong_directory(self):
        # The c9553c93 / 380ba179 hallucinated path — must NOT match.
        assert self.pat.findall(
            "out/articles/loki_in_steady_state.md") == []

    def test_rejects_other_md_files(self):
        assert self.pat.findall("README.md and src/foo.md") == []

    def test_finds_multiple(self):
        text = ("See loki-site/articles/news/2026-05-04-a.md and "
                "loki-site/articles/news/2026-05-06-b.md")
        matches = self.pat.findall(text)
        assert len(matches) == 2

    def test_requires_date_prefix(self):
        # Without YYYY-MM-DD the pattern doesn't fire.
        assert self.pat.findall(
            "loki-site/articles/news/manifest.md") == []


# ── _scan_for_article_pin ──────────────────────────────────────────────────

class TestScanForArticlePin:
    def test_returns_none_on_empty(self, runtime):
        assert runtime._scan_for_article_pin("") is None
        assert runtime._scan_for_article_pin("", None) is None

    def test_returns_path_on_match(self, runtime):
        result = runtime._scan_for_article_pin(
            "Reading loki-site/articles/news/2026-05-06-foo.md")
        assert result == "loki-site/articles/news/2026-05-06-foo.md"

    def test_returns_last_occurrence(self, runtime):
        """Multiple paths in one reply: the LAST one wins. The L1 may
        list several articles, but the last one mentioned is usually
        the one being focused on."""
        result = runtime._scan_for_article_pin(
            "loki-site/articles/news/2026-05-04-old.md is the precursor "
            "to loki-site/articles/news/2026-05-06-new.md")
        assert result == "loki-site/articles/news/2026-05-06-new.md"

    def test_scans_multiple_text_args(self, runtime):
        """reply + last_result both scanned — last_result mention also
        pins. Lets a tool-result echo carry the pin even if the L1's
        prose reply doesn't."""
        result = runtime._scan_for_article_pin(
            "no path in reply",
            "tool result mentioned loki-site/articles/news/2026-05-06-x.md",
        )
        assert result == "loki-site/articles/news/2026-05-06-x.md"


# ── Save / load / clear ────────────────────────────────────────────────────

class TestPinPersistence:
    def test_save_and_load(self, runtime):
        runtime._save_pinned_article(
            "session-1",
            "loki-site/articles/news/2026-05-06-foo.md",
            "Foo Headline",
        )
        loaded = runtime._load_pinned_article("session-1")
        assert loaded == {
            "path": "loki-site/articles/news/2026-05-06-foo.md",
            "headline": "Foo Headline",
        }

    def test_load_default_is_none(self, runtime):
        assert runtime._load_pinned_article("nonexistent-session") is None

    def test_clear(self, runtime):
        runtime._save_pinned_article(
            "session-1", "loki-site/articles/news/2026-05-06-foo.md")
        runtime._clear_pinned_article("session-1")
        assert runtime._load_pinned_article("session-1") is None

    def test_per_session_isolation(self, runtime):
        runtime._save_pinned_article(
            "sess-A", "loki-site/articles/news/2026-05-06-a.md")
        runtime._save_pinned_article(
            "sess-B", "loki-site/articles/news/2026-05-06-b.md")
        assert runtime._load_pinned_article("sess-A")["path"].endswith("-a.md")
        assert runtime._load_pinned_article("sess-B")["path"].endswith("-b.md")


# ── _maybe_pin_article ─────────────────────────────────────────────────────

class TestMaybePinArticle:
    def test_pins_when_path_in_reply(self, runtime):
        runtime._maybe_pin_article(
            "sess",
            reply="The article at loki-site/articles/news/2026-05-06-x.md says hi.",
            last_result=None,
        )
        pin = runtime._load_pinned_article("sess")
        assert pin is not None
        assert pin["path"] == "loki-site/articles/news/2026-05-06-x.md"

    def test_keeps_prior_pin_when_no_match(self, runtime):
        """Critical: a turn with no article reference must NOT clear
        the pin. The user's next bare-pronoun follow-up still needs it."""
        runtime._save_pinned_article(
            "sess", "loki-site/articles/news/2026-05-06-x.md", "Old Headline")
        runtime._maybe_pin_article(
            "sess",
            reply="Just a chat reply with no article mention.",
            last_result=None,
        )
        pin = runtime._load_pinned_article("sess")
        assert pin is not None
        assert pin["path"] == "loki-site/articles/news/2026-05-06-x.md"

    def test_overwrites_when_new_article_mentioned(self, runtime):
        runtime._save_pinned_article(
            "sess", "loki-site/articles/news/2026-05-04-old.md", "Old")
        runtime._maybe_pin_article(
            "sess",
            reply="See loki-site/articles/news/2026-05-06-new.md instead.",
            last_result=None,
        )
        pin = runtime._load_pinned_article("sess")
        assert pin["path"].endswith("-new.md")
