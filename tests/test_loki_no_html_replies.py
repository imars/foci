"""Tests for the no-HTML-in-replies hardening (2026-05-07).

Failure mode (session 93e8c85d):
  User: "Please show me the text of your most recent article."
  Loki reads the article successfully (19/19 lines from the right
  path — the conversational pin from PR #512 worked).
  Reply: "Here's the text from my most recent article,
    <a href='https://loki-site/articles/news/2026-05-06-...md'>
    Loki in steady state: May 2026</a>."

Three problems in one reply:
  1. HTML markup in plain-text chat reply (the `<a>` tag).
  2. Fabricated URL — `loki-site/` is a repo directory, not a domain.
  3. Article body elided in favor of a link.

Fixes pinned by these tests:
  * CORE_PROMPT now explicitly forbids HTML in replies and warns
    against the loki-site→domain fabrication
  * OWN_WORK_INQUIRY_GUIDANCE now says: when read_file returned
    content, INCLUDE the content; do NOT link to the file
  * _sanitize_reply_html strips stray `<a>` and other HTML tags
    from the planner's reply before downstream processing
    (defense-in-depth — the prompt should make the L1 behave, but
    if it doesn't, the runtime catches it)
"""
import pytest

from src.api.loki_planner import (
    CORE_PROMPT,
    OWN_WORK_INQUIRY_GUIDANCE,
    _sanitize_reply_html,
)


# ── Prompt-side guidance ────────────────────────────────────────────────────

class TestPromptGuidance:
    def test_core_prompt_forbids_html(self):
        text = CORE_PROMPT
        assert "PLAIN MARKDOWN" in text or "no HTML" in text.lower(), (
            "CORE_PROMPT must explicitly forbid HTML in replies")
        # Must specifically call out <a href=...>
        assert "<a href=" in text, (
            "CORE_PROMPT must call out <a href=...> as forbidden — "
            "this was the observed failure mode in session 93e8c85d")

    def test_core_prompt_warns_against_loki_site_url(self):
        """The L1 confected `https://loki-site/...` from a repo path.
        CORE_PROMPT must warn against this so the model doesn't
        invent a non-existent domain again."""
        assert "loki-site" in CORE_PROMPT
        assert ("not a domain" in CORE_PROMPT
                or "directory in this repo" in CORE_PROMPT)

    def test_own_work_guidance_says_include_content(self):
        """OWN_WORK_INQUIRY_GUIDANCE must instruct the L1 to INCLUDE
        the article content when read, not link to it."""
        text = OWN_WORK_INQUIRY_GUIDANCE
        # Must mention TEXT/BODY/CONTENTS (the failing prompts)
        assert "TEXT" in text or "BODY" in text or "CONTENTS" in text
        # Must explicitly say "do not link"
        assert "Do NOT" in text and ("link" in text.lower()
                                     or "<a href=" in text)


# ── _sanitize_reply_html ────────────────────────────────────────────────────

class TestSanitizeReplyHtml:
    def test_idempotent_on_plain_text(self):
        assert _sanitize_reply_html("plain text") == "plain text"

    def test_idempotent_on_markdown(self):
        md = "# Heading\n\n**bold** and *italic* and `code`."
        assert _sanitize_reply_html(md) == md

    def test_strips_a_tag_keeps_inner_text(self):
        """The exact failure from session 93e8c85d."""
        bad = (
            "Here's the text from my most recent article, "
            "<a href='https://loki-site/articles/news/2026-05-06-foo.md'>"
            "Loki in steady state: May 2026</a>."
        )
        cleaned = _sanitize_reply_html(bad)
        assert "<a href" not in cleaned
        assert "</a>" not in cleaned
        assert "Loki in steady state: May 2026" in cleaned
        assert "https://loki-site" not in cleaned

    def test_strips_a_tag_double_quotes(self):
        bad = '<a href="https://example.com">click</a>'
        cleaned = _sanitize_reply_html(bad)
        assert cleaned == "click"

    def test_strips_a_tag_with_extra_attrs(self):
        bad = '<a href="x" target="_blank" class="link">label</a>'
        assert _sanitize_reply_html(bad) == "label"

    def test_strips_div_tags(self):
        assert _sanitize_reply_html(
            "<div>hello world</div>") == "hello world"

    def test_strips_span_tags(self):
        assert _sanitize_reply_html(
            "text <span>inside</span> more") == "text inside more"

    def test_strips_br(self):
        assert _sanitize_reply_html(
            "line one<br>line two") == "line oneline two"

    def test_strips_self_closing_br(self):
        assert _sanitize_reply_html(
            "line one<br/>line two") == "line oneline two"

    def test_empty_input(self):
        assert _sanitize_reply_html("") == ""
        assert _sanitize_reply_html(None) is None

    def test_no_html_short_circuits(self):
        """Performance: if there's no `<` in the input, the regex
        engine never runs. Mostly a sanity check."""
        text = "no tags " * 200
        assert _sanitize_reply_html(text) == text

    def test_idempotent(self):
        """Sanitizing twice yields the same result as sanitizing once."""
        bad = (
            "Article: <a href='https://x'>Title</a> and "
            "<div>note</div>."
        )
        once = _sanitize_reply_html(bad)
        twice = _sanitize_reply_html(once)
        assert once == twice

    def test_multiple_links(self):
        bad = (
            "<a href='x'>one</a> and <a href='y'>two</a> "
            "and <a href='z'>three</a>"
        )
        cleaned = _sanitize_reply_html(bad)
        assert cleaned == "one and two and three"

    def test_link_with_inner_markup(self):
        """An `<a>` whose label includes nested markdown/text — the
        full label survives, just the wrapper goes."""
        bad = "<a href='x'>**bold label**</a>"
        assert _sanitize_reply_html(bad) == "**bold label**"

    def test_strips_attributeless_a_tag(self):
        """Edge case: `<a>label</a>` with no attributes. Defense for
        future L1 output even though the typical failing case has href."""
        bad = "<a>label</a>"
        assert _sanitize_reply_html(bad) == "label"

    @pytest.mark.parametrize("tag", [
        "script", "style", "iframe", "form", "input",
        "textarea", "noscript", "embed", "object", "svg",
    ])
    def test_strips_security_sensitive_tags(self, tag):
        """Defense-in-depth: tags that downstream renderers might
        execute or treat specially (script, iframe, form, etc.) are
        stripped even if the L1 somehow emits them. Inner text
        (which is plain prose — no semantic value to a user) survives."""
        bad = f"<{tag}>nested content</{tag}>"
        cleaned = _sanitize_reply_html(bad)
        assert f"<{tag}" not in cleaned.lower()
        assert f"</{tag}" not in cleaned.lower()
        assert "nested content" in cleaned

    def test_strips_uppercase_tags(self):
        """Case-insensitive: <SCRIPT>, <Div>, etc. all caught."""
        bad = "<SCRIPT>alert(1)</SCRIPT> <DIV>x</DIV>"
        cleaned = _sanitize_reply_html(bad)
        assert "<" not in cleaned

    def test_preserves_markdown_links(self):
        """Markdown link syntax is NOT HTML — the sanitizer must not
        touch it."""
        md = "See [the docs](https://example.com) for details."
        assert _sanitize_reply_html(md) == md


# ── _finalize wires sanitizer into the plan output ─────────────────────────

class TestFinalizeAppliesSanitizer:
    def test_finalize_strips_html_from_reply(self, monkeypatch):
        from src.api.loki_planner import _finalize, LokiActionPlan, _Telemetry
        import time

        plan = LokiActionPlan(
            reply="Read it: <a href='https://loki-site/x.md'>The Article</a>."
        )
        # Stub out the rest of _finalize's deps.
        tel = _Telemetry(t_start=time.perf_counter(), voice_label="test")
        monkeypatch.setattr(
            "src.api.loki_planner._maybe_apply_preference",
            lambda p, llm, q, slug: p,
        )
        monkeypatch.setattr(
            "src.api.loki_planner._stamp",
            lambda p, slug: p,
        )
        monkeypatch.setattr(
            "src.api.loki_planner._emit_planner_timing",
            lambda tel: None,
        )

        result = _finalize(
            plan, llm=None, user_prompt="show me",
            last_successful_slug=None, tel=tel)
        assert "<a href" not in result.reply
        assert "The Article" in result.reply
