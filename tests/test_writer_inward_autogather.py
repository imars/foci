"""Tests for the writer-pipeline inward auto-gathering path.

This covers the gap that PR #363 left: publisher pre-seeds
context_sources, but the `loki_prompt → writer` route (weekly op-ed
cron, ad-hoc /api/tasks submissions) goes through the planner into
`WriterService.draft()` with no pre-seeded grounding. When the voice
classifies the content type as factual (op-ed / dispatch / editorial)
and the task names internal Foci topics, the writer should
auto-gather git commits + referenced design-doc files and route them
through the existing fact-check loop at the tighter 0.70 threshold.

Tests pin:

* `build_inward_corpus` parses the git-log `\x1f`/`\x1e` format and
  loads referenced file paths (same fixtures as
  test_publisher_grounding).
* `WriterService._auto_inward_corpus` gates on internal-vocabulary /
  referenced paths — an outward prompt stays empty.
* `_single_draft` merges inward + web sources when both are
  available; uses inward-only when no web research.
* Pre-seeded `context_sources` is never overwritten by auto-gather
  (publisher path regression guard).
* Auto-inward tightens the fact-coverage threshold to 0.70.
* Non-factual content types skip auto-gather entirely.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agents import inward_corpus
from src.agents.inward_corpus import (
    build_inward_corpus,
    has_inward_vocabulary,
    has_referenced_paths,
)
from src.agents.writer_pipeline import (
    WriterRequest,
    WriterService,
    INWARD_FACT_COVERAGE_THRESHOLD,
)


# ── Fixtures ───────────────────────────────────────────────────────────


# Same layout test_publisher_grounding.py uses.
_GIT_LOG_SAMPLE = (
    "cf9e426f2f15abc\x1ffix(routing): audit + forward pinned state "
    "through non-fix-turn paths (#350)\x1f2026-04-19\x1fThe routing "
    "audit found that fix-turn paths dropped task_slug at the "
    "second hop. This patch pins it end-to-end.\x1e"
    "898cb98a6680def\x1fdocs(design): Heimdall v0.1 — unified "
    "channel surface (#357)\x1f2026-04-20\x1fIntroduces Heimdall, "
    "a routing layer that presents every channel (email, web, "
    "terminal) as the same first-class surface to the assistant.\x1e"
)


def _git_shell_ok(cmd: str, **_):
    if cmd.startswith("git log"):
        return {"exit_code": 0, "stdout": _GIT_LOG_SAMPLE, "stderr": ""}
    return {"exit_code": 0, "stdout": "", "stderr": ""}


def _git_shell_empty(cmd: str, **_):
    return {"exit_code": 0, "stdout": "", "stderr": ""}


# ── build_inward_corpus (shared helper) ────────────────────────────────


def test_build_inward_corpus_parses_commits(tmp_path):
    corpus = build_inward_corpus(
        tmp_path, scan_texts=(), shell=_git_shell_ok,
    )
    commits = [s for s in corpus if s["url"].startswith("commit:")]
    assert len(commits) == 2

    pr350 = next(c for c in commits if "#350" in c["title"])
    assert pr350["url"] == "commit:cf9e426f2f15"
    assert pr350["date"] == "2026-04-19"
    assert "task_slug" in pr350["snippet"]


def test_build_inward_corpus_loads_referenced_files(tmp_path):
    (tmp_path / "docs" / "design").mkdir(parents=True)
    (tmp_path / "docs" / "design" / "valhalla.md").write_text(
        "# Valhalla\n\nA federation of Loki nodes."
    )
    corpus = build_inward_corpus(
        tmp_path,
        scan_texts=("See docs/design/valhalla.md for details.",),
        shell=_git_shell_ok,
    )
    files = [s for s in corpus if s["url"].startswith("file:")]
    assert len(files) == 1
    assert files[0]["title"] == "docs/design/valhalla.md"
    assert "federation" in files[0]["snippet"]


def test_build_inward_corpus_ignores_missing_files(tmp_path):
    corpus = build_inward_corpus(
        tmp_path,
        scan_texts=("See docs/design/does-not-exist.md for details.",),
        shell=_git_shell_ok,
    )
    assert all(s["url"].startswith("commit:") for s in corpus)


def test_has_inward_vocabulary_matches_internal_names():
    assert has_inward_vocabulary("Write about the self_modify pipeline")
    assert has_inward_vocabulary("An op-ed on Heimdall v0.1")
    assert has_inward_vocabulary("How loki routes proactivity")
    assert not has_inward_vocabulary("Write an op-ed on GPU supply chains")


def test_has_referenced_paths_catches_doc_paths():
    assert has_referenced_paths("see docs/design/valhalla.md")
    assert has_referenced_paths("look at src/agents/writer_pipeline.py")
    assert not has_referenced_paths("write about GPUs")


# ── _auto_inward_corpus gating ─────────────────────────────────────────


def _make_voice(factual_types=("op-ed", "dispatch", "editorial")):
    v = MagicMock()
    v.name = "loki"
    v.display_name = "Loki"
    v.is_factual.side_effect = lambda ct: ct in factual_types
    return v


def test_auto_inward_corpus_gates_out_outward_tasks(tmp_path):
    svc = WriterService(llm=MagicMock(), writer_agent=MagicMock())
    voice = _make_voice()
    req = WriterRequest(
        task="Write an op-ed about global GPU supply shortages",
        content_type="op-ed",
    )
    # Even with commits available, outward topics must not pull in
    # unrelated inward grounding.
    with patch.object(svc, "_find_repo_root", return_value=tmp_path), \
         patch.object(inward_corpus, "build_inward_corpus") as build:
        corpus = svc._auto_inward_corpus(req, voice)
    assert corpus == []
    build.assert_not_called()  # gate fires before the shell call


def test_auto_inward_corpus_fires_for_internal_vocab(tmp_path):
    svc = WriterService(llm=MagicMock(), writer_agent=MagicMock())
    voice = _make_voice()
    req = WriterRequest(
        task="Write an op-ed about the self_modify pipeline",
        content_type="op-ed",
    )
    with patch.object(svc, "_find_repo_root", return_value=tmp_path), \
         patch.object(inward_corpus, "build_inward_corpus",
                      return_value=[
                          {"title": "t", "url": "commit:abc",
                           "snippet": "s", "date": "2026-04-20"},
                      ]) as build:
        corpus = svc._auto_inward_corpus(req, voice)
    build.assert_called_once()
    assert len(corpus) == 1


def test_auto_inward_corpus_fires_for_referenced_paths(tmp_path):
    svc = WriterService(llm=MagicMock(), writer_agent=MagicMock())
    voice = _make_voice()
    # No inward vocabulary, but a referenced doc path still triggers.
    req = WriterRequest(
        task="Summarize the thinking in docs/design/valhalla.md",
        content_type="op-ed",
    )
    with patch.object(svc, "_find_repo_root", return_value=tmp_path), \
         patch.object(inward_corpus, "build_inward_corpus",
                      return_value=[
                          {"title": "t", "url": "commit:abc",
                           "snippet": "s", "date": ""},
                      ]) as build:
        svc._auto_inward_corpus(req, voice)
    build.assert_called_once()


def test_auto_inward_corpus_returns_empty_when_corpus_empty(tmp_path):
    svc = WriterService(llm=MagicMock(), writer_agent=MagicMock())
    voice = _make_voice()
    req = WriterRequest(
        task="Write an op-ed about self_modify",
        content_type="op-ed",
    )
    with patch.object(svc, "_find_repo_root", return_value=tmp_path), \
         patch.object(inward_corpus, "build_inward_corpus",
                      return_value=[]):
        corpus = svc._auto_inward_corpus(req, voice)
    assert corpus == []


# ── _single_draft integration ──────────────────────────────────────────


def _bare_svc():
    """Writer service wired with stubs so `_single_draft` runs end-to-end
    without touching real LLMs, embeddings, or voice files."""
    agent = MagicMock()
    agent.invoke.return_value = "# Title\nBy Loki\n\nBody about self_modify."
    svc = WriterService(llm=MagicMock(), writer_agent=agent)
    # No voice embeddings — skips the plagiarism / off-voice block.
    svc._get_voice_embeddings = lambda voice: None  # type: ignore
    svc._load_identity = lambda voice: "identity"  # type: ignore
    return svc


def _patch_voice(svc, factual=True):
    voice = _make_voice(
        factual_types=("op-ed", "dispatch", "editorial") if factual
        else ())
    voice.identity_files = ()
    voice.style_guide_path = None
    voice.tuning_forks_path = None
    voice.bylined_types = set()
    voice.burned_phrases = ()
    voice.burned_topics = ()
    voice.is_bylined = lambda ct: False
    voice.byline = lambda today_iso: ""
    return voice


def _run_single_draft(svc, req, voice, *, auto_inward=None,
                      research=None, shell_stub=_git_shell_ok,
                      tmp_repo=None):
    """Invoke `_single_draft` with aggressive mocking and return
    (result, captured_sources_passed_to_draft_prompt)."""
    captured = {"sources": None}

    def fake_research(self, req_, voice_, llm_, identity_, style_):
        if research is not None:
            return research
        return "", [], "", ""

    # Stub research_brief so we don't touch the network
    with patch.object(svc, "_research_brief",
                      lambda *a, **k: research or ("", [], "", "")), \
         patch.object(
             WriterService, "_find_repo_root",
             lambda start=None: tmp_repo) if tmp_repo else _NullCtx(), \
         patch.object(inward_corpus, "build_inward_corpus",
                      return_value=auto_inward or []), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
        captured["sources"] = result.sources
    return result, captured


class _NullCtx:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def test_pre_seeded_context_sources_bypass_auto_gather():
    """Publisher-routed calls set context_sources. The writer must
    honor them verbatim and NOT auto-gather (regression guard on #363)."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    pre_seeded = [{
        "title": "pre", "url": "commit:pre123", "snippet": "p", "date": "",
    }]
    req = WriterRequest(
        task="Write about self_modify",
        content_type="op-ed",
        context_sources=pre_seeded,
        context_subject="x", context_angle="y",
    )
    # If auto-gather ran it would add two commits from the sample.
    with patch.object(inward_corpus, "build_inward_corpus") as build, \
         patch.object(svc, "_research_brief",
                      return_value=("", [], "", "")), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
    build.assert_not_called()
    assert result.sources == pre_seeded


def test_auto_gather_fires_for_internal_task(tmp_path):
    """The core new behavior: no context_sources + factual + internal
    task → corpus pulled in, exposed on the result."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    req = WriterRequest(
        task="Write an op-ed about the self_modify pipeline",
        content_type="op-ed",
        research_enabled=False,  # inward-only
    )
    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_ok), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
    # Two commits from the stubbed git log output, zero files.
    assert len(result.sources) == 2
    assert all(s["url"].startswith("commit:") for s in result.sources)


def test_outward_task_without_internal_vocab_skips_auto_gather(tmp_path):
    """Regression guard: an op-ed on external news must not suddenly
    get grounded against unrelated internal commits."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    req = WriterRequest(
        task="Write an op-ed on GPU supply shortages",
        content_type="op-ed",
        research_enabled=False,
    )
    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_ok), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
    assert result.sources == []


def test_non_factual_content_type_skips_auto_gather(tmp_path):
    """Content types the voice doesn't classify factual (e.g. a
    showcase blurb or note) must not trigger grounding — even when
    the task names internal topics."""
    svc = _bare_svc()
    voice = _patch_voice(svc, factual=False)
    req = WriterRequest(
        task="Draft a showcase blurb about the self_modify pipeline",
        content_type="showcase",
        research_enabled=False,
    )
    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_ok), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
    assert result.sources == []


def test_auto_gather_tightens_fact_coverage_threshold(tmp_path):
    """When auto-gather fires, the coverage loop should use
    INWARD_FACT_COVERAGE_THRESHOLD (0.70) rather than the default 0.40."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    # Draft text has plenty of unsupported specifics so the threshold
    # gate decides whether to force a rewrite.
    draft_text = (
        "# Title\nBy Loki\n\n"
        "Two months of IRC logs, eight servers in Reykjavik, "
        "Singapore, and Buenos Aires, six of eleven calls, and "
        "the self_modify pipeline at 02:17 UTC."
    )
    svc._writer_agent.invoke.return_value = draft_text
    req = WriterRequest(
        task="Op-ed about the self_modify pipeline",
        content_type="op-ed",
        research_enabled=False,
    )

    seen_thresholds = []
    real_fact_rewrite = svc._fact_rewrite

    def spy_fact_rewrite(req_, voice_, llm_, final_, sources_,
                         unsupported_, *, supported_n, specifics_n):
        seen_thresholds.append(
            (req_.fact_coverage_threshold, supported_n, specifics_n))
        return None  # decline to rewrite; test only cares about trigger

    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_ok), \
         patch.object(svc, "_fact_rewrite", side_effect=spy_fact_rewrite), \
         patch("src.voices.resolve_voice", return_value=voice):
        svc._single_draft(req)

    # _fact_rewrite only gets called when coverage is below threshold.
    # With 0.40 this draft would pass; at 0.70 it should trip.
    assert len(seen_thresholds) == 1, (
        "_fact_rewrite was not triggered — threshold did not tighten"
    )


def test_auto_inward_and_web_merge(tmp_path):
    """When both web research and auto-inward produce sources,
    they must both end up in the haystack visible to the LLM and
    the coverage check."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    web_sources = [
        {"title": "web1", "url": "https://example.com/a",
         "snippet": "web body", "date": "2026-04-20"},
    ]
    req = WriterRequest(
        task="Op-ed about the self_modify pipeline",
        content_type="op-ed",
        research_enabled=True,
    )
    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_ok), \
         patch.object(svc, "_research_brief",
                      return_value=("web-block", web_sources,
                                    "s", "a")), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)

    urls = {s["url"] for s in result.sources}
    assert "https://example.com/a" in urls
    # Both sample commits from the git-log stub.
    assert "commit:cf9e426f2f15" in urls
    assert "commit:898cb98a6680" in urls


def test_auto_gather_skipped_when_corpus_below_floor(tmp_path):
    """If build_inward_corpus returns zero entries (no commits, no
    referenced files), the writer falls through to the empty-sources
    path — no inward provenance block is rendered."""
    svc = _bare_svc()
    voice = _patch_voice(svc)
    req = WriterRequest(
        task="Op-ed about self_modify",
        content_type="op-ed",
        research_enabled=False,
    )
    with patch.object(WriterService, "_find_repo_root",
                      staticmethod(lambda start=None: tmp_path)), \
         patch("src.agents.publisher._shell",
               side_effect=_git_shell_empty), \
         patch("src.voices.resolve_voice", return_value=voice):
        result = svc._single_draft(req)
    assert result.sources == []
