"""Tests for the inward-grounding path added to PublisherAgent.

Covers the 2026-04-20 incident: inward dispatches had no fact-check
corpus, so the writer could invent commit-shaped details without
triggering the coverage loop. PR #363 wires a git-log + design-doc
corpus into WriterRequest.context_sources and tightens the
threshold for inward pieces.

These tests pin:
  * _build_inward_corpus parses commit records and loads referenced
    doc files
  * _looks_inward correctly flags branded subjects
  * _draft_and_write passes context_sources + threshold=0.70 for
    inward subjects
  * branded "outside" subjects get reclassified to inward
  * creative categories (Submission / Parody) opt out of grounding
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agents.publisher import PublisherAgent, Subject


# ── Helpers ────────────────────────────────────────────────────────────


def _make_repo(tmp_path: Path) -> Path:
    """Minimal layout the publisher expects."""
    (tmp_path / "loki-site" / "articles" / "news").mkdir(parents=True)
    (tmp_path / "loki-site" / "VOICE.md").write_text("# voice\n")
    scripts = tmp_path / "loki-site" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "deploy-site.sh").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "docs" / "design").mkdir(parents=True)
    return tmp_path


def _shell_ok(_cmd: str, **_):
    return {"exit_code": 0, "stdout": "", "stderr": ""}


# Realistic git-log output matching the --format string in
# _build_inward_corpus: "%H%x1f%s%x1f%cs%x1f%b%x1e".
#   \x1f = field separator, \x1e = record separator.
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


def _git_shell(cmd: str, **_):
    if cmd.startswith("git log"):
        return {"exit_code": 0, "stdout": _GIT_LOG_SAMPLE, "stderr": ""}
    return _shell_ok(cmd)


# ── _looks_inward ──────────────────────────────────────────────────────


@pytest.mark.parametrize("field,expected", [
    ({"title": "Valhalla drafts its federation"}, True),
    ({"title": "Heimdall v0.1 ships"}, True),
    ({"slug": "loki-scheduler-update"}, True),
    ({"angle": "how the self_modify pipeline stays supervised"}, True),
    ({"category": "AGI Watch"}, False),
    ({"title": "Google announces Gemini Ultra"}, False),
    ({"title": "A new algorithm for key-value cache quantization"}, False),
])
def test_looks_inward_brand_vocabulary(tmp_path, field, expected):
    repo = _make_repo(tmp_path)
    agent = PublisherAgent(repo_root=repo, llm=MagicMock())
    subject = Subject(
        slug=field.get("slug", "x"),
        kind="headliner",
        category=field.get("category", "c"),
        title=field.get("title", "t"),
        angle=field.get("angle", ""),
        source="outside",
    )
    assert agent._looks_inward(subject) is expected


# ── _build_inward_corpus ───────────────────────────────────────────────


def test_build_inward_corpus_parses_commits(tmp_path):
    repo = _make_repo(tmp_path)
    agent = PublisherAgent(repo_root=repo, llm=MagicMock())
    subject = Subject(
        slug="x", kind="headliner", category="Design",
        title="Recent routing work",
        angle="A survey of the last day's commits",
        source="inward",
    )
    with patch("src.agents.publisher._shell", side_effect=_git_shell):
        corpus = agent._build_inward_corpus(subject)

    # Two commits in the sample → two sources.
    commits = [s for s in corpus if s["url"].startswith("commit:")]
    assert len(commits) == 2

    pr350 = next(c for c in commits if "#350" in c["title"])
    assert pr350["url"] == "commit:cf9e426f2f15"  # 12-char short sha
    assert pr350["date"] == "2026-04-19"
    assert "task_slug" in pr350["snippet"]

    pr357 = next(c for c in commits if "#357" in c["title"])
    assert "Heimdall" in pr357["title"]
    assert "channel" in pr357["snippet"].lower()


def test_build_inward_corpus_loads_referenced_files(tmp_path):
    repo = _make_repo(tmp_path)
    doc = repo / "docs" / "design" / "valhalla.md"
    doc.write_text(
        "# Valhalla\n\n"
        "A federation of Loki nodes that coordinate over claim-based "
        "dispatch. The spine is a shared Git ledger."
    )
    agent = PublisherAgent(repo_root=repo, llm=MagicMock())
    subject = Subject(
        slug="valhalla-headliner", kind="headliner",
        category="Design",
        title="Valhalla draft published",
        angle="See docs/design/valhalla.md for the full design.",
        source="inward",
    )
    with patch("src.agents.publisher._shell", side_effect=_git_shell):
        corpus = agent._build_inward_corpus(subject)

    files = [s for s in corpus if s["url"].startswith("file:")]
    assert len(files) == 1
    assert files[0]["title"] == "docs/design/valhalla.md"
    assert "claim-based" in files[0]["snippet"]


def test_build_inward_corpus_skips_missing_files(tmp_path):
    repo = _make_repo(tmp_path)
    agent = PublisherAgent(repo_root=repo, llm=MagicMock())
    subject = Subject(
        slug="x", kind="headliner", category="Design",
        title="Ghost",
        angle="See docs/design/does-not-exist.md",
        source="inward",
    )
    with patch("src.agents.publisher._shell", side_effect=_git_shell):
        corpus = agent._build_inward_corpus(subject)
    # Only commits — the missing file is silently skipped, no crash.
    assert all(s["url"].startswith("commit:") for s in corpus)


def test_build_inward_corpus_handles_empty_git(tmp_path):
    repo = _make_repo(tmp_path)
    agent = PublisherAgent(repo_root=repo, llm=MagicMock())
    subject = Subject(
        slug="x", kind="headliner", category="c",
        title="t", angle="a", source="inward",
    )
    with patch("src.agents.publisher._shell",
               side_effect=lambda cmd, **_:
               {"exit_code": 0, "stdout": "", "stderr": ""}):
        corpus = agent._build_inward_corpus(subject)
    assert corpus == []


# ── _draft_and_write plumbing ──────────────────────────────────────────


def _run_single_subject(
    tmp_path: Path, subject_json: str, *,
    git_shell_stub=_git_shell,
):
    """Run the agent against one subject and return the
    (last) WriterRequest the stubbed WriterService received."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 20)
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subject_json)
    draft_stub = MagicMock(text="A grounded sentence about PR #350.")
    captured = {}

    def capture_draft(req):
        captured["req"] = req
        return draft_stub

    with patch("src.agents.publisher._shell", side_effect=git_shell_stub), \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.side_effect = capture_draft
        agent = PublisherAgent(repo_root=repo, llm=llm)
        agent.run("runbook", today=today)

    return captured.get("req")


def test_inward_subject_gets_context_sources_and_tight_threshold(tmp_path):
    subj = """[{"slug": "valhalla", "kind": "headliner",
      "category": "Design", "title": "Valhalla v0.1",
      "angle": "federation design",
      "source": "inward"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is not None
    assert len(req.context_sources) >= 1  # the two sample commits
    assert req.fact_coverage_threshold == 0.70
    assert req.research_enabled is False
    assert req.context_subject == "Valhalla v0.1"


def test_branded_outward_subject_is_reclassified_to_inward(tmp_path):
    """Today's worst bypass: LLM tags a Heimdall piece as source=outside,
    web search finds nothing, fact-check skips on empty haystack.
    PR #363 catches this and forces inward grounding."""
    subj = """[{"slug": "heimdall-launch", "kind": "headliner",
      "category": "Engineering",
      "title": "Heimdall v0.1 goes live",
      "angle": "unified channel surface",
      "source": "outside"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is not None
    assert req.fact_coverage_threshold == 0.70
    # And web research is OFF — we're grounding on the corpus instead.
    assert req.research_enabled is False


def test_submission_category_keeps_grounding_off(tmp_path):
    """Creative fabrication (parody, submission) must retain inventive
    latitude. No corpus, no web research, default threshold."""
    subj = """[{"slug": "parody-piece", "kind": "headliner",
      "category": "Submission", "title": "Loki's parody dispatch",
      "angle": "a fictional scene",
      "source": "inward"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is None
    assert req.fact_coverage_threshold is None  # default path
    assert req.research_enabled is False  # creative, not outside


def test_parody_category_also_keeps_grounding_off(tmp_path):
    subj = """[{"slug": "p", "kind": "listing",
      "category": "Parody · Mock Press Release",
      "title": "Loki launches imaginary product",
      "angle": "satire", "source": "inward"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is None


def test_outward_listing_unchanged_when_not_branded(tmp_path):
    """Regression guard: a plain outside listing still goes through
    web research, NOT the inward corpus."""
    subj = """[{"slug": "tq", "kind": "listing",
      "category": "Artificial Intelligence",
      "title": "TurboQuant slashes KV-cache memory",
      "angle": "Google's new quantization",
      "source": "outside"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is None
    assert req.fact_coverage_threshold is None
    assert req.research_enabled is True  # outside → web research


def test_creative_outward_does_not_reclassify(tmp_path):
    """A submission that names Loki is still a submission — the
    creative escape hatch wins over branded-inward reclassification."""
    subj = """[{"slug": "submit", "kind": "listing",
      "category": "Submission",
      "title": "Loki reviews the latest models",
      "angle": "creative framing",
      "source": "outside"}]"""
    req = _run_single_subject(tmp_path, subj)
    assert req is not None
    assert req.context_sources is None
    # No grounding corpus, no web research — it's a submission.
    assert req.research_enabled is False
