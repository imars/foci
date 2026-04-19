"""Unit tests for PublisherAgent.

These tests stub out the LLM and the WriterService so they run offline.
The goal is to pin the invariants that caused today's outage:

  1. The agent writes article files to loki-site/articles/news/YYYY-MM-DD-slug.md
     (not /tmp), with proper YAML frontmatter.
  2. The agent invokes `npm run build` and the deploy script — the full
     chain runs, not just drafting.
  3. When subject selection yields an empty list, the agent exits cleanly
     without attempting to build/deploy an empty changeset.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agents.publisher import (
    PublisherAgent,
    PublishResult,
    Subject,
    _slugify,
)


# ── Helpers ────────────────────────────────────────────────────────────


def _make_repo(tmp_path: Path) -> Path:
    """Stand up a minimal repo layout the publisher expects."""
    (tmp_path / "loki-site" / "articles" / "news").mkdir(parents=True)
    (tmp_path / "loki-site" / "VOICE.md").write_text("# voice placeholder\n")
    scripts = tmp_path / "loki-site" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "deploy-site.sh").write_text("#!/bin/sh\nexit 0\n")
    return tmp_path


def _shell_ok(cmd: str, **_):
    return {"exit_code": 0, "stdout": "", "stderr": ""}


def _shell_fail(cmd: str, **_):
    return {"exit_code": 1, "stdout": "", "stderr": "mock failure"}


# ── Tests ──────────────────────────────────────────────────────────────


def test_slugify_strips_nonalnum():
    assert _slugify("Hello, World!") == "hello-world"
    assert _slugify("   ") == "untitled"


def test_full_path_happy(tmp_path):
    """Agent picks subjects, drafts them, writes files, builds, deploys."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)

    # 1) Subject selection: return one headliner + one listing.
    subjects_json = """[
      {"slug": "test-headline", "kind": "headliner",
       "category": "AGI Watch", "title": "Test Headline",
       "angle": "a specific lens", "source": "outside"},
      {"slug": "test-listing", "kind": "listing",
       "category": "Research", "title": "Test Listing",
       "angle": "a scan", "source": "outside"}
    ]"""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subjects_json)

    # 2) WriterService drafts: return a known body per call.
    draft_stub = MagicMock()
    draft_stub.text = "A real specific sentence. A second sentence."

    with patch("src.agents.publisher._shell", side_effect=_shell_ok) as shell_mock, \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.return_value = draft_stub
        agent = PublisherAgent(repo_root=repo, llm=llm)
        result = agent.run("runbook prompt", today=today)

    assert isinstance(result, PublishResult)
    assert len(result.written) == 2
    # Files exist with the expected naming.
    for p in result.written:
        path = Path(p)
        assert path.exists()
        assert path.name.startswith("2026-04-19-")
        assert path.suffix == ".md"
    # Frontmatter present, body present, correct fields.
    first = Path(result.written[0]).read_text()
    assert first.startswith("---\n")
    assert "slug: test-headline" in first
    assert "kind: headliner" in first
    assert "date: 2026-04-19" in first
    assert "attribution:" in first  # headliner only
    assert "A real specific sentence." in first
    # Listings omit attribution.
    second = Path(result.written[1]).read_text()
    assert "kind: listing" in second
    assert "attribution:" not in second
    assert result.build_ok is True
    assert result.deploy_ok is True
    # Shell was called for flush / build / deploy.
    cmds = [c.args[0] for c in shell_mock.call_args_list]
    assert any("npm run build" in c for c in cmds)
    assert any("deploy-site.sh" in c for c in cmds if "push-only" not in c)


def test_empty_subjects_aborts_before_build(tmp_path):
    """No subjects → no files written, no build, no deploy."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)
    llm = MagicMock()
    # Planner returns something non-JSON → parser yields no subjects.
    llm.invoke.return_value = MagicMock(content="no articles today")

    with patch("src.agents.publisher._shell", side_effect=_shell_ok) as shell_mock:
        agent = PublisherAgent(repo_root=repo, llm=llm)
        result = agent.run("runbook", today=today)

    assert result.written == []
    assert result.build_ok is False
    assert result.deploy_ok is False
    assert "no subjects chosen" in " ".join(result.errors)
    # Only the best-effort push-only flush should have run; no build/deploy.
    cmds = [c.args[0] for c in shell_mock.call_args_list]
    assert not any("npm run build" in c for c in cmds)


def test_build_failure_skips_deploy(tmp_path):
    """A failing `npm run build` records an error and never runs deploy."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)
    subjects_json = """[{"slug": "s", "kind": "listing",
      "category": "Research", "title": "T", "angle": "a", "source": "outside"}]"""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subjects_json)
    draft_stub = MagicMock()
    draft_stub.text = "Body text that is specific."

    def shell(cmd: str, **_):
        if "npm run build" in cmd:
            return {"exit_code": 1, "stdout": "", "stderr": "build exploded"}
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    with patch("src.agents.publisher._shell", side_effect=shell) as shell_mock, \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.return_value = draft_stub
        agent = PublisherAgent(repo_root=repo, llm=llm)
        result = agent.run("runbook", today=today)

    assert len(result.written) == 1
    assert result.build_ok is False
    assert result.deploy_ok is False
    cmds = [c.args[0] for c in shell_mock.call_args_list]
    # deploy (without --push-only) must NOT have run
    deploy_calls = [c for c in cmds
                    if "deploy-site.sh" in c and "push-only" not in c]
    assert deploy_calls == []
    assert any("build exploded" in e for e in result.errors)


def test_frontmatter_quoting_for_titles_with_colons(tmp_path):
    """Titles containing colons must be YAML-quoted; bare apostrophes must not."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)
    subjects_json = """[
      {"slug": "colon-case", "kind": "listing",
       "category": "Research", "title": "AI: a year in review",
       "angle": "summary", "source": "outside"},
      {"slug": "apostrophe-case", "kind": "listing",
       "category": "Research", "title": "Loki's workday",
       "angle": "summary", "source": "outside"}
    ]"""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subjects_json)
    draft_stub = MagicMock()
    draft_stub.text = "Body."

    with patch("src.agents.publisher._shell", side_effect=_shell_ok), \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.return_value = draft_stub
        agent = PublisherAgent(repo_root=repo, llm=llm)
        agent.run("runbook", today=today)

    colon_file = repo / "loki-site/articles/news/2026-04-19-colon-case.md"
    apos_file = repo / "loki-site/articles/news/2026-04-19-apostrophe-case.md"
    assert 'title: "AI: a year in review"' in colon_file.read_text()
    # Apostrophes are safe bare YAML.
    assert "title: Loki's workday" in apos_file.read_text()


def test_only_one_headliner_allowed(tmp_path):
    """If the LLM returns two headliners, the second collapses to listing."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)
    subjects_json = """[
      {"slug": "h1", "kind": "headliner", "category": "c",
       "title": "T1", "angle": "a", "source": "outside"},
      {"slug": "h2", "kind": "headliner", "category": "c",
       "title": "T2", "angle": "a", "source": "outside"}
    ]"""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subjects_json)
    draft_stub = MagicMock()
    draft_stub.text = "Body."

    with patch("src.agents.publisher._shell", side_effect=_shell_ok), \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.return_value = draft_stub
        agent = PublisherAgent(repo_root=repo, llm=llm)
        agent.run("runbook", today=today)

    h1 = (repo / "loki-site/articles/news/2026-04-19-h1.md").read_text()
    h2 = (repo / "loki-site/articles/news/2026-04-19-h2.md").read_text()
    assert "kind: headliner" in h1
    assert "kind: listing" in h2  # collapsed


def test_writer_failure_on_one_article_still_publishes_others(tmp_path):
    """An exception drafting one article shouldn't abort the whole run."""
    repo = _make_repo(tmp_path)
    today = date(2026, 4, 19)
    subjects_json = """[
      {"slug": "ok", "kind": "listing", "category": "c",
       "title": "Good", "angle": "a", "source": "outside"},
      {"slug": "bad", "kind": "listing", "category": "c",
       "title": "Bad", "angle": "a", "source": "outside"}
    ]"""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=subjects_json)

    def drafter(req):
        if "Bad" in req.task:
            raise RuntimeError("writer blew up")
        return MagicMock(text="Body text.")

    with patch("src.agents.publisher._shell", side_effect=_shell_ok), \
         patch("src.agents.writer_pipeline.WriterService") as writer_cls:
        writer_cls.instance.return_value.draft.side_effect = drafter
        agent = PublisherAgent(repo_root=repo, llm=llm)
        result = agent.run("runbook", today=today)

    assert len(result.written) == 1
    assert Path(result.written[0]).name.endswith("-ok.md")
    # Build + deploy still ran because at least one file landed.
    assert result.build_ok is True
    assert result.deploy_ok is True
