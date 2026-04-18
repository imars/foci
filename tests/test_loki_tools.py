"""Tests for src/api/loki_tools.py — read-only planner-callable tools.

Exercises the tool surface (read_file, grep, glob, list_dir) and the
execute() dispatch entry point. Uses tmp_path for isolation; cd's into
the temp dir to honor the project-root scoping the tools enforce.
"""
import os

import pytest

from src.api import loki_tools


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Create a temp 'project' and cd into it; tools scope to cwd."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "alpha.py").write_text(
        "def foo():\n    return 1\n# MAGIC_TOKEN here\n"
    )
    (tmp_path / "src" / "beta.py").write_text("MAGIC_TOKEN twice\nMAGIC_TOKEN\n")
    (tmp_path / "README.md").write_text("hello\nworld\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ─── read_file ──────────────────────────────────────────────────────────────

def test_read_file_returns_lines(project):
    out = loki_tools.read_file("README.md")
    assert out["lines"] == ["hello", "world"]
    assert out["truncated"] is False
    assert out["total_lines"] == 2


def test_read_file_total_lines_reported_even_when_truncated(project):
    big = "\n".join(f"line {i}" for i in range(500))
    (project / "big.txt").write_text(big)
    out = loki_tools.read_file("big.txt", max_lines=10)
    assert out["total_lines"] == 500  # full count, not just shown
    assert len(out["lines"]) == 10
    assert out["truncated"] is True


def test_read_file_truncates_when_over_max(project):
    big = "\n".join(f"line {i}" for i in range(500))
    (project / "big.txt").write_text(big)
    out = loki_tools.read_file("big.txt", max_lines=10)
    assert len(out["lines"]) == 10
    assert out["truncated"] is True


def test_read_file_caps_max_lines_at_hard_limit(project):
    out = loki_tools.read_file("README.md", max_lines=10_000)
    # Hard cap is enforced regardless of the requested ceiling.
    assert len(out["lines"]) <= loki_tools.MAX_READ_LINES


def test_read_file_rejects_paths_outside_project(project):
    out = loki_tools.read_file("/etc/passwd")
    assert "error" in out
    assert "outside the project root" in out["error"]


def test_read_file_rejects_traversal(project):
    out = loki_tools.read_file("../../../etc/passwd")
    assert "error" in out


def test_read_file_missing_path(project):
    out = loki_tools.read_file("nope.txt")
    assert "error" in out


# ─── grep ───────────────────────────────────────────────────────────────────

def test_grep_finds_matches(project):
    out = loki_tools.grep("MAGIC_TOKEN", "src")
    if "error" in out and "ripgrep" in out["error"]:
        pytest.skip("ripgrep not installed in test env")
    paths = {m["path"] for m in out["matches"]}
    assert "src/alpha.py" in paths
    assert "src/beta.py" in paths


def test_grep_caps_matches(project):
    # Create a file with many matches; ensure cap holds.
    (project / "src" / "spam.py").write_text("\n".join(["MAGIC_TOKEN"] * 200))
    out = loki_tools.grep("MAGIC_TOKEN", "src", max_matches=5)
    if "error" in out and "ripgrep" in out["error"]:
        pytest.skip("ripgrep not installed in test env")
    assert len(out["matches"]) <= 5


def test_grep_rejects_outside_path(project):
    out = loki_tools.grep("anything", "/etc")
    assert "error" in out
    assert "outside the project root" in out["error"]


# ─── glob ───────────────────────────────────────────────────────────────────

def test_glob_finds_python_files(project):
    out = loki_tools.glob("src/*.py")
    assert set(out["paths"]) == {"src/alpha.py", "src/beta.py"}


def test_glob_recursive_pattern(project):
    out = loki_tools.glob("**/*.md")
    assert "README.md" in out["paths"]


# ─── list_dir ───────────────────────────────────────────────────────────────

def test_list_dir_returns_entries(project):
    out = loki_tools.list_dir(".")
    names = {e["name"] for e in out["entries"]}
    assert "README.md" in names
    assert "src" in names
    src_entry = next(e for e in out["entries"] if e["name"] == "src")
    assert src_entry["kind"] == "dir"


def test_list_dir_rejects_outside(project):
    out = loki_tools.list_dir("/etc")
    assert "error" in out


def test_list_dir_rejects_file(project):
    out = loki_tools.list_dir("README.md")
    assert "error" in out


# ─── execute() dispatch ─────────────────────────────────────────────────────

def test_execute_unknown_tool(project):
    assert "error" in loki_tools.execute("nuke_planet", {})


def test_execute_bad_args_shape(project):
    out = loki_tools.execute("read_file", "not-a-dict")
    assert "error" in out


def test_execute_dispatches_read_file(project):
    out = loki_tools.execute("read_file", {"path": "README.md"})
    assert out["lines"] == ["hello", "world"]


def test_execute_handles_missing_args(project):
    # read_file requires `path` — TypeError should be caught and surfaced.
    out = loki_tools.execute("read_file", {})
    assert "error" in out


def test_available_tools_includes_core_set(project):
    tools = set(loki_tools.available_tools())
    assert {"read_file", "grep", "glob", "list_dir"}.issubset(tools)
