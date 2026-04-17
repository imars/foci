"""Tests for EditingSkill read/grep/glob primitives (focus_016 inc.1)."""
from pathlib import Path

import pytest


@pytest.fixture
def skill():
    from src.skills.editing_skill import EditingSkill
    return EditingSkill()


# --- read_file ---

def test_read_file_returns_cat_n_style(tmp_path, skill):
    p = tmp_path / "x.py"
    p.write_text("alpha\nbeta\ngamma\n")
    out = skill.read_file(str(p))
    assert out.startswith("1\talpha")
    assert "2\tbeta" in out
    assert "3\tgamma" in out


def test_read_file_paginates_with_offset_and_limit(tmp_path, skill):
    p = tmp_path / "y.txt"
    p.write_text("\n".join(f"line{i}" for i in range(1, 11)))
    out = skill.read_file(str(p), offset=3, limit=2)
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("3\tline3")
    assert lines[1].startswith("4\tline4")


def test_read_file_missing_returns_diagnostic(tmp_path, skill):
    out = skill.read_file(str(tmp_path / "nope.txt"))
    assert out.startswith("# read_file:")
    assert "not found" in out


def test_read_file_rejects_binary(tmp_path, skill):
    p = tmp_path / "blob.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n")
    out = skill.read_file(str(p))
    assert "refusing to read binary" in out


def test_read_file_truncates_very_long_lines(tmp_path, skill):
    from src.skills.editing_skill import MAX_LINE_CHARS
    p = tmp_path / "long.txt"
    p.write_text("x" * (MAX_LINE_CHARS + 500) + "\n")
    out = skill.read_file(str(p))
    assert "truncated" in out
    # The reported line must not exceed the ceiling plus the truncation tag.
    assert "x" * (MAX_LINE_CHARS + 100) not in out


def test_read_file_caps_limit_at_maximum(tmp_path, skill):
    from src.skills.editing_skill import MAX_READ_LIMIT_LINES
    p = tmp_path / "big.txt"
    p.write_text("\n".join(f"l{i}" for i in range(MAX_READ_LIMIT_LINES + 500)))
    out = skill.read_file(str(p), limit=MAX_READ_LIMIT_LINES * 2)
    assert len(out.splitlines()) == MAX_READ_LIMIT_LINES


def test_read_file_rejects_directory(tmp_path, skill):
    out = skill.read_file(str(tmp_path))
    assert "is a directory" in out


# --- grep ---

def test_grep_files_with_matches(tmp_path, skill):
    (tmp_path / "a.py").write_text("def foo():\n    pass\n")
    (tmp_path / "b.py").write_text("def bar():\n    pass\n")
    (tmp_path / "c.py").write_text("# no match here\n")
    out = skill.grep(r"^def ", str(tmp_path))
    assert str(tmp_path / "a.py") in out
    assert str(tmp_path / "b.py") in out
    assert str(tmp_path / "c.py") not in out


def test_grep_content_mode_shows_line_numbers(tmp_path, skill):
    (tmp_path / "x.py").write_text("alpha\nneedle\nbeta\n")
    out = skill.grep("needle", str(tmp_path), output_mode="content")
    assert "x.py:2:needle" in out


def test_grep_empty_pattern_is_diagnostic(skill):
    assert "empty pattern" in skill.grep("", ".")


def test_grep_invalid_regex_is_diagnostic(tmp_path, skill):
    # Only fires on the pure-Python path — when rg is available it'd
    # return a "no matches" style result instead. Skip when rg is on.
    import shutil
    if shutil.which("rg"):
        pytest.skip("ripgrep present; this test covers fallback only")
    (tmp_path / "x.py").write_text("data\n")
    out = skill.grep("(unterminated", str(tmp_path))
    assert "invalid regex" in out


def test_grep_no_match_is_handled(tmp_path, skill):
    (tmp_path / "x.py").write_text("alpha\nbeta\n")
    out = skill.grep("zzz_never_present", str(tmp_path))
    assert "no matches" in out or out.strip() == ""


# --- glob ---

def test_glob_returns_matching_paths_sorted_newest_first(tmp_path, skill):
    import time
    (tmp_path / "old.py").write_text("#")
    time.sleep(0.05)
    (tmp_path / "new.py").write_text("#")
    out = skill.glob("*.py", str(tmp_path))
    first, second = out.splitlines()
    assert first.endswith("new.py")
    assert second.endswith("old.py")


def test_glob_caps_head_limit(tmp_path, skill):
    for i in range(30):
        (tmp_path / f"f{i}.txt").write_text("x")
    out = skill.glob("*.txt", str(tmp_path), head_limit=5)
    assert len(out.splitlines()) == 5


def test_glob_empty_pattern_is_diagnostic(skill):
    assert "empty pattern" in skill.glob("", ".")


def test_glob_missing_path_is_diagnostic(skill):
    assert "does not exist" in skill.glob("*.py", "/definitely/not/here")


# --- purity: read/grep/glob do not write ---

def test_read_grep_glob_never_mutate(tmp_path, skill):
    p = tmp_path / "x.py"
    p.write_text("original")
    skill.read_file(str(p))
    skill.grep("whatever", str(tmp_path))
    skill.glob("*.py", str(tmp_path))
    assert p.read_text() == "original"
