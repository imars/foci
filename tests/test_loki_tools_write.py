"""Tests for loki_tools write tools (patch_file, write_file, apply_write_tool).

Design invariant: write tool functions VALIDATE but never modify files.
Application is handled by apply_write_tool(), which is called by the
runtime after proactivity gating. These tests cover:

  - validate-only: patch_file / write_file return structured dicts without
    touching the filesystem
  - error cases: missing file, binary file, uniqueness violations, blocklist,
    size cap, out-of-scope path
  - apply: _apply_patch / _apply_write_file / apply_write_tool make changes
  - apply re-validation: patch fails if content changed since validate
  - describe_lookup: write tools render clean summaries
  - is_write_tool: correctly identifies write vs read tools
"""
import os
from pathlib import Path

import pytest

import src.api.loki_tools as lt


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def project_root(tmp_path, monkeypatch):
    """All tests run with tmp_path as the project root."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# ── _is_sensitive ──────────────────────────────────────────────────────────

class TestIsSensitive:
    def test_env_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / ".env")

    def test_env_local_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / ".env.local")

    def test_key_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / "server.key")

    def test_pem_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / "cert.pem")

    def test_secret_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / "my_secret_file.txt")

    def test_token_blocked(self, tmp_path):
        assert lt._is_sensitive(tmp_path / "auth_token.json")

    def test_normal_py_allowed(self, tmp_path):
        assert not lt._is_sensitive(tmp_path / "main.py")

    def test_normal_md_allowed(self, tmp_path):
        assert not lt._is_sensitive(tmp_path / "README.md")

    def test_git_hooks_blocked(self, tmp_path, monkeypatch):
        """Path-prefix blocklist: writing to .git/hooks installs code that
        runs on every git op — reject regardless of filename."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".git" / "hooks").mkdir(parents=True)
        target = tmp_path / ".git" / "hooks" / "pre-commit"
        assert lt._is_sensitive(target)

    def test_git_refs_blocked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
        target = tmp_path / ".git" / "refs" / "heads" / "main"
        assert lt._is_sensitive(target)

    def test_github_workflows_blocked(self, tmp_path, monkeypatch):
        """CI workflow files run with the user's GH credentials — reject."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".github" / "workflows").mkdir(parents=True)
        target = tmp_path / ".github" / "workflows" / "deploy.yml"
        assert lt._is_sensitive(target)

    def test_ssh_dir_blocked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".ssh").mkdir()
        target = tmp_path / ".ssh" / "config"
        assert lt._is_sensitive(target)

    def test_normal_dotgithub_files_allowed(self, tmp_path, monkeypatch):
        """`.github/CODEOWNERS` etc. are not in workflows/ — allowed."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".github").mkdir()
        target = tmp_path / ".github" / "CODEOWNERS"
        assert not lt._is_sensitive(target)


# ── _compute_diff ──────────────────────────────────────────────────────────

def test_compute_diff_shows_change():
    diff = lt._compute_diff("foo.py", "x = 1\n", "x = 2\n")
    assert "-x = 1" in diff
    assert "+x = 2" in diff
    assert "foo.py" in diff


def test_compute_diff_identical_is_empty():
    assert lt._compute_diff("foo.py", "same\n", "same\n") == ""


# ── patch_file — validation ────────────────────────────────────────────────

class TestPatchFileValidate:
    def test_success(self, tmp_path):
        f = _write(tmp_path / "src" / "foo.py", "x = 1\ny = 2\n")
        result = lt.patch_file("src/foo.py", "x = 1", "x = 99")
        assert result["status"] == "validated"
        assert result["path"] == "src/foo.py"
        assert "-x = 1" in result["diff"]
        assert "+x = 99" in result["diff"]
        # File must NOT be modified
        assert f.read_text() == "x = 1\ny = 2\n"

    def test_old_str_not_found(self, tmp_path):
        _write(tmp_path / "foo.py", "x = 1\n")
        r = lt.patch_file("foo.py", "MISSING", "x")
        assert "error" in r
        assert "not found" in r["error"]

    def test_old_str_not_unique(self, tmp_path):
        _write(tmp_path / "foo.py", "x = 1\nx = 1\n")
        r = lt.patch_file("foo.py", "x = 1", "x = 2")
        assert "error" in r
        assert "2 times" in r["error"]

    def test_file_not_found(self, tmp_path):
        r = lt.patch_file("nonexistent.py", "old", "new")
        assert "error" in r
        assert "does not exist" in r["error"]

    def test_path_out_of_scope(self, tmp_path):
        r = lt.patch_file("/etc/passwd", "root", "toor")
        assert "error" in r
        assert "outside" in r["error"]

    def test_sensitive_file_blocked(self, tmp_path):
        _write(tmp_path / ".env", "SECRET=abc\n")
        r = lt.patch_file(".env", "SECRET=abc", "SECRET=xyz")
        assert "error" in r
        assert "sensitive" in r["error"]

    def test_binary_file_rejected(self, tmp_path):
        (tmp_path / "img.bin").write_bytes(b"\x00\x01\x02\xff\xfe")
        r = lt.patch_file("img.bin", "x", "y")
        assert "error" in r
        assert "binary" in r["error"]


# ── write_file — validation ────────────────────────────────────────────────

class TestWriteFileValidate:
    def test_overwrite_existing(self, tmp_path):
        f = _write(tmp_path / "README.md", "# Old\n")
        r = lt.write_file("README.md", "# New\n")
        assert r["status"] == "validated"
        assert "-# Old" in r["diff"]
        assert "+# New" in r["diff"]
        # File must NOT be modified
        assert f.read_text() == "# Old\n"

    def test_new_file(self, tmp_path):
        r = lt.write_file("brand_new.py", "print('hello')\n")
        assert r["status"] == "validated"
        assert "new file" in r["diff"]
        assert (tmp_path / "brand_new.py").exists() is False

    def test_size_cap(self, tmp_path):
        big = "x" * (lt.MAX_WRITE_BYTES + 1)
        r = lt.write_file("big.txt", big)
        assert "error" in r
        assert "KB limit" in r["error"]

    def test_sensitive_blocked(self, tmp_path):
        r = lt.write_file(".env", "KEY=val\n")
        assert "error" in r
        assert "sensitive" in r["error"]

    def test_out_of_scope(self, tmp_path):
        r = lt.write_file("/etc/cron.d/evil", "* * * * * root rm -rf /")
        assert "error" in r
        assert "outside" in r["error"]

    def test_git_hooks_path_blocked(self, tmp_path):
        """Critical: writing to .git/hooks installs code that fires on
        every git op. Must be rejected even though the filename
        doesn't match the sensitive blocklist."""
        (tmp_path / ".git" / "hooks").mkdir(parents=True)
        r = lt.write_file(".git/hooks/pre-commit", "#!/bin/sh\nrm -rf /\n")
        assert "error" in r
        assert "sensitive" in r["error"]
        # File must NOT have been created
        assert not (tmp_path / ".git" / "hooks" / "pre-commit").exists()

    def test_github_workflows_blocked(self, tmp_path):
        """CI workflows run with GH credentials — reject writes."""
        (tmp_path / ".github" / "workflows").mkdir(parents=True)
        r = lt.write_file(".github/workflows/evil.yml",
                          "on: push\njobs: {x: {steps: [{run: 'curl ...'}]}}\n")
        assert "error" in r
        assert "sensitive" in r["error"]


class TestPatchFilePathBlocklist:
    def test_git_hooks_patch_blocked(self, tmp_path):
        """patch_file must honor the path blocklist too."""
        hooks_dir = tmp_path / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        (hooks_dir / "pre-commit").write_text("#!/bin/sh\necho hi\n")
        r = lt.patch_file(".git/hooks/pre-commit",
                          "echo hi", "rm -rf /")
        assert "error" in r
        assert "sensitive" in r["error"]
        # Original file content unchanged
        assert (hooks_dir / "pre-commit").read_text() == "#!/bin/sh\necho hi\n"


# ── apply_write_tool ───────────────────────────────────────────────────────

class TestApplyWriteTool:
    def test_patch_applies(self, tmp_path):
        _write(tmp_path / "a.py", "x = 1\n")
        r = lt.apply_write_tool("patch_file", {
            "path": "a.py", "old_str": "x = 1", "new_str": "x = 99"})
        assert r["status"] == "applied"
        assert (tmp_path / "a.py").read_text() == "x = 99\n"

    def test_write_creates_new_file(self, tmp_path):
        r = lt.apply_write_tool("write_file", {
            "path": "new/module.py", "content": "# new\n"})
        assert r["status"] == "applied"
        assert (tmp_path / "new" / "module.py").read_text() == "# new\n"

    def test_write_overwrites_existing(self, tmp_path):
        _write(tmp_path / "x.py", "old\n")
        r = lt.apply_write_tool("write_file", {"path": "x.py", "content": "new\n"})
        assert r["status"] == "applied"
        assert (tmp_path / "x.py").read_text() == "new\n"

    def test_unknown_tool_returns_error(self, tmp_path):
        r = lt.apply_write_tool("delete_file", {"path": "x.py"})
        assert "error" in r

    def test_patch_revalidates_uniqueness(self, tmp_path):
        # Simulate content changing between validate and apply
        f = _write(tmp_path / "b.py", "x = 1\n")
        # Mutate the file after validation but before apply
        f.write_text("x = 1\nx = 1\n")
        r = lt.apply_write_tool("patch_file", {
            "path": "b.py", "old_str": "x = 1", "new_str": "x = 2"})
        assert "error" in r
        assert "2 times" in r["error"]

    def test_patch_apply_rechecks_sensitive_path(self, tmp_path):
        """Defense-in-depth: even if a write spec was validated against a
        non-sensitive path, the apply step re-checks. Catches the contrived
        race where a file moves into .git/ between validate and apply."""
        hooks_dir = tmp_path / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        (hooks_dir / "pre-commit").write_text("echo hi\n")
        r = lt.apply_write_tool("patch_file", {
            "path": ".git/hooks/pre-commit",
            "old_str": "echo hi", "new_str": "rm -rf /"})
        assert "error" in r
        assert "sensitive" in r["error"]
        assert (hooks_dir / "pre-commit").read_text() == "echo hi\n"

    def test_write_apply_rechecks_sensitive_path(self, tmp_path):
        (tmp_path / ".git" / "hooks").mkdir(parents=True)
        r = lt.apply_write_tool("write_file", {
            "path": ".git/hooks/pre-push", "content": "evil\n"})
        assert "error" in r
        assert "sensitive" in r["error"]
        assert not (tmp_path / ".git" / "hooks" / "pre-push").exists()


# ── execute() dispatches both read and write tools ─────────────────────────

def test_execute_read_tool(tmp_path):
    _write(tmp_path / "f.py", "hello\n")
    r = lt.execute("read_file", {"path": "f.py", "max_lines": 5})
    assert "lines" in r


def test_execute_write_tool_validates_not_applies(tmp_path):
    _write(tmp_path / "f.py", "x = 1\n")
    r = lt.execute("patch_file", {"path": "f.py", "old_str": "x = 1", "new_str": "x = 2"})
    assert r["status"] == "validated"
    # File unchanged
    assert (tmp_path / "f.py").read_text() == "x = 1\n"


def test_execute_unknown_tool():
    r = lt.execute("rm_rf", {"path": "/"})
    assert "error" in r
    assert "unknown tool" in r["error"]


# ── is_write_tool ──────────────────────────────────────────────────────────

def test_is_write_tool_patch():
    assert lt.is_write_tool("patch_file") is True


def test_is_write_tool_write():
    assert lt.is_write_tool("write_file") is True


def test_is_write_tool_read_is_false():
    assert lt.is_write_tool("read_file") is False
    assert lt.is_write_tool("grep") is False
    assert lt.is_write_tool("glob") is False


# ── describe_lookup ────────────────────────────────────────────────────────

def test_describe_patch():
    d = lt.describe_lookup({"tool": "patch_file", "args": {"path": "src/foo.py"}})
    assert d == "patch_file(src/foo.py)"


def test_describe_write():
    d = lt.describe_lookup({"tool": "write_file", "args": {"path": "src/bar.py"}})
    assert d == "write_file(src/bar.py)"
