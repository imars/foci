"""Tests for Phase-1a git_expert primitives in src/skills/git_skill.py.

These primitives are the mechanical foundation the forthcoming git_expert
agent will compose. They're thin wrappers — the tests cover the cases
where the wrapper adds value (refusal guards, classification, secret
scanning) rather than re-testing gitpython itself.
"""
from pathlib import Path

import git
import pytest

from src.skills import git_skill
from src.skills.git_skill import (
    amend,
    branch_info,
    classify_status,
    conflict_files,
    delete_remote_branch,
    find_lost_commits,
    force_push,
    git_diff,
    git_log,
    list_stale_branches,
    pre_commit_secret_scan,
    rebase_onto,
    reflog,
    resolve_conflict,
    stash_drop,
    stash_list,
    stash_pop,
    stash_save,
    worktree_list,
)


def _init_repo(tmp_path: Path) -> git.Repo:
    repo = git.Repo.init(tmp_path, initial_branch="main")
    repo.git.config("user.email", "test@example.com")
    repo.git.config("user.name", "Test")
    (tmp_path / "seed.txt").write_text("seed\n")
    repo.git.add("seed.txt")
    repo.index.commit("chore: seed")
    return repo


# --- diff / log -----------------------------------------------------------

def test_diff_reports_unstaged_and_staged(tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "seed.txt").write_text("seed\nmore\n")
    unstaged = git_diff(repo_path=str(tmp_path))
    assert "more" in unstaged

    repo.git.add("seed.txt")
    staged = git_diff(staged=True, repo_path=str(tmp_path))
    assert "more" in staged
    assert git_diff(repo_path=str(tmp_path)).strip() == ""


def test_log_returns_structured_entries(tmp_path):
    _init_repo(tmp_path)
    entries = git_log(limit=5, repo_path=str(tmp_path))
    assert len(entries) == 1
    assert entries[0]["message"].startswith("chore: seed")
    assert len(entries[0]["short_sha"]) == 9


# --- classify_status ------------------------------------------------------

def test_classify_status_buckets_files(tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "seed.txt").write_text("mutated\n")  # unstaged
    (tmp_path / "new.txt").write_text("fresh\n")  # untracked
    (tmp_path / "staged.txt").write_text("s\n")
    repo.git.add("staged.txt")

    status = classify_status(repo_path=str(tmp_path))
    assert status["branch"] == "main"
    assert status["detached_head"] is False
    assert "seed.txt" in status["unstaged"]
    assert "new.txt" in status["untracked"]
    assert "staged.txt" in status["staged"]
    assert status["conflicts"] == []


def test_classify_status_detects_detached_head(tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "two.txt").write_text("x\n")
    repo.git.add("two.txt")
    repo.index.commit("chore: two")
    repo.git.checkout("HEAD~1")
    status = classify_status(repo_path=str(tmp_path))
    assert status["detached_head"] is True
    assert status["branch"] is None


def test_classify_status_detects_lfs_pointer(tmp_path):
    repo = _init_repo(tmp_path)
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:abcdef\nsize 1234\n"
    )
    (tmp_path / "big.bin").write_text(pointer)
    repo.git.add("big.bin")
    status = classify_status(repo_path=str(tmp_path))
    assert "big.bin" in status["lfs_pointers"]


# --- stash round-trip -----------------------------------------------------

def test_stash_save_list_pop(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "seed.txt").write_text("dirty\n")

    out = stash_save("wip", repo_path=str(tmp_path))
    assert "failed" not in out.lower()
    entries = stash_list(repo_path=str(tmp_path))
    assert entries and entries[0]["ref"].startswith("stash@{")
    pop = stash_pop(repo_path=str(tmp_path))
    assert "seed.txt" in pop or "Popped" in pop
    assert (tmp_path / "seed.txt").read_text() == "dirty\n"


def test_stash_drop_permission_gated(tmp_path, monkeypatch):
    _init_repo(tmp_path)
    (tmp_path / "seed.txt").write_text("dirty\n")
    stash_save("wip", repo_path=str(tmp_path))

    calls = {"count": 0}

    def fake_enforce(skill, action, proactivity, **kw):
        calls["count"] += 1
        assert (skill, action) == ("git_skill", "stash_drop")

    monkeypatch.setattr("src.skills.permissions.enforce", fake_enforce)
    out = stash_drop(repo_path=str(tmp_path))
    assert "Dropped" in out or "stash@" in out
    assert calls["count"] == 1


# --- reflog / find_lost_commits ------------------------------------------

def test_reflog_and_lost_commits_after_reset(tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("a\n")
    repo.git.add("a.txt")
    repo.index.commit("chore: a")
    lost_sha = repo.head.commit.hexsha
    repo.git.reset("--hard", "HEAD~1")

    entries = reflog(limit=10, repo_path=str(tmp_path))
    assert any(lost_sha.startswith(e["sha"]) for e in entries), entries

    lost = find_lost_commits(since_minutes=60, repo_path=str(tmp_path))
    assert any(e["full_sha"] == lost_sha for e in lost), lost


# --- branch_info / stale branches ----------------------------------------

def test_branch_info_reports_current_branch(tmp_path):
    _init_repo(tmp_path)
    info = branch_info(repo_path=str(tmp_path))
    assert info["name"] == "main"
    assert info["ahead"] == 0 and info["behind"] == 0
    assert info["upstream"] is None
    assert info["last_commit_age_days"] >= 0


def test_list_stale_branches_honors_exclude(tmp_path):
    repo = _init_repo(tmp_path)
    # fresh branch — not stale regardless of threshold
    repo.create_head("feature/fresh")
    stale = list_stale_branches(days=0, repo_path=str(tmp_path))
    # main excluded by default; fresh branch just created has age 0 days
    names = [s["name"] for s in stale]
    assert "main" not in names


# --- worktree listing -----------------------------------------------------

def test_worktree_list_returns_primary(tmp_path):
    _init_repo(tmp_path)
    wts = worktree_list(repo_path=str(tmp_path))
    assert len(wts) >= 1
    assert any(w.get("path", "").rstrip("/") == str(tmp_path).rstrip("/") for w in wts)


# --- rebase driver --------------------------------------------------------

def test_rebase_onto_noop_when_already_on_top(tmp_path):
    repo = _init_repo(tmp_path)
    repo.create_head("topic")
    repo.heads["topic"].checkout()
    (tmp_path / "t.txt").write_text("t\n")
    repo.git.add("t.txt")
    repo.index.commit("feat: topic")
    out = rebase_onto("main", repo_path=str(tmp_path))
    assert "failed" not in out.lower()


# --- conflict detection & resolution -------------------------------------

def _make_conflict(tmp_path: Path) -> git.Repo:
    repo = _init_repo(tmp_path)
    (tmp_path / "file.txt").write_text("base\n")
    repo.git.add("file.txt")
    repo.index.commit("chore: base")

    repo.create_head("branch-a")
    repo.heads["branch-a"].checkout()
    (tmp_path / "file.txt").write_text("branch-a version\n")
    repo.git.add("file.txt")
    repo.index.commit("feat: a")

    repo.heads["main"].checkout()
    (tmp_path / "file.txt").write_text("main version\n")
    repo.git.add("file.txt")
    repo.index.commit("feat: main")

    try:
        repo.git.merge("branch-a")
    except git.GitCommandError:
        pass  # expected
    return repo


def test_conflict_files_detects_text_conflict(tmp_path):
    _make_conflict(tmp_path)
    conflicts = conflict_files(repo_path=str(tmp_path))
    assert len(conflicts) == 1
    assert conflicts[0]["path"] == "file.txt"
    assert conflicts[0]["kind"] == "text"


def test_resolve_conflict_ours_stages_file(tmp_path):
    repo = _make_conflict(tmp_path)
    out = resolve_conflict("file.txt", strategy="ours", repo_path=str(tmp_path))
    assert "Resolved" in out
    assert conflict_files(repo_path=str(tmp_path)) == []
    assert (tmp_path / "file.txt").read_text() == "main version\n"
    # Index has only stage 0 (resolved) for file.txt — no unmerged entries.
    ls = repo.git.ls_files("--unmerged").splitlines()
    assert ls == []


def test_resolve_conflict_manual_refuses_if_markers_present(tmp_path):
    _make_conflict(tmp_path)
    out = resolve_conflict("file.txt", strategy="manual", repo_path=str(tmp_path))
    assert "markers still present" in out.lower()


# --- amend safety ---------------------------------------------------------

def test_amend_rejects_non_conventional_message(tmp_path):
    _init_repo(tmp_path)
    out = amend(message="just a message", repo_path=str(tmp_path))
    assert "conventional" in out.lower()


def test_amend_no_edit_succeeds(tmp_path):
    repo = _init_repo(tmp_path)
    (tmp_path / "seed.txt").write_text("seed\nextra\n")
    repo.git.add("seed.txt")
    out = amend(no_edit=True, repo_path=str(tmp_path))
    assert "Amended" in out


# --- force_push guard -----------------------------------------------------

def test_force_push_refuses_protected_branch(tmp_path):
    _init_repo(tmp_path)
    out = force_push(branch="main", repo_path=str(tmp_path))
    assert "protected" in out.lower()


def test_delete_remote_branch_refuses_protected(tmp_path):
    _init_repo(tmp_path)
    out = delete_remote_branch("main", repo_path=str(tmp_path))
    assert "protected" in out.lower()


# --- secret scan ----------------------------------------------------------

def test_pre_commit_secret_scan_flags_api_key(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "config.py").write_text('API_KEY = "abcdef1234567890abcdef"\n')
    findings = pre_commit_secret_scan(
        paths=["config.py"], repo_path=str(tmp_path)
    )
    assert any(f["path"] == "config.py" for f in findings)


def test_pre_commit_secret_scan_flags_suspicious_filename(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / ".env").write_text("HARMLESS=1\n")
    findings = pre_commit_secret_scan(
        paths=[".env"], repo_path=str(tmp_path)
    )
    assert any(f["pattern"] == "suspicious-filename" for f in findings)


def test_pre_commit_secret_scan_ignores_clean_files(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "clean.py").write_text("print('hello')\n")
    findings = pre_commit_secret_scan(
        paths=["clean.py"], repo_path=str(tmp_path)
    )
    assert findings == []


def test_pre_commit_secret_scan_unreadable_file_fails_closed(
    tmp_path, monkeypatch,
):
    """Unreadable files must surface as scan_error findings so the commit
    gate blocks by default — a safety-critical scan must fail closed."""
    _init_repo(tmp_path)
    target = tmp_path / "protected.py"
    target.write_text("print('ok')\n")

    real_read_text = Path.read_text

    def _fake_read_text(self, *a, **kw):
        if self.name == "protected.py":
            raise PermissionError("simulated unreadable file")
        return real_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", _fake_read_text)
    findings = pre_commit_secret_scan(
        paths=["protected.py"], repo_path=str(tmp_path),
    )
    assert any(
        f.get("kind") == "scan_error" and f["path"] == "protected.py"
        for f in findings
    ), findings
    # And the error message is captured, not swallowed.
    scan_errors = [f for f in findings if f.get("kind") == "scan_error"]
    assert "simulated unreadable file" in scan_errors[0]["error"]


def test_pre_commit_secret_scan_recurses_directory(tmp_path):
    """Passing a directory recursively scans every file under it."""
    _init_repo(tmp_path)
    subdir = tmp_path / "secrets_here"
    subdir.mkdir()
    (subdir / "nested.py").write_text(
        'API_KEY = "abcdef1234567890abcdef"\n'
    )
    (subdir / "clean.py").write_text("print('hi')\n")
    findings = pre_commit_secret_scan(
        paths=["secrets_here"], repo_path=str(tmp_path),
    )
    hit_paths = {f["path"] for f in findings}
    assert any("nested.py" in p for p in hit_paths), findings


def test_pre_commit_secret_scan_skips_dot_git_dir(tmp_path):
    """Walking a directory must not recurse into .git/ — pack files etc.
    are not something a contributor would stage, and the walk would
    otherwise be pathological."""
    _init_repo(tmp_path)
    # Sanity — the fixture created .git/ with content in it.
    assert (tmp_path / ".git").is_dir()
    findings = pre_commit_secret_scan(
        paths=["."], repo_path=str(tmp_path),
    )
    for f in findings:
        assert not f["path"].startswith(".git/"), (
            f"secret scan leaked into .git/: {f}"
        )


# --- conventional-commit validator (shared helper) ------------------------

def test_validate_conventional_message_happy_and_sad():
    from src.skills.git_skill import validate_conventional_message
    assert validate_conventional_message("feat: x") is True
    assert validate_conventional_message("fix(scope): y") is True
    assert validate_conventional_message("chore!: breaking") is True
    assert validate_conventional_message("random text") is False
    assert validate_conventional_message("") is False
    assert validate_conventional_message(None) is False  # type: ignore[arg-type]


# --- sanity: class surface exposes primitives -----------------------------

def test_gitskill_class_exposes_primitives():
    cls = git_skill.GitSkill
    for name in [
        "diff", "log", "classify_status", "stash_save", "stash_list",
        "stash_pop", "stash_drop", "reflog", "find_lost_commits",
        "branch_info", "list_stale_branches", "worktree_list",
        "worktree_prune", "rebase_onto", "rebase_continue",
        "rebase_abort", "rebase_skip", "cherry_pick", "revert",
        "conflict_files", "resolve_conflict", "amend", "force_push",
        "delete_remote_branch", "pre_commit_secret_scan",
    ]:
        assert hasattr(cls, name), f"GitSkill missing primitive: {name}"
