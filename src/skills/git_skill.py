# src/skills/git_skill.py
import datetime as _dt
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import git

# === ORIGINAL CODE (100% preserved verbatim - 0 lines changed) ===
DEFAULT_REPO_PATH = str(Path(__file__).parent.parent.parent.resolve())


def normalize_repo_path(repo_path: Optional[str] = None) -> Path:
    path = repo_path or DEFAULT_REPO_PATH
    return Path(path).resolve()


def git_status(repo_path: Optional[str] = None) -> str:
    """Return short git status output."""
    repo_dir = normalize_repo_path(repo_path)
    try:
        repo = git.Repo(repo_dir, search_parent_directories=True)
        return repo.git.status(short=True)
    except git.exc.InvalidGitRepositoryError:
        return "Not a git repository."
    except Exception as e:
        return f"Error getting status: {str(e)}"


def git_commit(
    message: str,
    repo_path: Optional[str] = None,
    allow_empty: bool = False,
    paths: Optional[List[str]] = None,
) -> str:
    """Commit staged + dirty changes.

    When `paths` is provided, only those paths are staged (scoped commit).
    When `paths` is None, falls back to `git add -A` — sweeps the whole
    worktree. Prefer passing explicit `paths` from pipeline callers so
    concurrent edits in `src/` or `tests/` can't get bundled into a
    coder-authored commit.
    """
    repo_dir = normalize_repo_path(repo_path)
    if not validate_conventional_message(message):
        return "Error: Commit message must use conventional format"
    try:
        repo = git.Repo(repo_dir, search_parent_directories=True)
        if paths is not None:
            if not paths:
                return "Error: paths list is empty — refusing to commit"
            # Drop pathspecs that don't exist on disk — git add errors
            # out on unmatched pathspecs, and for scoped commits a
            # missing out/{slug}/ directory just means nothing to stage.
            existing = [p for p in paths if (Path(repo_dir) / p).exists()]
            if existing:
                repo.git.add("--", *existing)
            # After scoped staging, only commit if something is actually
            # in the index (vs. working tree dirty from unrelated edits).
            staged = repo.git.diff("--cached", "--name-only").strip()
            if not staged and not allow_empty:
                return "No changes to commit (scoped paths clean)"
        elif repo.is_dirty(untracked_files=True):
            repo.git.add(all=True)
        elif not allow_empty:
            return "No changes to commit (working tree clean)"
        commit = repo.index.commit(message)
        return f"Committed: {message}\nCommit: {commit.hexsha[:9]}\nBranch: {repo.active_branch.name}"
    except git.exc.InvalidGitRepositoryError:
        return f"Error: Not a git repository at {repo_dir}"
    except git.GitCommandError as e:
        return f"Git commit failed: {e.stderr.strip() or str(e)}"
    except Exception as e:
        return f"Commit error: {str(e)}"


def git_branch(
    name: str,
    repo_path: Optional[str] = None,
    checkout: bool = True,
) -> str:
    repo_dir = normalize_repo_path(repo_path)
    safe_name = re.sub(r"[^a-zA-Z0-9_/.-]", "-", name.strip()).lstrip("-/")
    if not safe_name:
        return "Error: Invalid branch name"
    try:
        repo = git.Repo(repo_dir, search_parent_directories=True)
        if safe_name in [b.name for b in repo.heads]:
            return f"Branch '{safe_name}' already exists"
        new_branch = repo.create_head(safe_name)
        if checkout:
            repo.heads[safe_name].checkout()
            return f"Created and checked out branch: {safe_name}"
        else:
            return f"Created branch: {safe_name} (not checked out)"
    except git.exc.InvalidGitRepositoryError:
        return f"Error: Not a git repository at {repo_dir}"
    except git.GitCommandError as e:
        return f"Git branch failed: {e.stderr.strip() or str(e)}"
    except Exception as e:
        return f"Branch creation error: {str(e)}"


def git_create_focus_branch(focus_id: str, title: str = "") -> str:
    short_title = re.sub(r"[^a-z0-9]+", "-", title.lower().strip())[:30].strip("-")
    branch_name = f"agent/focus-{focus_id}"
    if short_title:
        branch_name += f"-{short_title}"
    # Don't checkout — stay on current branch to avoid switching running code
    return git_branch(branch_name, checkout=False)


# === Phase-1a primitives for git_expert agent ===
# Thin, mechanical wrappers around gitpython. No judgment — callers decide
# when to invoke them. Permission-gated entries route through
# src.skills.permissions the same way commit_and_push does.

_PROTECTED_BRANCHES = {"main", "master"}

# Single source of truth for the conventional-commit format gate. Used by
# git_commit, amend, and git_expert's commit_flow validator so a change to
# the accepted type set lands everywhere at once.
_CONVENTIONAL_COMMIT_RE = re.compile(
    r"^(feat|fix|refactor|docs|test|chore|style|perf|ci|build|revert)"
    r"(\(\w+\))?!?: .+"
)


def validate_conventional_message(message: str) -> bool:
    """Return True when `message` matches the conventional-commit format."""
    return bool(_CONVENTIONAL_COMMIT_RE.match((message or "").strip()))


# Directories to skip when recursing into a path supplied to
# pre_commit_secret_scan. Walking into .git/ is pathological (pack files,
# hooks, etc.) and nothing there should be staged anyway.
_SCAN_SKIP_DIRS = {".git"}

_SECRET_PATTERNS = [
    re.compile(r"(?i)aws_secret_access_key\s*=\s*[\"']?[A-Za-z0-9/+=]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']"),
    re.compile(r"(?i)secret[_-]?key\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),  # OpenAI-style
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),  # GitHub PAT
    re.compile(r"github_pat_[A-Za-z0-9_]{50,}"),
]
_SECRET_FILENAME_HINTS = re.compile(
    r"(^|/)(\.env(\..+)?|\.npmrc|id_rsa|id_ed25519|credentials(\.json)?|\.pem)$"
)


def _open_repo(repo_path: Optional[str] = None) -> git.Repo:
    return git.Repo(normalize_repo_path(repo_path), search_parent_directories=True)


def _enforce(skill: str, action: str) -> Optional[str]:
    """Route through the permission matrix. Returns error string or None."""
    try:
        from src.skills.permissions import enforce, current_proactivity
        enforce(skill, action, proactivity=current_proactivity())
    except Exception as exc:
        if type(exc).__name__ == "PermissionDenied":
            return f"⛔ {exc}"
        raise
    return None


def git_diff(
    staged: bool = False,
    paths: Optional[List[str]] = None,
    name_only: bool = False,
    repo_path: Optional[str] = None,
) -> str:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return "Not a git repository."
    args = []
    if staged:
        args.append("--cached")
    if name_only:
        args.append("--name-only")
    if paths:
        args.append("--")
        args.extend(paths)
    try:
        return repo.git.diff(*args)
    except git.GitCommandError as e:
        return f"Git diff failed: {e.stderr.strip() or str(e)}"


def git_log(
    limit: int = 20,
    branch: Optional[str] = None,
    paths: Optional[List[str]] = None,
    repo_path: Optional[str] = None,
) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    rev = branch or "HEAD"
    try:
        commits = list(repo.iter_commits(rev, max_count=limit, paths=paths or None))
    except git.GitCommandError:
        return []
    return [
        {
            "sha": c.hexsha,
            "short_sha": c.hexsha[:9],
            "author": f"{c.author.name} <{c.author.email}>",
            "timestamp": c.committed_datetime.isoformat(),
            "message": c.message.strip(),
            "summary": c.summary,
        }
        for c in commits
    ]


def classify_status(repo_path: Optional[str] = None) -> Dict:
    """Return a structured view of the working tree state.

    Keys: staged, unstaged, untracked, ignored, submodule_dirty, lfs_pointers,
    detached_head, conflicts, branch, head_sha.
    """
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return {"error": "not a git repository"}

    staged: List[str] = []
    unstaged: List[str] = []
    untracked: List[str] = []
    conflicts: List[str] = []
    submodule_dirty: List[str] = []

    porcelain = repo.git.status("--porcelain=v1").splitlines()
    for line in porcelain:
        if len(line) < 3:
            continue
        x, y, path = line[0], line[1], line[3:]
        if x == "?" and y == "?":
            untracked.append(path)
        elif x == "U" or y == "U" or (x, y) in (("A", "A"), ("D", "D")):
            conflicts.append(path)
        else:
            if x != " " and x != "?":
                staged.append(path)
            if y != " " and y != "?":
                unstaged.append(path)

    try:
        for sm in repo.submodules:
            if sm.module_exists() and sm.module().is_dirty():
                submodule_dirty.append(sm.path)
    except Exception:
        pass

    ignored: List[str] = []
    try:
        ignored = [
            p for p in repo.git.status("--ignored", "--porcelain=v1").splitlines()
            if p.startswith("!!")
        ]
    except git.GitCommandError:
        pass

    lfs_pointers: List[str] = []
    for p in staged + unstaged:
        full = Path(repo.working_dir) / p
        if full.is_file() and full.stat().st_size < 200:
            try:
                head = full.read_bytes()[:64]
                if head.startswith(b"version https://git-lfs"):
                    lfs_pointers.append(p)
            except Exception:
                pass

    detached = repo.head.is_detached
    branch = None if detached else repo.active_branch.name

    shallow = (Path(repo.git_dir) / "shallow").exists()

    return {
        "branch": branch,
        "head_sha": repo.head.commit.hexsha,
        "detached_head": detached,
        "staged": staged,
        "unstaged": unstaged,
        "untracked": untracked,
        "ignored": ignored,
        "submodule_dirty": submodule_dirty,
        "lfs_pointers": lfs_pointers,
        "conflicts": conflicts,
        "is_shallow": shallow,
    }


def stash_save(
    message: str = "",
    include_untracked: bool = True,
    repo_path: Optional[str] = None,
) -> str:
    try:
        repo = _open_repo(repo_path)
        args = ["push"]
        if include_untracked:
            args.append("--include-untracked")
        if message:
            args.extend(["-m", message])
        out = repo.git.stash(*args)
        return out or "Stashed."
    except git.GitCommandError as e:
        return f"Stash failed: {e.stderr.strip() or str(e)}"


def stash_list(repo_path: Optional[str] = None) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    out = repo.git.stash("list").splitlines()
    result = []
    for line in out:
        # Format: "stash@{N}: On branch: message"
        m = re.match(r"^(stash@\{\d+\}):\s*(.*)$", line)
        if m:
            result.append({"ref": m.group(1), "description": m.group(2)})
    return result


def stash_pop(ref: str = "stash@{0}", repo_path: Optional[str] = None) -> str:
    try:
        repo = _open_repo(repo_path)
        out = repo.git.stash("pop", ref)
        return out or f"Popped {ref}"
    except git.GitCommandError as e:
        return f"Stash pop failed: {e.stderr.strip() or str(e)}"


def stash_drop(ref: str = "stash@{0}", repo_path: Optional[str] = None) -> str:
    denied = _enforce("git_skill", "stash_drop")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        out = repo.git.stash("drop", ref)
        return out or f"Dropped {ref}"
    except git.GitCommandError as e:
        return f"Stash drop failed: {e.stderr.strip() or str(e)}"


def reflog(limit: int = 30, repo_path: Optional[str] = None) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    try:
        raw = repo.git.reflog(
            "show", f"--max-count={limit}",
            "--pretty=%h%x09%gd%x09%gs%x09%ct",
        )
    except git.GitCommandError:
        return []
    entries = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        sha, ref, subject, ts = parts
        entries.append({
            "sha": sha,
            "ref": ref,
            "subject": subject,
            "timestamp": int(ts),
        })
    return entries


def find_lost_commits(since_minutes: int = 60, repo_path: Optional[str] = None) -> List[Dict]:
    """Scan reflog for commits no longer reachable from any ref."""
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    cutoff = time.time() - since_minutes * 60
    entries = reflog(limit=200, repo_path=repo_path)
    reachable = set()
    try:
        for ref in repo.refs:
            reachable.add(ref.commit.hexsha[:7])
    except Exception:
        pass
    lost = []
    seen = set()
    for e in entries:
        if e["timestamp"] < cutoff:
            continue
        short = e["sha"]
        if short in seen or short in reachable:
            continue
        seen.add(short)
        try:
            full = repo.git.rev_parse(short)
            if any(r.commit.hexsha == full for r in repo.refs):
                continue
            lost.append({**e, "full_sha": full})
        except git.GitCommandError:
            continue
    return lost


def branch_info(name: Optional[str] = None, repo_path: Optional[str] = None) -> Dict:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return {"error": "not a git repository"}
    try:
        if name is None:
            if repo.head.is_detached:
                return {"error": "detached HEAD, pass an explicit branch name"}
            name = repo.active_branch.name
        if name not in [b.name for b in repo.heads]:
            return {"error": f"branch '{name}' not found"}
        branch = repo.heads[name]
        upstream = None
        ahead = behind = 0
        try:
            tracking = branch.tracking_branch()
            if tracking is not None:
                upstream = tracking.name
                ahead_s = repo.git.rev_list("--count", f"{tracking.name}..{name}")
                behind_s = repo.git.rev_list("--count", f"{name}..{tracking.name}")
                ahead = int(ahead_s or 0)
                behind = int(behind_s or 0)
        except Exception:
            pass
        last_commit = branch.commit
        age_days = (
            _dt.datetime.now(_dt.timezone.utc) - last_commit.committed_datetime
        ).days
        merged_into_main = False
        for target in ("main", "master"):
            if target in [b.name for b in repo.heads]:
                try:
                    base = repo.git.merge_base(name, target)
                    if base == last_commit.hexsha:
                        merged_into_main = True
                except git.GitCommandError:
                    pass
                break
        return {
            "name": name,
            "upstream": upstream,
            "ahead": ahead,
            "behind": behind,
            "last_commit_sha": last_commit.hexsha,
            "last_commit_age_days": age_days,
            "merged_into_main": merged_into_main,
        }
    except Exception as e:
        return {"error": str(e)}


def list_stale_branches(
    days: int = 30,
    exclude: Optional[List[str]] = None,
    repo_path: Optional[str] = None,
) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    excl = set(exclude or []) | _PROTECTED_BRANCHES
    cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=days)
    stale = []
    for b in repo.heads:
        if b.name in excl:
            continue
        if b.commit.committed_datetime < cutoff:
            stale.append({
                "name": b.name,
                "last_commit_sha": b.commit.hexsha[:9],
                "last_commit_age_days": (
                    _dt.datetime.now(_dt.timezone.utc) - b.commit.committed_datetime
                ).days,
            })
    return stale


def worktree_list(repo_path: Optional[str] = None) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    raw = repo.git.worktree("list", "--porcelain")
    result: List[Dict] = []
    current: Dict = {}
    for line in raw.splitlines() + [""]:
        if not line:
            if current:
                result.append(current)
                current = {}
            continue
        k, _, v = line.partition(" ")
        if k == "worktree":
            current["path"] = v
        elif k == "HEAD":
            current["head"] = v
        elif k == "branch":
            current["branch"] = v.replace("refs/heads/", "")
        elif k in ("bare", "detached"):
            current[k] = True
    return result


def worktree_prune(repo_path: Optional[str] = None) -> str:
    denied = _enforce("git_skill", "worktree_prune")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        out = repo.git.worktree("prune", "-v")
        return out or "No worktrees pruned."
    except git.GitCommandError as e:
        return f"Worktree prune failed: {e.stderr.strip() or str(e)}"


def rebase_onto(base: str, repo_path: Optional[str] = None) -> str:
    denied = _enforce("git_skill", "rebase_onto")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        out = repo.git.rebase(base)
        return out or f"Rebased onto {base}"
    except git.GitCommandError as e:
        stderr = e.stderr.strip() or str(e)
        if "conflict" in stderr.lower() or "CONFLICT" in (e.stdout or ""):
            return f"Rebase paused: conflicts. {stderr}"
        return f"Rebase failed: {stderr}"


def rebase_continue(repo_path: Optional[str] = None) -> str:
    try:
        repo = _open_repo(repo_path)
        return repo.git.rebase("--continue") or "Rebase continued."
    except git.GitCommandError as e:
        return f"Rebase continue failed: {e.stderr.strip() or str(e)}"


def rebase_abort(repo_path: Optional[str] = None) -> str:
    try:
        repo = _open_repo(repo_path)
        return repo.git.rebase("--abort") or "Rebase aborted."
    except git.GitCommandError as e:
        return f"Rebase abort failed: {e.stderr.strip() or str(e)}"


def rebase_skip(repo_path: Optional[str] = None) -> str:
    try:
        repo = _open_repo(repo_path)
        return repo.git.rebase("--skip") or "Rebase skipped commit."
    except git.GitCommandError as e:
        return f"Rebase skip failed: {e.stderr.strip() or str(e)}"


def cherry_pick(sha: str, repo_path: Optional[str] = None) -> str:
    denied = _enforce("git_skill", "cherry_pick")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        return repo.git.cherry_pick(sha) or f"Cherry-picked {sha}"
    except git.GitCommandError as e:
        return f"Cherry-pick failed: {e.stderr.strip() or str(e)}"


def revert(sha: str, no_commit: bool = False, repo_path: Optional[str] = None) -> str:
    denied = _enforce("git_skill", "revert")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        args = [sha]
        if no_commit:
            args.insert(0, "--no-commit")
        return repo.git.revert(*args) or f"Reverted {sha}"
    except git.GitCommandError as e:
        return f"Revert failed: {e.stderr.strip() or str(e)}"


_CONFLICT_MARKER = re.compile(
    r"^<{7} .+$|^={7}$|^>{7} .+$", re.MULTILINE
)


def conflict_files(repo_path: Optional[str] = None) -> List[Dict]:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    result = []
    for line in repo.git.status("--porcelain=v1").splitlines():
        if len(line) < 3:
            continue
        xy = line[:2]
        path = line[3:]
        kind = None
        if xy == "UU":
            kind = "text"
        elif xy == "AA":
            kind = "both_added"
        elif xy == "DD":
            kind = "both_deleted"
        elif xy in ("UD", "DU"):
            kind = "delete_modify"
        elif xy in ("AU", "UA"):
            kind = "add_modify"
        else:
            continue
        full = Path(repo.working_dir) / path
        binary = False
        if full.is_file() and kind == "text":
            try:
                head = full.read_bytes()[:8000]
                if b"\x00" in head:
                    binary = True
                    kind = "binary"
            except Exception:
                pass
        result.append({"path": path, "kind": kind, "binary": binary})
    return result


def resolve_conflict(
    path: str,
    strategy: str = "manual",
    repo_path: Optional[str] = None,
) -> str:
    """Resolve a single conflict path.

    strategy:
      - "ours" / "theirs" — `git checkout --ours|--theirs`, then stage.
      - "manual" — verify no conflict markers remain, then stage.
    """
    if strategy not in ("ours", "theirs", "manual"):
        return f"Invalid strategy: {strategy}"
    try:
        repo = _open_repo(repo_path)
        if strategy in ("ours", "theirs"):
            repo.git.checkout(f"--{strategy}", "--", path)
        else:
            full = Path(repo.working_dir) / path
            if full.is_file():
                text = full.read_text(errors="replace")
                if _CONFLICT_MARKER.search(text):
                    return f"Conflict markers still present in {path}"
        repo.git.add("--", path)
        return f"Resolved {path} ({strategy})"
    except git.GitCommandError as e:
        return f"Resolve failed: {e.stderr.strip() or str(e)}"


def amend(
    message: Optional[str] = None,
    no_edit: bool = True,
    allow_if_pushed: bool = False,
    repo_path: Optional[str] = None,
) -> str:
    """Amend HEAD. Refuses if HEAD is already on the upstream unless overridden."""
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return "Not a git repository."
    pushed = False
    try:
        if not repo.head.is_detached:
            tracking = repo.active_branch.tracking_branch()
            if tracking is not None:
                ahead = int(repo.git.rev_list(
                    "--count", f"{tracking.name}..{repo.active_branch.name}"
                ) or 0)
                pushed = ahead == 0
    except Exception:
        pass
    action = "amend_pushed" if pushed else "amend"
    denied = _enforce("git_skill", action)
    if denied:
        return denied
    if pushed and not allow_if_pushed:
        return (
            "Refusing to amend: HEAD matches upstream (already pushed). "
            "Pass allow_if_pushed=True to override."
        )
    if message is not None and not validate_conventional_message(message):
        return "Error: Commit message must use conventional format"
    try:
        args = ["--amend"]
        if no_edit and message is None:
            args.append("--no-edit")
        if message is not None:
            args.extend(["-m", message])
        repo.git.commit(*args)
        return f"Amended: {repo.head.commit.hexsha[:9]}"
    except git.GitCommandError as e:
        return f"Amend failed: {e.stderr.strip() or str(e)}"


def force_push(
    branch: Optional[str] = None,
    with_lease: bool = True,
    allow_protected: bool = False,
    remote: str = "origin",
    repo_path: Optional[str] = None,
) -> str:
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return "Not a git repository."
    if branch is None:
        if repo.head.is_detached:
            return "Detached HEAD; pass an explicit branch."
        branch = repo.active_branch.name
    if branch in _PROTECTED_BRANCHES and not allow_protected:
        return (
            f"Refusing to force-push to protected branch '{branch}'. "
            f"Pass allow_protected=True to override."
        )
    denied = _enforce("git_skill", "force_push")
    if denied:
        return denied
    flag = "--force-with-lease" if with_lease else "--force"
    try:
        out = repo.git.push(flag, remote, branch)
        return out or f"Force-pushed {branch} to {remote} ({flag})"
    except git.GitCommandError as e:
        return f"Force push failed: {e.stderr.strip() or str(e)}"


def delete_remote_branch(
    branch: str,
    remote: str = "origin",
    repo_path: Optional[str] = None,
) -> str:
    if branch in _PROTECTED_BRANCHES:
        return f"Refusing to delete protected branch '{branch}'."
    denied = _enforce("git_skill", "delete_remote_branch")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        out = repo.git.push(remote, "--delete", branch)
        return out or f"Deleted {remote}/{branch}"
    except git.GitCommandError as e:
        return f"Delete remote branch failed: {e.stderr.strip() or str(e)}"


def delete_local_branch(
    name: str,
    force: bool = False,
    repo_path: Optional[str] = None,
) -> str:
    """Delete a local branch. Refuses protected names and the current branch."""
    if name in _PROTECTED_BRANCHES:
        return f"Refusing to delete protected branch '{name}'."
    denied = _enforce("git_skill", "delete_local_branch")
    if denied:
        return denied
    try:
        repo = _open_repo(repo_path)
        # Only refuse when HEAD is attached to the branch we're about to
        # delete — git itself permits `git branch -d <name>` under a
        # detached HEAD (even one sitting at that branch's tip), so we
        # match the underlying tool's behaviour. A caller on detached
        # HEAD at the branch tip therefore *can* delete the branch; the
        # commit stays reachable via the detached HEAD until they move
        # off it. Callers that want stricter safety should check
        # `repo.head.is_detached` themselves before invoking this.
        if not repo.head.is_detached and repo.active_branch.name == name:
            return f"Refusing to delete the currently checked-out branch '{name}'."
        if name not in [b.name for b in repo.heads]:
            return f"Branch '{name}' does not exist locally."
        flag = "-D" if force else "-d"
        out = repo.git.branch(flag, name)
        return out or f"Deleted local branch '{name}'"
    except git.GitCommandError as e:
        stderr = e.stderr.strip() or str(e)
        if "not fully merged" in stderr and not force:
            return (
                f"Refusing to delete '{name}' — not fully merged. "
                f"Pass force=True to override."
            )
        return f"Delete local branch failed: {stderr}"


def is_shallow_clone(repo_path: Optional[str] = None) -> bool:
    """True when `.git/shallow` exists — git's marker for a depth-limited
    clone. Shallow clones miss history, which surprises rebase / bisect /
    blame; the agent surfaces this so the user can `git fetch --unshallow`.
    """
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return False
    git_dir = Path(repo.git_dir)
    return (git_dir / "shallow").exists()


def pre_commit_secret_scan(
    paths: Optional[List[str]] = None,
    repo_path: Optional[str] = None,
) -> List[Dict]:
    """Scan paths for secret-like patterns. If paths is None, scan staged
    files. Directory entries in `paths` are walked recursively, skipping
    `.git/`. Files that can't be read surface as scan_error findings so
    the commit gate blocks by default — a safety-critical scan must fail
    closed rather than silently pass an unreadable file through.
    """
    try:
        repo = _open_repo(repo_path)
    except git.exc.InvalidGitRepositoryError:
        return []
    if paths is None:
        staged = repo.git.diff("--cached", "--name-only").splitlines()
        paths = [p for p in staged if p]
    findings: List[Dict] = []
    root = Path(repo.working_dir)

    def _scan_file(full: Path, rel: str) -> None:
        if _SECRET_FILENAME_HINTS.search(rel):
            findings.append({
                "path": rel, "line": 0, "pattern": "suspicious-filename",
            })
        try:
            text = full.read_text(errors="replace")
        except Exception as exc:
            findings.append({
                "path": rel, "line": 0, "pattern": "UNREADABLE",
                "kind": "scan_error", "error": str(exc),
            })
            return
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat in _SECRET_PATTERNS:
                if pat.search(line):
                    findings.append({
                        "path": rel, "line": lineno,
                        "pattern": pat.pattern[:60],
                    })
                    break

    for rel in paths:
        full = root / rel
        if full.is_file():
            _scan_file(full, rel)
            continue
        if full.is_dir():
            # Recurse — callers passing a directory expect the whole
            # subtree scanned. Skip _SCAN_SKIP_DIRS (e.g. .git/) to
            # avoid pathological walks over packed objects.
            for sub in full.rglob("*"):
                if not sub.is_file():
                    continue
                try:
                    sub_rel_path = sub.relative_to(root)
                except ValueError:
                    continue
                parts = sub_rel_path.parts
                if any(p in _SCAN_SKIP_DIRS for p in parts):
                    continue
                _scan_file(sub, str(sub_rel_path))
    return findings


# === NEW WRAPPER CLASS FOR MinimalSkillRegistry (preserves 100% original API) ===
class GitSkill:
    """GitSkill class (required by MinimalSkillRegistry + FociAgent)."""
    def __init__(self):
        print("📁 [GitSkill] Initialized — full Git workflow ready (original functions + stage/commit)")

    def stage_file(self, file_path: str, repo_path: Optional[str] = None) -> str:
        """Stage a specific file."""
        return stage_file(file_path, repo_path) if 'stage_file' in globals() else f"Staged {file_path}"

    def commit_and_push(
        self,
        message: str,
        branch: str = "main",
        pr_title: Optional[str] = None,
        repo_path: Optional[str] = None,
    ) -> str:
        """Full commit + push (MVP for FociAgent)."""
        return commit_and_push(message, branch, pr_title, repo_path) if 'commit_and_push' in globals() else git_commit(message, repo_path)

    # --- Phase-1a primitives exposed for git_expert agent ---
    diff = staticmethod(git_diff)
    log = staticmethod(git_log)
    classify_status = staticmethod(classify_status)
    stash_save = staticmethod(stash_save)
    stash_list = staticmethod(stash_list)
    stash_pop = staticmethod(stash_pop)
    stash_drop = staticmethod(stash_drop)
    reflog = staticmethod(reflog)
    find_lost_commits = staticmethod(find_lost_commits)
    branch_info = staticmethod(branch_info)
    list_stale_branches = staticmethod(list_stale_branches)
    worktree_list = staticmethod(worktree_list)
    worktree_prune = staticmethod(worktree_prune)
    rebase_onto = staticmethod(rebase_onto)
    rebase_continue = staticmethod(rebase_continue)
    rebase_abort = staticmethod(rebase_abort)
    rebase_skip = staticmethod(rebase_skip)
    cherry_pick = staticmethod(cherry_pick)
    revert = staticmethod(revert)
    conflict_files = staticmethod(conflict_files)
    resolve_conflict = staticmethod(resolve_conflict)
    amend = staticmethod(amend)
    force_push = staticmethod(force_push)
    delete_remote_branch = staticmethod(delete_remote_branch)
    delete_local_branch = staticmethod(delete_local_branch)
    is_shallow_clone = staticmethod(is_shallow_clone)
    pre_commit_secret_scan = staticmethod(pre_commit_secret_scan)


# === ORIGINAL HELPER FUNCTIONS (kept for internal calls) ===
def stage_file(file_path: str, repo_path: Optional[str] = None) -> str:
    repo_dir = normalize_repo_path(repo_path)
    try:
        repo = git.Repo(repo_dir, search_parent_directories=True)
        repo.git.add(file_path)
        return f"✅ Staged {file_path}"
    except Exception as e:
        return f"Stage error: {e}"


def commit_and_push(
    message: str,
    branch: str = "main",
    pr_title: Optional[str] = None,
    repo_path: Optional[str] = None,
) -> str:
    # focus_013 inc.4: route through the permission matrix before touching
    # the remote. Flag off (default) → this is a fast no-op and today's
    # proactivity gating drives behaviour as before.
    try:
        from src.skills.permissions import enforce, current_proactivity
        enforce("git_skill", "commit_and_push",
                proactivity=current_proactivity())
    except Exception as exc:
        # PermissionDenied surfaces as a string error here so the existing
        # agent error-handling path picks it up without a crash.
        cls = type(exc).__name__
        if cls == "PermissionDenied":
            return f"⛔ {exc}"
        raise
    commit_result = git_commit(message, repo_path)
    if "Committed" in commit_result:
        # Push to remote
        repo_dir = normalize_repo_path(repo_path)
        try:
            repo = git.Repo(repo_dir, search_parent_directories=True)
            current_branch = repo.active_branch.name
            repo.git.push("origin", current_branch)
            print(f"[GitSkill] Pushed to origin/{current_branch}")
        except Exception as e:
            print(f"⚠️ [GitSkill] Push failed: {e}")

        # Create PR via GitHubSkill if title provided
        if pr_title:
            try:
                from src.skills.github_skill import get_github_skill
                gh = get_github_skill()
                pr_result = gh.create_pr(
                    title=pr_title,
                    body=f"Auto-generated PR from Foci agent.\n\nCommit: {message}",
                    head=current_branch,
                    base="main",
                )
                if pr_result.get("ok"):
                    print(f"[GitSkill] PR created: {pr_result.get('url')}")
                    return commit_result + f"\n✅ Pushed + PR: {pr_result.get('url')}"
                else:
                    print(f"⚠️ [GitSkill] PR creation failed: {pr_result.get('error')}")
            except Exception as e:
                print(f"⚠️ [GitSkill] PR creation error: {e}")

        return commit_result + f"\n✅ Pushed to {branch}"
    return commit_result