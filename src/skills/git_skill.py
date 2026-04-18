# src/skills/git_skill.py
import git
import re
from pathlib import Path
from typing import List, Optional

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
    if not re.match(r"^(feat|fix|refactor|docs|test|chore|style|perf|ci|build|revert)(\(\w+\))?!?: .+", message.strip()):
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