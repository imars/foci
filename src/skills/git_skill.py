# src/skills/git_skill.py
import git
import re
from pathlib import Path
from typing import Optional

# Use the project root (foci/) as the default repo
# This assumes the script is run from the foci directory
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
) -> str:
    """
    Stage all changes and create a commit.
    Enforces conventional commit style.
    """
    repo_dir = normalize_repo_path(repo_path)

    # Enforce conventional commit prefix
    if not re.match(r"^(feat|fix|refactor|docs|test|chore|style|perf|ci|build|revert)(\(\w+\))?!?: .+", message.strip()):
        return "Error: Commit message must use conventional format (e.g. 'feat: add login endpoint')"

    try:
        repo = git.Repo(repo_dir, search_parent_directories=True)

        if repo.is_dirty(untracked_files=True):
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
    """
    Create a new branch. Name is sanitized.
    """
    repo_dir = normalize_repo_path(repo_path)

    # Sanitize branch name (safe for git)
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
    """
    Convenience function: create branch for a specific Focus.
    Format: agent/focus-<id>-<sanitized-title>
    """
    short_title = re.sub(r"[^a-z0-9]+", "-", title.lower().strip())[:30].strip("-")
    branch_name = f"agent/focus-{focus_id}"
    if short_title:
        branch_name += f"-{short_title}"

    return git_branch(branch_name, checkout=True)