import git
import os

def git_commit(message: str, repo_path: str = '../git_repo') -> str:
    """Commit changes with conventional commit message."""
    repo = git.Repo(repo_path)
    repo.git.add(A=True)
    repo.index.commit(message)
    return f"Committed: {message}"

def git_branch(name: str, repo_path: str = '../git_repo') -> str:
    """Create and switch to a new branch."""
    repo = git.Repo(repo_path)
    repo.git.checkout('-b', name)
    return f"Switched to branch: {name}"

# Add more: push, pr_create (via PyGitHub if remote), etc.
