import git
import os

def git_commit(message: str, repo_path: str = ".") -> str:
    """Commit all changes with a conventional commit message."""
    try:
        repo = git.Repo(repo_path, search_parent_directories=True)
        if repo.is_dirty(untracked_files=True):
            repo.git.add(all=True)
            repo.index.commit(message)
            return f"Committed successfully: {message}\nNew commit: {repo.head.commit.hexsha[:8]}"
        else:
            return "No changes to commit (working tree clean)"
    except git.InvalidGitRepositoryError:
        return "Error: Not a git repository. Run 'git init' first."
    except Exception as e:
        return f"Git commit failed: {str(e)}"

    
def git_branch(name: str, repo_path: str = '../git_repo') -> str:
    """Create and switch to a new branch."""
    repo = git.Repo(repo_path)
    repo.git.checkout('-b', name)
    return f"Switched to branch: {name}"

# Add more: push, pr_create (via PyGitHub if remote), etc.
