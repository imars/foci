# src/skills/github_skill.py
"""GitHubSkill — wraps the `gh` CLI for issue and PR management.

Follows the singleton pattern of FileSkill, GitSkill, DependencySkill.
Gracefully degrades if `gh` is not installed or not authenticated.
"""
import json
import subprocess
import sys
from typing import Dict, List, Optional

# Default timeout for gh commands (seconds)
_GH_TIMEOUT = 60


class GitHubSkill:
    """Singleton wrapper around `gh` CLI for GitHub operations."""

    def __init__(self):
        self._gh_available: bool = self._check_gh()
        status = "ready" if self._gh_available else "unavailable (gh CLI not found or not authenticated)"
        print(f"🐙 [GitHubSkill] Initialized — {status}")

    def _check_gh(self) -> bool:
        """Check if gh CLI is installed and authenticated."""
        try:
            proc = subprocess.run(
                ["gh", "auth", "status"],
                capture_output=True, text=True, timeout=10,
            )
            return proc.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def _run_gh(self, args: List[str], input_text: Optional[str] = None) -> Dict:
        """Run a gh command. Returns {"ok": bool, "stdout": str, "stderr": str}."""
        if not self._gh_available:
            return {"ok": False, "stdout": "", "stderr": "gh CLI not available"}
        try:
            proc = subprocess.run(
                ["gh"] + args,
                capture_output=True, text=True,
                input=input_text, timeout=_GH_TIMEOUT,
            )
            return {
                "ok": proc.returncode == 0,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr": "gh command timed out"}
        except Exception as e:
            return {"ok": False, "stdout": "", "stderr": str(e)}

    def _parse_json(self, text: str) -> any:
        """Parse JSON from gh --json output. Returns parsed data or empty list/dict."""
        if not text:
            return []
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return []

    # === Issues ===

    def create_issue(self, title: str, body: str, labels: Optional[List[str]] = None,
                     repo: Optional[str] = None) -> Dict:
        """Create a GitHub issue. Returns {"ok", "number", "url"} or error."""
        # focus_015 inc.2: destructive_remote — gated through the matrix.
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("github_skill", "create_issue",
                    proactivity=current_proactivity())
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {"ok": False, "error": str(exc)}
            raise
        args = ["issue", "create", "--title", title, "--body", body]
        if labels:
            for label in labels:
                args.extend(["--label", label])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            # gh issue create outputs the URL
            url = result["stdout"]
            # Extract issue number from URL
            number = None
            if "/issues/" in url:
                try:
                    number = int(url.rstrip("/").split("/issues/")[-1])
                except (ValueError, IndexError):
                    pass
            return {"ok": True, "url": url, "number": number}
        return {"ok": False, "error": result["stderr"]}

    def list_issues(self, labels: Optional[List[str]] = None, state: str = "open",
                    limit: int = 30, repo: Optional[str] = None) -> List[Dict]:
        """List issues. Returns list of {number, title, labels, state, body, createdAt}."""
        args = ["issue", "list", "--state", state, "--limit", str(limit),
                "--json", "number,title,labels,state,body,createdAt"]
        if labels:
            for label in labels:
                args.extend(["--label", label])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        print(f"⚠️ [GitHubSkill] list_issues failed: {result['stderr']}")
        return []

    def read_issue(self, number: int, repo: Optional[str] = None) -> Dict:
        """Read a single issue with comments."""
        args = ["issue", "view", str(number),
                "--json", "number,title,body,labels,state,comments,createdAt"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        return {"ok": False, "error": result["stderr"]}

    def close_issue(self, number: int, comment: Optional[str] = None,
                    repo: Optional[str] = None) -> Dict:
        """Close an issue, optionally with a comment."""
        args = ["issue", "close", str(number)]
        if comment:
            args.extend(["--comment", comment])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"], "message": result["stdout"] or result["stderr"]}

    def add_comment(self, number: int, body: str,
                    repo: Optional[str] = None) -> Dict:
        """Add a comment to an issue."""
        args = ["issue", "comment", str(number), "--body", body]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"], "message": result["stdout"] or result["stderr"]}

    # === Pull Requests ===

    def create_pr(self, title: str, body: str, head: str, base: str = "main",
                  repo: Optional[str] = None) -> Dict:
        """Create a pull request. Returns {"ok", "number", "url"} or error."""
        # focus_015 inc.2: destructive_remote — gated through the matrix.
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("github_skill", "create_pr",
                    proactivity=current_proactivity())
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {"ok": False, "error": str(exc)}
            raise
        args = ["pr", "create", "--title", title, "--body", body,
                "--head", head, "--base", base]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            url = result["stdout"]
            number = None
            if "/pull/" in url:
                try:
                    number = int(url.rstrip("/").split("/pull/")[-1])
                except (ValueError, IndexError):
                    pass
            return {"ok": True, "url": url, "number": number}
        return {"ok": False, "error": result["stderr"]}

    def list_prs(self, state: str = "open", limit: int = 20,
                 repo: Optional[str] = None) -> List[Dict]:
        """List pull requests."""
        args = ["pr", "list", "--state", state, "--limit", str(limit),
                "--json", "number,title,state,headRefName,url"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        return []

    def merge_pr(self, number: int, method: str = "squash",
                 repo: Optional[str] = None) -> Dict:
        """Merge a pull request."""
        args = ["pr", "merge", str(number), f"--{method}"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"], "message": result["stdout"] or result["stderr"]}

    def pr_status(self, number: int, repo: Optional[str] = None) -> Dict:
        """Get PR status (mergeable, checks)."""
        args = ["pr", "view", str(number),
                "--json", "state,mergeable,statusCheckRollup,title"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        return {"ok": False, "error": result["stderr"]}

    # === Utility ===

    def search_issues(self, query: str, limit: int = 10,
                      repo: Optional[str] = None) -> List[Dict]:
        """Search issues by title/body text (for dedup checks)."""
        args = ["issue", "list", "--search", query, "--limit", str(limit),
                "--json", "number,title,state"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        return []


# Singleton
_github_skill_instance = None


def get_github_skill() -> GitHubSkill:
    global _github_skill_instance
    if _github_skill_instance is None:
        _github_skill_instance = GitHubSkill()
    return _github_skill_instance
