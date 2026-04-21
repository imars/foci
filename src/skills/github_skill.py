# src/skills/github_skill.py
"""GitHubSkill — wraps the `gh` CLI for issue and PR management.

Follows the singleton pattern of FileSkill, GitSkill, DependencySkill.
Gracefully degrades if `gh` is not installed or not authenticated.
"""
import json
import re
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


    # === Phase-1b: PR review, merge-readiness, check-runs ===

    def _enforce(self, action: str) -> Optional[Dict]:
        """Route through the permission matrix. Returns error dict or None."""
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("github_skill", action, proactivity=current_proactivity())
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {"ok": False, "error": str(exc)}
            raise
        return None

    def pr_mergeable_detail(self, number: int, repo: Optional[str] = None) -> Dict:
        """Expanded mergeability view: state, review decision, checks, conflicts, draft."""
        args = ["pr", "view", str(number),
                "--json", "state,mergeable,mergeStateStatus,reviewDecision,"
                         "isDraft,statusCheckRollup,headRefName,baseRefName,"
                         "title,url"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"]) or {}
        return {"ok": False, "error": result["stderr"]}

    def pr_files(self, number: int, repo: Optional[str] = None) -> List[Dict]:
        """List changed files with additions/deletions."""
        args = ["pr", "view", str(number), "--json", "files"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            data = self._parse_json(result["stdout"]) or {}
            return data.get("files", []) if isinstance(data, dict) else []
        return []

    def pr_diff(self, number: int, repo: Optional[str] = None) -> str:
        """Full unified diff for the PR."""
        args = ["pr", "diff", str(number)]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return result["stdout"] if result["ok"] else ""

    def pr_checks(self, number: int, repo: Optional[str] = None) -> List[Dict]:
        """List check runs with status, conclusion, and URL."""
        args = ["pr", "checks", str(number), "--json",
                "name,state,conclusion,status,link,workflow,completedAt"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            parsed = self._parse_json(result["stdout"])
            return parsed if isinstance(parsed, list) else []
        return []

    def pr_review_threads(self, number: int, repo: Optional[str] = None) -> List[Dict]:
        """Fetch review threads with resolved state + comments. GraphQL."""
        owner_repo = repo or self._current_repo()
        if not owner_repo:
            return []
        owner, name = owner_repo.split("/", 1)
        query = """
        query($owner:String!,$repo:String!,$num:Int!) {
          repository(owner:$owner,name:$repo) {
            pullRequest(number:$num) {
              reviewThreads(first:100) {
                nodes {
                  id isResolved isOutdated path line
                  comments(first:50) {
                    nodes { id author{login} body createdAt }
                  }
                }
              }
            }
          }
        }
        """
        result = self._run_gh([
            "api", "graphql",
            "-f", f"query={query}",
            "-F", f"owner={owner}", "-F", f"repo={name}",
            "-F", f"num={number}",
        ])
        if not result["ok"]:
            return []
        data = self._parse_json(result["stdout"]) or {}
        try:
            nodes = data["data"]["repository"]["pullRequest"]["reviewThreads"]["nodes"]
        except (KeyError, TypeError):
            return []
        return nodes

    def pr_submit_review(
        self,
        number: int,
        event: str = "COMMENT",
        body: str = "",
        repo: Optional[str] = None,
    ) -> Dict:
        """Submit a review. event ∈ {APPROVE, REQUEST_CHANGES, COMMENT}."""
        denied = self._enforce("pr_submit_review")
        if denied:
            return denied
        evt = event.upper()
        if evt not in ("APPROVE", "REQUEST_CHANGES", "COMMENT"):
            return {"ok": False, "error": f"invalid event: {event}"}
        flag_map = {
            "APPROVE": "--approve",
            "REQUEST_CHANGES": "--request-changes",
            "COMMENT": "--comment",
        }
        args = ["pr", "review", str(number), flag_map[evt]]
        if body:
            args.extend(["--body", body])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_add_review_comment(
        self,
        number: int,
        path: str,
        line: int,
        body: str,
        side: str = "RIGHT",
        commit_sha: Optional[str] = None,
        repo: Optional[str] = None,
    ) -> Dict:
        """Post a single inline review comment via REST API."""
        denied = self._enforce("pr_add_review_comment")
        if denied:
            return denied
        owner_repo = repo or self._current_repo()
        if not owner_repo:
            return {"ok": False, "error": "repo not determined"}
        if commit_sha is None:
            detail = self.pr_mergeable_detail(number, repo=owner_repo)
            commit_sha = (detail or {}).get("headRefOid") or ""
            if not commit_sha:
                info = self._run_gh([
                    "pr", "view", str(number),
                    "--repo", owner_repo, "--json", "commits",
                ])
                if info["ok"]:
                    commits = self._parse_json(info["stdout"]) or {}
                    nodes = commits.get("commits", []) if isinstance(commits, dict) else []
                    if nodes:
                        commit_sha = nodes[-1].get("oid", "")
        if not commit_sha:
            return {"ok": False, "error": "could not determine head commit SHA"}
        args = [
            "api", f"repos/{owner_repo}/pulls/{number}/comments",
            "-X", "POST",
            "-f", f"body={body}",
            "-f", f"commit_id={commit_sha}",
            "-f", f"path={path}",
            "-F", f"line={line}",
            "-f", f"side={side.upper()}",
        ]
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_reply_to_thread(
        self, thread_id: str, body: str, repo: Optional[str] = None,
    ) -> Dict:
        """Reply to an existing review thread (GraphQL mutation)."""
        denied = self._enforce("pr_reply_to_thread")
        if denied:
            return denied
        mutation = (
            "mutation($tid:ID!,$body:String!){"
            " addPullRequestReviewThreadReply(input:{pullRequestReviewThreadId:$tid,body:$body})"
            " { comment { id } } }"
        )
        result = self._run_gh([
            "api", "graphql",
            "-f", f"query={mutation}",
            "-f", f"tid={thread_id}",
            "-f", f"body={body}",
        ])
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_resolve_thread(
        self, thread_id: str, repo: Optional[str] = None,
    ) -> Dict:
        """Mark a review thread resolved (GraphQL mutation)."""
        denied = self._enforce("pr_resolve_thread")
        if denied:
            return denied
        mutation = (
            "mutation($tid:ID!){"
            " resolveReviewThread(input:{threadId:$tid})"
            " { thread { id isResolved } } }"
        )
        result = self._run_gh([
            "api", "graphql",
            "-f", f"query={mutation}",
            "-f", f"tid={thread_id}",
        ])
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_update(
        self,
        number: int,
        title: Optional[str] = None,
        body: Optional[str] = None,
        base: Optional[str] = None,
        repo: Optional[str] = None,
    ) -> Dict:
        """Edit PR metadata."""
        denied = self._enforce("pr_update")
        if denied:
            return denied
        if title is None and body is None and base is None:
            return {"ok": False, "error": "nothing to update"}
        args = ["pr", "edit", str(number)]
        if title is not None:
            args.extend(["--title", title])
        if body is not None:
            args.extend(["--body", body])
        if base is not None:
            args.extend(["--base", base])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_request_reviewers(
        self,
        number: int,
        users: Optional[List[str]] = None,
        teams: Optional[List[str]] = None,
        repo: Optional[str] = None,
    ) -> Dict:
        """Request reviewers (users and/or teams)."""
        denied = self._enforce("pr_request_reviewers")
        if denied:
            return denied
        if not users and not teams:
            return {"ok": False, "error": "no reviewers provided"}
        args = ["pr", "edit", str(number)]
        if users:
            args.extend(["--add-reviewer", ",".join(users)])
        if teams:
            args.extend(["--add-reviewer", ",".join(teams)])
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_ready_for_review(
        self, number: int, repo: Optional[str] = None,
    ) -> Dict:
        """Mark draft PR as ready."""
        denied = self._enforce("pr_ready_for_review")
        if denied:
            return denied
        args = ["pr", "ready", str(number)]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_mark_draft(
        self, number: int, repo: Optional[str] = None,
    ) -> Dict:
        """Convert PR to draft."""
        denied = self._enforce("pr_mark_draft")
        if denied:
            return denied
        args = ["pr", "ready", str(number), "--undo"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        return {"ok": result["ok"],
                "message": result["stdout"] or result["stderr"]}

    def pr_rerun_failed_checks(
        self, number: int, repo: Optional[str] = None,
    ) -> Dict:
        """Rerun failed check-runs on a PR."""
        denied = self._enforce("pr_rerun_failed_checks")
        if denied:
            return denied
        args = ["pr", "checks", str(number), "--fail-fast", "--watch=false"]
        checks = self.pr_checks(number, repo=repo)
        failed_runs = [
            c for c in checks
            if (c.get("conclusion") or "").lower() in ("failure", "cancelled", "timed_out")
        ]
        if not failed_runs:
            return {"ok": True, "message": "no failed checks to rerun"}
        owner_repo = repo or self._current_repo()
        if not owner_repo:
            return {"ok": False, "error": "repo not determined"}
        reran = []
        errors = []
        for c in failed_runs:
            link = c.get("link") or ""
            # link format: https://github.com/{owner}/{repo}/actions/runs/{run_id}/job/{job_id}
            m = re.search(r"/actions/runs/(\d+)", link)
            if not m:
                continue
            run_id = m.group(1)
            r = self._run_gh([
                "api", f"repos/{owner_repo}/actions/runs/{run_id}/rerun-failed-jobs",
                "-X", "POST",
            ])
            if r["ok"]:
                reran.append(run_id)
            else:
                errors.append(f"{run_id}: {r['stderr']}")
        if errors and not reran:
            return {"ok": False, "error": "; ".join(errors)}
        return {"ok": True, "reran": reran, "errors": errors}

    def branch_protection_rules(
        self, branch: str = "main", repo: Optional[str] = None,
    ) -> Dict:
        """Fetch branch protection rules (may 404 for unprotected branches)."""
        owner_repo = repo or self._current_repo()
        if not owner_repo:
            return {}
        result = self._run_gh([
            "api", f"repos/{owner_repo}/branches/{branch}/protection",
        ])
        if result["ok"]:
            return self._parse_json(result["stdout"]) or {}
        # Unprotected branches return 404 — treat as no rules.
        if "404" in (result["stderr"] or ""):
            return {"protected": False}
        return {"error": result["stderr"]}

    def issue_dedup_search(
        self,
        title: str,
        limit: int = 5,
        state: str = "open",
        repo: Optional[str] = None,
    ) -> List[Dict]:
        """Search existing issues by title tokens — simple dedup gate."""
        # Strip punctuation, use the 4 longest tokens as a conservative query.
        tokens = re.findall(r"[A-Za-z0-9]{3,}", title)
        tokens.sort(key=len, reverse=True)
        query = " ".join(tokens[:4])
        if not query:
            return []
        args = ["issue", "list", "--search", query, "--state", state,
                "--limit", str(limit),
                "--json", "number,title,state,url"]
        if repo:
            args.extend(["--repo", repo])
        result = self._run_gh(args)
        if result["ok"]:
            return self._parse_json(result["stdout"])
        return []

    def _current_repo(self) -> Optional[str]:
        """Detect current repo in 'owner/name' form via `gh repo view`."""
        result = self._run_gh(["repo", "view", "--json", "nameWithOwner"])
        if result["ok"]:
            data = self._parse_json(result["stdout"]) or {}
            if isinstance(data, dict):
                return data.get("nameWithOwner")
        return None


# Singleton
_github_skill_instance = None


def get_github_skill() -> GitHubSkill:
    global _github_skill_instance
    if _github_skill_instance is None:
        _github_skill_instance = GitHubSkill()
    return _github_skill_instance
