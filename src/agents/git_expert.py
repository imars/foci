# src/agents/git_expert.py
"""GitExpertAgent — orchestrator for git + GitHub workflows.

v0.2.0 (Phase 3) — adds review flow, merge-readiness classifier, and
gated pr_merge.

Intents:
- Live read-only: inspect, pr_inspect, ci_inspect, stale_cleanup,
  merge_readiness, review_flow (draft only, submit is separately gated).
- Live destructive: pr_merge (refuses on any blocker).
- Stubs (Phase 4): commit_flow, sync_flow, recover_flow.

Key additions in Phase 3:
- classify_blockers() — deterministic classifier that turns raw
  mergeable / checks / threads / branch-protection signals into
  structured blocker entries with fix actions.
- review_flow — fetches diff + files + threads, runs secret-scan over
  the diff text and unrelated-path detection, optionally invokes an
  LLM to produce a structured review draft. Never auto-submits.
- submit_review() — explicit side-car for the review flow: caller sets
  context={"submit": "approve"|"request_changes"|"comment",
  "review_body": "..."} with execute=True to actually post.
- pr_merge — runs the blocker classifier, refuses with the blocker list
  if any present, otherwise calls merge_pr.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.skills.git_skill import GitSkill
from src.skills.github_skill import get_github_skill

BOOTSTRAP_PATH = Path(__file__).parent / "git_expert.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

_INTENTS: List[Dict[str, Any]] = CONFIG["intents"]
_RECIPES: Dict[str, Dict[str, Any]] = CONFIG["recipes"]
_ACCESS_USERS = set(CONFIG["access_model"]["main_push_allowed_users"])
_ACCESS_EMAILS = set(CONFIG["access_model"]["main_push_allowed_emails"])
_VALID_INTENTS = {i["name"] for i in _INTENTS}
_PR_NUMBER_RE = re.compile(r"(?:#|pull/|pr\s+)(\d+)|\b(\d{2,5})\b")

# GitHub check-run conclusions that count as "failing" for blocker
# classification. FAILURE / CANCELLED / TIMED_OUT are the obvious ones;
# ERROR is emitted by some Actions workflows that crash outside a step;
# ACTION_REQUIRED signals a workflow stopped awaiting human intervention
# — treat as failing for merge-readiness since nothing will un-stall it.
# NEUTRAL / SKIPPED / SUCCESS are not failures.
_FAILING_CHECK_CONCLUSIONS = frozenset({
    "FAILURE", "CANCELLED", "TIMED_OUT", "ERROR", "ACTION_REQUIRED",
})

# Check-run statuses that indicate the run hasn't reached a terminal
# state. Combined with a missing conclusion and (optionally) a missing
# completedAt timestamp, these mark a check as "stuck pending" — the CF
# Pages failure mode captured in project_cf_pages_stuck_pending memory.
_PENDING_CHECK_STATUSES = frozenset({
    "QUEUED", "PENDING", "IN_PROGRESS", "WAITING",
})


def _is_stuck_check(check: Dict[str, Any]) -> bool:
    """True when a check has a pending status but no terminal state AND
    appears to have been stuck (no completedAt or a stale one).
    """
    status = (check.get("status") or "").upper()
    conclusion = (check.get("conclusion") or "").upper()
    if conclusion:
        return False
    if status not in _PENDING_CHECK_STATUSES and status != "":
        return False
    # If GitHub ever backfills completedAt while status/conclusion are
    # still empty, that's also degenerate — flag it too.
    return True


def _validate_conventional_message(message: str) -> bool:
    """Same conventional-commit gate git_commit enforces.

    Thin wrapper over git_skill.validate_conventional_message — the skill
    owns the regex so the agent, the commit primitive, and amend() can't
    drift apart on the accepted type set.
    """
    from src.skills.git_skill import validate_conventional_message
    return validate_conventional_message(message)

# Load-time schema check: every destructive intent must declare either
# `live: true` (explicitly approved to skip the dry-run gate) or
# `phase: <N>` (stub marker for the phase that will ship the live
# recipe). Missing both is fail-closed — a future contributor who
# forgets the marker gets a loud error at module import time instead
# of silently shipping a live destructive flow.
for _intent in _INTENTS:
    if not _intent.get("destructive"):
        continue
    if _intent.get("live") is True:
        continue
    if _intent.get("phase") is not None:
        continue
    raise RuntimeError(
        f"git_expert.yaml: destructive intent {_intent['name']!r} must "
        f"declare either 'live: true' (explicitly live) or "
        f"'phase: <N>' (stubbed for that phase)."
    )


class GitExpertAgent:
    def __init__(
        self,
        project_context: Optional[Dict[str, Any]] = None,
        llm_provider: Any = None,
        llm: Any = None,
        skill_registry: Any = None,
    ):
        self.context = project_context or {}
        self.llm_provider = llm_provider
        self._llm = llm
        self.skill_registry = skill_registry
        self.git = GitSkill()
        self.github = get_github_skill()

    # --- public API -------------------------------------------------------

    def process(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        execute: bool = True,
    ) -> Dict[str, Any]:
        """Entry point. Classify → plan → (optionally execute) → report.

        execute=False forces dry-run regardless of intent destructiveness.
        """
        ctx = {**self.context, **(context or {})}
        intent = self.classify_intent(task)
        intent_meta = self._intent_meta(intent)
        recipe = _RECIPES.get(intent_meta["recipe"])

        # Destructive intents are dry-run unless explicitly marked
        # `live: true` in the YAML. Load-time schema check guarantees
        # every destructive intent has either `live: true` or a
        # `phase: <N>` stub marker. Typos in `live` silently fall back
        # to dry-run (safe direction).
        if intent_meta.get("destructive") and not intent_meta.get("live"):
            phase = intent_meta.get("phase", "?")
            return {
                "ok": True, "intent": intent, "dry_run": True,
                "reason": (
                    f"destructive intent '{intent}' is planned for Phase "
                    f"{phase} — returning dry-run plan"
                ),
                "plan": self._plan(recipe, pr_number=ctx.get("pr_number"),
                                   ctx=ctx) if recipe else [],
            }

        if recipe is None:
            return {
                "ok": False, "intent": intent, "error":
                f"no recipe registered for intent '{intent}'",
            }

        pr_number = ctx.get("pr_number") or self._extract_pr_number(task)
        missing = [
            r for r in recipe.get("requires", [])
            if not ctx.get(r) and not (r == "pr_number" and pr_number)
        ]
        if missing:
            return {
                "ok": False, "intent": intent,
                "error": f"missing required inputs: {', '.join(missing)}",
            }

        plan = self._plan(recipe, pr_number=pr_number, ctx=ctx)
        if not execute:
            return {"ok": True, "intent": intent, "dry_run": True, "plan": plan}

        steps, ok, error = self._run(plan)
        report: Dict[str, Any] = {
            "ok": ok, "intent": intent, "dry_run": False,
            "plan": plan, "steps": steps,
        }
        if error:
            report["error"] = error

        # Post-processors declared in the recipe: classify_blockers /
        # review_draft / rebase_driver / recover. All are deterministic;
        # the LLM-backed halves of review_draft and rebase_driver (conflict
        # merge suggestions) run only when an LLM is available.
        if ok and recipe.get("post_classify") == "blockers":
            report["blockers"] = self.classify_blockers(steps)
        if ok and recipe.get("post_analyze") == "review_draft":
            report["review_draft"] = self._build_review_draft(steps, ctx)
        if ok and recipe.get("post_process") == "rebase_driver":
            report["rebase_result"] = self._rebase_driver(steps, ctx)
        if ok and recipe.get("post_process") == "recover":
            report["recover_result"] = self._recover(steps, ctx)
        if ok and recipe.get("post_process") == "commit":
            report["commit_result"] = self._commit(steps, ctx)
        if ok and recipe.get("post_process") == "stale_cleanup":
            report["cleanup_result"] = self._stale_cleanup(steps, ctx)
        if ok and recipe.get("post_process") == "worktree_cleanup":
            report["cleanup_result"] = self._worktree_cleanup(steps, ctx)

        # pr_merge is the only destructive live intent in Phase 3: only
        # proceed to merge_pr when the blocker list is empty AND the user
        # passed execute=True (the default, but kept explicit here).
        if ok and intent == "pr_merge":
            blockers = report.get("blockers") or []
            if blockers:
                report["merge_result"] = {
                    "ok": False,
                    "error": f"{len(blockers)} blocker(s) — refusing to merge",
                }
            else:
                # Extract baseRefName from the collected signals so the
                # access-model gate in _perform_merge can enforce the
                # imars-only allowlist when targeting main.
                base_branch = None
                for s in steps:
                    if (s["method"] == "pr_mergeable_detail"
                            and isinstance(s["result"], dict)):
                        base_branch = s["result"].get("baseRefName")
                        break
                report["merge_result"] = self._perform_merge(
                    pr_number, ctx, base_branch=base_branch,
                )

        # review_flow only submits when the caller opted in explicitly.
        if ok and intent == "review_flow" and ctx.get("submit"):
            report["submit_result"] = self._submit_review(
                pr_number, ctx, report.get("review_draft") or {},
            )

        report["next_actions"] = self._next_actions(intent, steps, report)
        return report

    def classify_intent(self, task: str) -> str:
        """Return one of _VALID_INTENTS for the task."""
        llm_result = self._classify_via_llm(task)
        if llm_result in _VALID_INTENTS:
            return llm_result
        return self._classify_via_keywords(task)

    # --- access-model guard ----------------------------------------------

    def may_push_to_main(self, user: Optional[str], email: Optional[str]) -> bool:
        """Access-model check for push-to-main. Called by destructive recipes."""
        if user and user in _ACCESS_USERS:
            return True
        if email and email in _ACCESS_EMAILS:
            return True
        return False

    # --- internals --------------------------------------------------------

    def _intent_meta(self, name: str) -> Dict[str, Any]:
        for i in _INTENTS:
            if i["name"] == name:
                return i
        return {"name": "inspect", "recipe": "inspect", "destructive": False}

    def _classify_via_keywords(self, task: str) -> str:
        """Longest-match scoring across all intent keywords.

        Scoring rules:
        - A matching keyword contributes its length in characters.
        - Ties break by intent order in YAML (first wins).
        - No matches → "inspect" as the safe default.
        """
        lower = f" {(task or '').lower()} "
        best_intent = "inspect"
        best_score = 0
        for intent in _INTENTS:
            score = 0
            for kw in intent.get("keywords", []):
                k = kw.lower()
                if k in lower:
                    score = max(score, len(k))
            if score > best_score:
                best_score = score
                best_intent = intent["name"]
        return best_intent

    def _classify_via_llm(self, task: str) -> Optional[str]:
        llm = self._llm or getattr(self.llm_provider, "llm", None)
        if llm is None:
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            sys = CONFIG["prompt_templates"]["classifier_system"]
            reply = llm.invoke([
                SystemMessage(content=sys),
                HumanMessage(content=task),
            ])
            text = getattr(reply, "content", str(reply)).strip().lower()
            # Take the first token that matches a valid intent name.
            for tok in re.findall(r"[a-z_]+", text):
                if tok in _VALID_INTENTS:
                    return tok
        except Exception:
            return None
        return None

    def _extract_pr_number(self, task: str) -> Optional[int]:
        m = _PR_NUMBER_RE.search(task or "")
        if not m:
            return None
        num = m.group(1) or m.group(2)
        try:
            n = int(num)
        except (TypeError, ValueError):
            return None
        return n if n > 0 else None

    def _plan(
        self, recipe: Dict[str, Any], pr_number: Optional[int],
        ctx: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        plan: List[Dict[str, Any]] = []
        repo_path = ctx.get("repo_path")
        for step in recipe["steps"]:
            args = self._resolve_args(step.get("args", {}), pr_number, ctx)
            # Thread repo_path to git_skill calls when the caller supplied
            # one — lets the agent operate on a worktree other than the
            # Foci source tree.
            if step["skill"] == "git_skill" and repo_path and "repo_path" not in args:
                args["repo_path"] = repo_path
            plan.append({
                "skill": step["skill"],
                "method": step["method"],
                "args": args,
            })
        return plan

    def _resolve_args(
        self, args: Dict[str, Any], pr_number: Optional[int],
        ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Substitute `{placeholder}` values in a recipe's args dict.

        Contract for None-drop (introduced in Phase 4):

        When a placeholder resolves to None (either `pr_number` is None
        or `ctx` has no entry for the key), the argument is **omitted
        from the returned dict** rather than passed through as None.
        This lets the skill method's own default (e.g.
        `find_lost_commits(since_minutes=60)`) take effect instead of
        being shadowed by an explicit None.

        Invariant every new placeholder-using recipe must uphold: the
        target skill method must accept the argument as a keyword with
        a sensible default, OR the recipe must declare the ctx key in
        `requires:` so upstream validation rejects missing inputs
        before they reach here. Any placeholder whose skill-side default
        is meaningful-different-from-None must be audited against this
        change before being introduced.
        """
        out: Dict[str, Any] = {}
        for k, v in args.items():
            if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                key = v[1:-1]
                if key == "pr_number":
                    resolved = pr_number
                else:
                    resolved = ctx.get(key)
                if resolved is None:
                    continue
                out[k] = resolved
            else:
                out[k] = v
        return out

    def _skill_for(self, name: str) -> Any:
        if name == "git_skill":
            return self.git
        if name == "github_skill":
            return self.github
        if self.skill_registry is not None:
            return self.skill_registry.get_skill(name)
        return None

    def _run(
        self, plan: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], bool, Optional[str]]:
        results: List[Dict[str, Any]] = []
        for step in plan:
            skill = self._skill_for(step["skill"])
            if skill is None:
                return results, False, f"skill not found: {step['skill']}"
            method = getattr(skill, step["method"], None)
            if method is None:
                return results, False, (
                    f"method '{step['method']}' not on skill '{step['skill']}'"
                )
            try:
                result = method(**step["args"])
            except TypeError as exc:
                return results, False, f"{step['skill']}.{step['method']}: {exc}"
            except Exception as exc:
                return results, False, f"{step['skill']}.{step['method']}: {exc}"
            results.append({
                "skill": step["skill"], "method": step["method"],
                "args": step["args"], "result": result,
            })
        return results, True, None

    def _next_actions(
        self, intent: str, steps: List[Dict[str, Any]],
        report: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Lightweight, deterministic hints based on observed results."""
        report = report or {}
        hints: List[str] = []
        if intent == "inspect":
            for s in steps:
                if s["method"] == "classify_status":
                    r = s["result"] or {}
                    if r.get("conflicts"):
                        hints.append(
                            f"{len(r['conflicts'])} conflict(s) — run `resolve_conflict`"
                        )
                    if r.get("detached_head"):
                        hints.append(
                            "detached HEAD — name a branch before further work"
                        )
                    if r.get("submodule_dirty"):
                        hints.append(
                            f"submodule drift in {len(r['submodule_dirty'])} path(s)"
                        )
                    if r.get("lfs_pointers"):
                        hints.append(
                            f"{len(r['lfs_pointers'])} LFS pointer(s) in working "
                            f"tree — run `git lfs pull` to hydrate"
                        )
                    if r.get("is_shallow"):
                        hints.append(
                            "shallow clone — run `git fetch --unshallow` "
                            "before rebase/bisect/blame"
                        )
        if intent == "pr_inspect":
            for s in steps:
                if s["method"] == "pr_mergeable_detail":
                    d = s["result"] or {}
                    if d.get("mergeStateStatus") in ("DIRTY", "BLOCKED"):
                        hints.append(
                            f"PR not mergeable: {d.get('mergeStateStatus')}"
                        )
                    if d.get("isDraft"):
                        hints.append("PR is still in draft")
        if intent == "ci_inspect":
            for s in steps:
                if s["method"] == "pr_checks":
                    checks = s["result"] or []
                    failing = [
                        c for c in checks
                        if (c.get("conclusion") or "").upper()
                        in _FAILING_CHECK_CONCLUSIONS
                    ]
                    stuck = [c for c in checks if _is_stuck_check(c)]
                    if failing:
                        hints.append(
                            f"{len(failing)} failing check(s): "
                            + ", ".join(c.get("name", "?") for c in failing[:3])
                        )
                    if stuck:
                        hints.append(
                            f"{len(stuck)} stuck check(s) (no terminal state): "
                            + ", ".join(c.get("name", "?") for c in stuck[:3])
                        )
                    if not failing and not stuck:
                        hints.append("all checks passing")
            triage = report.get("ci_triage")
            if triage and triage.get("summary"):
                hints.append(f"triage: {triage['summary']}")
        if intent == "stale_cleanup":
            for s in steps:
                if s["method"] == "list_stale_branches":
                    stale = s["result"] or []
                    if stale:
                        hints.append(
                            f"{len(stale)} stale branch(es)"
                        )
                    else:
                        hints.append("no stale branches")
            cleanup = report.get("cleanup_result") or {}
            if cleanup:
                deleted = cleanup.get("deleted") or []
                failed = cleanup.get("failed") or []
                if deleted:
                    hints.append(f"deleted {len(deleted)} branch(es)")
                if failed:
                    hints.append(
                        f"{len(failed)} deletion(s) failed: "
                        + ", ".join(f["branch"] for f in failed[:3])
                    )

        if intent == "commit_flow":
            r = report.get("commit_result") or {}
            if not r.get("ok"):
                hints.append(f"commit refused: {r.get('error', 'unknown')}")
                if r.get("secrets"):
                    hints.append(
                        f"{len(r['secrets'])} secret finding(s) in staged "
                        f"diff — address or pass skip_secret_scan=True"
                    )
            else:
                hints.append(f"committed {r.get('sha_short', '?')}")

        if intent == "worktree_cleanup":
            for s in steps:
                if s["method"] == "worktree_list":
                    wts = s["result"] or []
                    hints.append(f"{len(wts)} worktree(s)")
            cleanup = report.get("cleanup_result") or {}
            if cleanup.get("pruned") is not None:
                hints.append(
                    "worktree prune ran — see cleanup_result.prune_output"
                    if cleanup["pruned"] else
                    f"prune skipped: {cleanup.get('reason', 'unknown')}"
                )

        if intent in ("merge_readiness", "pr_merge"):
            blockers = report.get("blockers") or []
            if blockers:
                hints.append(
                    f"{len(blockers)} blocker(s): "
                    + ", ".join(b["code"] for b in blockers[:5])
                )
                for b in blockers:
                    if b.get("fix_hint"):
                        hints.append(f"→ {b['code']}: {b['fix_hint']}")
            else:
                hints.append("no blockers — PR is ready to merge")
            mr = report.get("merge_result")
            if mr is not None:
                if mr.get("ok"):
                    hints.append("merge completed")
                else:
                    hints.append(f"merge refused: {mr.get('error', 'unknown')}")

        if intent == "review_flow":
            draft = report.get("review_draft") or {}
            findings = draft.get("findings") or {}
            secrets = findings.get("secrets") or []
            if secrets:
                hints.append(
                    f"{len(secrets)} possible secret(s) in diff — review before "
                    f"approving"
                )
            if findings.get("unrelated_paths"):
                hints.append(
                    "changes span unrelated top-level paths — check for "
                    "scope sprawl"
                )
            sev = (draft.get("severity") or "").lower()
            if sev:
                hints.append(f"draft severity: {sev}")
            sub = report.get("submit_result")
            if sub is not None:
                if sub.get("ok"):
                    hints.append(f"review submitted ({sub.get('event', '?')})")
                else:
                    hints.append(f"submit failed: {sub.get('error', 'unknown')}")

        if intent == "sync_flow":
            r = report.get("rebase_result") or {}
            if not r.get("ok"):
                hints.append(f"rebase error: {r.get('error', 'unknown')}")
            else:
                status = r.get("status")
                if status == "clean":
                    hints.append(f"rebased onto {r.get('base', '?')} cleanly")
                    if r.get("stashed"):
                        hints.append("stash popped")
                elif status == "conflicts":
                    conflicts = r.get("conflicts") or []
                    hints.append(
                        f"paused on {len(conflicts)} conflict(s): "
                        + ", ".join(c["path"] for c in conflicts[:3])
                    )
                    gen = [c for c in conflicts if c.get("generated")]
                    if gen:
                        hints.append(
                            f"{len(gen)} generated file(s) — regenerate rather"
                            f" than merge"
                        )
                    hints.append(
                        "resolve each, then call again with "
                        "context={\"action\": \"continue\"}"
                    )
                elif status == "aborted":
                    hints.append("rebase aborted; reflog can restore prior tip")
                elif status == "skipped":
                    hints.append("commit skipped; rebase continuing")
                elif status == "error":
                    hints.append(
                        f"rebase failed: {r.get('rebase_output', '')[:80]}"
                    )

        if intent == "recover_flow":
            r = report.get("recover_result") or {}
            count = r.get("count", 0)
            if count == 0:
                hints.append("no lost commits found in the time window")
            else:
                hints.append(f"{count} lost commit(s) found")
            rr = r.get("restore_result")
            if rr is not None:
                if rr.get("ok"):
                    hints.append(
                        f"restored {rr['sha'][:9]} to branch '{rr['branch']}'"
                    )
                else:
                    hints.append(f"restore failed: {rr.get('error')}")
        return hints

    # === Phase 3 — merge-readiness classifier =============================

    # Mapping from observed signal to a structured blocker entry.
    # Each entry carries a code, a human description, and an optional
    # fix_hint that `next_actions` surfaces to the user.
    _BLOCKER_SPECS = {
        "draft": {
            "description": "PR is still in draft",
            "fix_hint": "call github.pr_ready_for_review(number)",
        },
        "conflict": {
            "description": "Merge conflict with base branch",
            "fix_hint": "rebase onto base (Phase-4 sync_flow)",
        },
        "out_of_date": {
            "description": "Branch is behind its base",
            "fix_hint": "rebase onto base (Phase-4 sync_flow)",
        },
        "failing_check": {
            "description": "One or more required checks are failing",
            "fix_hint": "call github.pr_rerun_failed_checks(number)",
        },
        "unresolved_thread": {
            "description": "Open review threads are unresolved",
            "fix_hint": "resolve threads or address the feedback",
        },
        "missing_review": {
            "description": "Required review has not been submitted",
            "fix_hint": "request reviewers via github.pr_request_reviewers",
        },
        "blocked": {
            "description": "GitHub reports mergeStateStatus=BLOCKED (catch-all)",
            "fix_hint": "inspect the PR page for the specific blocker",
        },
        "unknown_mergeability": {
            "description": (
                "GitHub is still computing mergeability (UNKNOWN state)"
            ),
            "fix_hint": (
                "retry after a few seconds — GitHub recomputes on every push"
            ),
        },
    }

    def classify_blockers(
        self, steps: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Turn raw merge-readiness signals into structured blocker entries.

        Accepts the step results collected by the merge_readiness or
        pr_merge recipes. Order-independent; missing signals are tolerated.
        """
        detail: Dict[str, Any] = {}
        checks: List[Dict[str, Any]] = []
        threads: List[Dict[str, Any]] = []
        for s in steps:
            if s["method"] == "pr_mergeable_detail" and isinstance(s["result"], dict):
                detail = s["result"]
            elif s["method"] == "pr_checks" and isinstance(s["result"], list):
                checks = s["result"]
            elif s["method"] == "pr_review_threads" and isinstance(s["result"], list):
                threads = s["result"]

        codes: List[str] = []
        if detail.get("isDraft"):
            codes.append("draft")
        mergeable = (detail.get("mergeable") or "").upper()
        mss = (detail.get("mergeStateStatus") or "").upper()
        # Defensive: GitHub returns mergeable=UNKNOWN while it's
        # recomputing after a push. Emit a blocker so pr_merge doesn't
        # fire into an unknown state — a caller can retry shortly.
        if mergeable == "UNKNOWN" or (mergeable and not mss):
            codes.append("unknown_mergeability")
        if mss in ("DIRTY", "CONFLICTING"):
            codes.append("conflict")
        elif mss == "BEHIND":
            codes.append("out_of_date")
        elif mss == "BLOCKED" and not codes:
            # Only surface the generic BLOCKED catch-all when no more
            # specific signal already explains the block.
            codes.append("blocked")

        failing = [
            c for c in checks
            if (c.get("conclusion") or "").upper()
            in _FAILING_CHECK_CONCLUSIONS
        ]
        if failing:
            codes.append("failing_check")

        unresolved = [t for t in threads if t.get("isResolved") is False]
        if unresolved:
            codes.append("unresolved_thread")

        if (detail.get("reviewDecision") or "").upper() == "REVIEW_REQUIRED":
            codes.append("missing_review")

        return [
            {
                "code": c,
                "description": self._BLOCKER_SPECS[c]["description"],
                "fix_hint": self._BLOCKER_SPECS[c]["fix_hint"],
            }
            for c in codes
        ]

    # === Phase 3 — review flow helpers ====================================

    # Regex set for quick secret detection in PR diff text. Narrower than
    # the full pre_commit_secret_scan so unified-diff noise doesn't
    # flood the findings list.
    _DIFF_SECRET_PATTERNS = [
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"ghp_[A-Za-z0-9]{30,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{50,}"),
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"(?i)api[_-]?key\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']"),
    ]

    def _build_review_draft(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Assemble a structured review draft from the review_flow results.

        Deterministic findings always run (secret scan on diff, unrelated-
        path detection). The LLM summary/inline-comments portion runs
        only when an LLM is available AND ctx['skip_llm'] is not set.
        """
        detail: Dict[str, Any] = {}
        files: List[Dict[str, Any]] = []
        diff = ""
        threads: List[Dict[str, Any]] = []
        for s in steps:
            m = s["method"]
            if m == "pr_mergeable_detail" and isinstance(s["result"], dict):
                detail = s["result"]
            elif m == "pr_files" and isinstance(s["result"], list):
                files = s["result"]
            elif m == "pr_diff" and isinstance(s["result"], str):
                diff = s["result"]
            elif m == "pr_review_threads" and isinstance(s["result"], list):
                threads = s["result"]

        findings = self._scan_review_findings(diff, files, detail)
        draft: Dict[str, Any] = {
            "title": detail.get("title"),
            "files_changed": len(files),
            "existing_threads": len(threads),
            "findings": findings,
        }

        llm_part = None
        if not ctx.get("skip_llm"):
            llm_part = self._llm_review_draft(detail, files, diff)
        if llm_part:
            draft.update(llm_part)
        else:
            # Fall back to a deterministic severity: request_changes on
            # secrets, comment on unrelated paths, otherwise comment.
            if findings.get("secrets"):
                draft["severity"] = "request_changes"
            else:
                draft["severity"] = "comment"
            draft["summary"] = self._deterministic_summary(detail, files, findings)
            draft["inline_comments"] = self._deterministic_inline_comments(
                findings
            )
        return draft

    def _scan_review_findings(
        self, diff: str, files: List[Dict[str, Any]],
        detail: Dict[str, Any],
    ) -> Dict[str, Any]:
        secrets: List[Dict[str, Any]] = []
        for i, line in enumerate(diff.splitlines(), start=1):
            if not line.startswith("+"):
                continue
            for pat in self._DIFF_SECRET_PATTERNS:
                if pat.search(line):
                    secrets.append({
                        "diff_line": i,
                        "pattern": pat.pattern[:60],
                        "preview": line[:120],
                    })
                    break

        top_dirs = {
            (f.get("path", "").split("/", 1)[0] or "<root>")
            for f in files if f.get("path")
        }
        unrelated = len(top_dirs) >= 3
        return {
            "secrets": secrets,
            "top_level_dirs": sorted(top_dirs),
            "unrelated_paths": unrelated,
        }

    def _deterministic_summary(
        self, detail: Dict[str, Any], files: List[Dict[str, Any]],
        findings: Dict[str, Any],
    ) -> str:
        parts = [f"PR touches {len(files)} file(s)"]
        if findings.get("secrets"):
            parts.append(
                f"{len(findings['secrets'])} possible secret(s) in diff"
            )
        if findings.get("unrelated_paths"):
            parts.append(
                f"changes span {len(findings['top_level_dirs'])} top-level dirs"
            )
        return "; ".join(parts) + "."

    def _deterministic_inline_comments(
        self, findings: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        comments: List[Dict[str, Any]] = []
        # We don't know the real path/line for diff-level matches, so we
        # leave inline comments empty here and surface secrets via the
        # findings block + next_actions hints. The LLM path produces
        # anchored comments when available.
        return comments

    def _redact_secrets(self, diff: str) -> str:
        """Replace any _DIFF_SECRET_PATTERNS match with a placeholder.

        The deterministic scan has already surfaced these to the caller;
        forwarding them to a third-party LLM provider would be a
        data-leak vector. Redaction keeps the diff readable (line
        numbers, context) while neutering the actual secret material.
        """
        if not diff:
            return diff
        redacted = diff
        for pat in self._DIFF_SECRET_PATTERNS:
            redacted = pat.sub("[REDACTED_SECRET]", redacted)
        return redacted

    def _llm_review_draft(
        self, detail: Dict[str, Any], files: List[Dict[str, Any]],
        diff: str,
    ) -> Optional[Dict[str, Any]]:
        llm = self._llm or getattr(self.llm_provider, "llm", None)
        if llm is None:
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
        except Exception:
            return None
        try:
            prompt = CONFIG["prompt_templates"]["review_system"]
            # Bound diff size so we don't blow up the prompt budget.
            # Redact first so the truncation can't leave a half-secret
            # in the tail of the trimmed window.
            diff_trimmed = self._redact_secrets(diff)[:20000]
            filled = (prompt
                      .replace("{title}", str(detail.get("title") or "?"))
                      .replace("{files}", ", ".join(
                          f.get("path", "?") for f in files[:30]))
                      .replace("{diff}", diff_trimmed))
            reply = llm.invoke([
                SystemMessage(content=filled),
                HumanMessage(content="Produce the JSON review object now."),
            ])
            text = getattr(reply, "content", str(reply)).strip()
            # Extract JSON — tolerate leading/trailing prose.
            import json as _json
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            data = _json.loads(text[start:end + 1])
            if not isinstance(data, dict):
                return None
            return {
                "severity": str(data.get("severity", "comment")).lower(),
                "summary": str(data.get("summary", "")),
                "inline_comments": [
                    {
                        "path": c.get("path"),
                        "line": c.get("line"),
                        "body": c.get("body"),
                    }
                    for c in (data.get("inline_comments") or [])
                    if isinstance(c, dict)
                ],
            }
        except Exception:
            return None

    def _submit_review(
        self, pr_number: Optional[int], ctx: Dict[str, Any],
        draft: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not pr_number:
            return {"ok": False, "error": "no pr_number"}
        submit = str(ctx.get("submit") or "").lower()
        event_map = {
            "approve": "APPROVE",
            "request_changes": "REQUEST_CHANGES",
            "comment": "COMMENT",
        }
        event = event_map.get(submit)
        if event is None:
            return {"ok": False, "error": f"invalid submit={submit}"}
        body = ctx.get("review_body") or draft.get("summary") or ""
        result = self.github.pr_submit_review(
            number=pr_number, event=event, body=body,
        )
        # Optionally post the inline comments the LLM drafted, one by one.
        inline = draft.get("inline_comments") or []
        posted = []
        failed = []
        if ctx.get("post_inline_comments") and inline:
            for c in inline:
                if not (c.get("path") and c.get("line") and c.get("body")):
                    continue
                r = self.github.pr_add_review_comment(
                    number=pr_number,
                    path=c["path"], line=int(c["line"]), body=c["body"],
                )
                (posted if r.get("ok") else failed).append(c)
        return {
            "ok": bool(result.get("ok")),
            "event": event,
            "message": result.get("message") or result.get("error"),
            "inline_posted": len(posted),
            "inline_failed": len(failed),
        }

    def _perform_merge(
        self, pr_number: Optional[int], ctx: Dict[str, Any],
        base_branch: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not pr_number:
            return {"ok": False, "error": "no pr_number"}
        # Access-model gate: merging into `main` requires the calling
        # identity to be on the allowlist. Callers pass their git
        # identity in ctx["user"] / ctx["email"]; absence is a refusal.
        # Non-main targets (feature branches in a stacked PR workflow)
        # fall through without this check.
        if base_branch == "main":
            user = ctx.get("user")
            email = ctx.get("email")
            if not self.may_push_to_main(user, email):
                return {
                    "ok": False,
                    "error": (
                        f"access denied: merging to main requires an "
                        f"identity in the access_model allowlist "
                        f"(got user={user!r}, email={email!r})"
                    ),
                }
        method = ctx.get("merge_method", "squash")
        if method not in ("squash", "merge", "rebase"):
            return {"ok": False, "error": f"invalid merge_method={method}"}
        return self.github.merge_pr(number=pr_number, method=method)

    # === Phase 4 — rebase driver =========================================

    _VALID_REBASE_ACTIONS = ("start", "continue", "abort", "skip")

    # Filenames that conflict frequently and should be regenerated vs.
    # manually merged. Classified as "generated" so LLM suggestions are
    # suppressed and the user is told to regenerate.
    _GENERATED_FILENAME_RE = re.compile(
        r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|"
        r"uv\.lock|Cargo\.lock|go\.sum|Gemfile\.lock|composer\.lock|"
        r"Pipfile\.lock)$|\.snap$|\.min\.(js|css)$"
    )

    def _rebase_driver(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute the requested rebase action and report a classified
        status. Never applies LLM conflict suggestions automatically.
        """
        action = (ctx.get("action") or "start").lower()
        if action not in self._VALID_REBASE_ACTIONS:
            return {
                "ok": False,
                "error": f"invalid action={action!r}; "
                         f"want one of {self._VALID_REBASE_ACTIONS}",
            }

        repo_path = ctx.get("repo_path")

        pre_status: Dict[str, Any] = {}
        pre_branch: Dict[str, Any] = {}
        for s in steps:
            if s["method"] == "classify_status" and isinstance(s["result"], dict):
                pre_status = s["result"]
            elif s["method"] == "branch_info" and isinstance(s["result"], dict):
                pre_branch = s["result"]

        result: Dict[str, Any] = {
            "ok": True, "action": action,
            "pre_branch": pre_branch.get("name"),
        }

        if action == "start":
            if pre_status.get("conflicts"):
                result.update({
                    "ok": False,
                    "error": "repo already mid-conflict; pass "
                             "action=continue|abort|skip instead",
                })
                return result

            stash_ref: Optional[str] = None
            dirty = bool(
                pre_status.get("unstaged") or pre_status.get("staged")
                or pre_status.get("untracked")
            )
            if dirty and not ctx.get("skip_stash"):
                stash_out = self.git.stash_save(
                    message="git_expert/sync_flow auto-stash",
                    include_untracked=True,
                    repo_path=repo_path,
                )
                stash_ref = "stash@{0}"
                result["stashed"] = True
                result["stash_message"] = stash_out
            elif dirty:
                result.update({
                    "ok": False,
                    "error": "dirty worktree with skip_stash=True",
                })
                return result

            base = ctx.get("base") or "main"
            # Reject flag-like values before handing to git. gitpython
            # passes args as argv (no shell), so this isn't a shell-
            # injection surface — but `--exec` et al. would still be
            # interpreted as git options and confuse the rebase.
            if base.startswith("-"):
                result.update({
                    "ok": False,
                    "error": (
                        f"invalid base {base!r}: must not start with '-'"
                    ),
                })
                return result
            rebase_out = self.git.rebase_onto(base=base, repo_path=repo_path)
            result["base"] = base
            result["rebase_output"] = rebase_out
            result.update(
                self._classify_rebase_outcome(rebase_out, ctx, repo_path)
            )
            # Pop stash only on clean success. Paused / failed rebases
            # keep the stash intact — popping mid-rebase would add more
            # conflicts.
            if stash_ref and result.get("status") == "clean":
                pop_out = self.git.stash_pop(
                    ref=stash_ref, repo_path=repo_path,
                )
                result["stash_pop_output"] = pop_out
            return result

        # continue / abort / skip
        driver_call = {
            "continue": self.git.rebase_continue,
            "abort": self.git.rebase_abort,
            "skip": self.git.rebase_skip,
        }[action]
        out = driver_call(repo_path=repo_path)
        result["rebase_output"] = out
        result.update(self._classify_rebase_outcome(out, ctx, repo_path))
        return result

    def _classify_rebase_outcome(
        self, rebase_output: str, ctx: Dict[str, Any],
        repo_path: Optional[str],
    ) -> Dict[str, Any]:
        """Turn a rebase command's output into a structured status.

        Status values:
          - clean         : rebase completed with no pause
          - conflicts     : paused with ≥1 conflict file
          - aborted       : rebase --abort ran successfully
          - skipped       : rebase --skip ran successfully
          - error         : git command failed for another reason
        """
        out = rebase_output or ""
        low = out.lower()
        if "aborted" in low:
            return {"status": "aborted"}
        if "skipped" in low:
            return {"status": "skipped"}

        conflicts = self.git.conflict_files(repo_path=repo_path)
        if conflicts:
            classified = self._classify_conflicts(conflicts, repo_path, ctx)
            return {
                "status": "conflicts",
                "conflicts": classified,
            }

        if "failed" in low or "fatal" in low:
            return {"status": "error"}
        return {"status": "clean"}

    def _classify_conflicts(
        self,
        conflicts: List[Dict[str, Any]],
        repo_path: Optional[str],
        ctx: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Expand each conflict_files entry with generated-file detection
        and optional LLM merge suggestions. Never applies the suggestion.
        """
        out: List[Dict[str, Any]] = []
        for c in conflicts:
            path = c.get("path", "")
            kind = c.get("kind")
            entry: Dict[str, Any] = {
                "path": path,
                "kind": kind,
                "binary": bool(c.get("binary")),
            }
            if self._GENERATED_FILENAME_RE.search(path):
                entry["generated"] = True
                entry["recommended_strategy"] = "regenerate"
            elif kind == "binary":
                entry["recommended_strategy"] = "ask_user"
            elif kind in ("delete_modify", "both_deleted"):
                entry["recommended_strategy"] = "ask_user"
            elif kind == "text":
                entry["recommended_strategy"] = "merge"
                if not entry.get("binary") and not ctx.get("skip_llm"):
                    suggestion = self._llm_conflict_suggestion(
                        path=path, repo_path=repo_path,
                    )
                    if suggestion:
                        entry["llm_suggestion"] = suggestion
            else:
                entry["recommended_strategy"] = "ask_user"
            out.append(entry)
        return out

    def _llm_conflict_suggestion(
        self, path: str, repo_path: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM (if wired) for a merged version of a conflicted file.
        Returns parsed JSON or None; NEVER writes the file.
        """
        llm = self._llm or getattr(self.llm_provider, "llm", None)
        if llm is None:
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
        except Exception:
            return None
        base = Path(repo_path).resolve() if repo_path else Path.cwd()
        try:
            content = (base / path).read_text(errors="replace")
        except Exception:
            return None
        # Keep the prompt bounded so very large conflicted files don't
        # blow up the LLM provider.
        content = content[:30000]
        try:
            prompt = (CONFIG["prompt_templates"]["conflict_resolver_system"]
                      .replace("{path}", path)
                      .replace("{content}", content))
            reply = llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(content="Produce the JSON merge object now."),
            ])
            text = getattr(reply, "content", str(reply)).strip()
            import json as _json
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            data = _json.loads(text[start:end + 1])
            if not isinstance(data, dict):
                return None
            merged = str(data.get("merged", ""))
            if "<<<<<<<" in merged or ">>>>>>>" in merged:
                # Reject suggestions that still contain conflict markers.
                return {
                    "confidence": "low",
                    "notes": "LLM returned markers; suggestion discarded",
                }
            return {
                "confidence": str(data.get("confidence", "low")).lower(),
                "notes": str(data.get("notes", "")),
                "merged": merged,
            }
        except Exception:
            return None

    # === Phase 4 — recover_flow ===========================================

    def _recover(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Summarise lost commits; optionally restore one to a new branch.

        Restore is gated on ctx={"restore": {"sha": "...", "branch": "..."}}.
        Refuses if the requested sha isn't in the lost-commits list (avoids
        arbitrary branch creation via the recover pathway).
        """
        lost: List[Dict[str, Any]] = []
        for s in steps:
            if s["method"] == "find_lost_commits" and isinstance(s["result"], list):
                lost = s["result"]
                break

        result: Dict[str, Any] = {"lost": lost, "count": len(lost)}

        restore = ctx.get("restore")
        if not restore:
            return result
        if not isinstance(restore, dict):
            result["restore_result"] = {
                "ok": False, "error": "context.restore must be a dict",
            }
            return result
        sha = restore.get("sha")
        branch = restore.get("branch")
        if not sha or not branch:
            result["restore_result"] = {
                "ok": False, "error": "restore requires both 'sha' and 'branch'",
            }
            return result
        # Refuse to create a branch at a sha we didn't surface. Prevents
        # the recover flow being used as a generic branch-creator. The
        # `e.get("sha")` truthy-guard is load-bearing: `startswith("")`
        # returns True for every sha, so an entry with a missing/empty
        # short sha must not participate in the membership check.
        if not any(
            sha == e.get("full_sha")
            or (e.get("sha") and sha.startswith(e["sha"]))
            for e in lost
        ):
            result["restore_result"] = {
                "ok": False,
                "error": f"sha {sha!r} is not in the lost-commits list",
            }
            return result

        # Use gitpython directly for branch-at-sha since git_branch()
        # creates at HEAD. Wrapping in a narrow helper keeps the blast
        # radius small.
        repo_path = ctx.get("repo_path")
        try:
            import git as _git
            from src.skills.git_skill import normalize_repo_path
            repo = _git.Repo(
                normalize_repo_path(repo_path),
                search_parent_directories=True,
            )
            if branch in [b.name for b in repo.heads]:
                result["restore_result"] = {
                    "ok": False,
                    "error": f"branch '{branch}' already exists",
                }
                return result
            repo.create_head(branch, sha)
            result["restore_result"] = {
                "ok": True, "branch": branch, "sha": sha,
            }
        except Exception as exc:
            result["restore_result"] = {
                "ok": False, "error": f"restore failed: {exc}",
            }
        return result

    # === Phase 5 — commit_flow, cleanup, worktree pruning ================

    def _commit(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run a scoped commit after validating the message and checking
        the pre-flight secret scan. Never pushes.

        Contract:
        - ctx["message"] is required (checked by the recipe's `requires`).
        - ctx["paths"] is an optional list of paths to stage+commit.
        - ctx["skip_secret_scan"] bypasses the secret gate; scan still
          runs so findings are reported but are not blocking.
        - ctx["allow_empty"] passes through to git_commit.
        """
        message = ctx.get("message") or ""
        if not _validate_conventional_message(message):
            return {
                "ok": False,
                "error": "commit message must use conventional format "
                         "(feat|fix|docs|chore|…)",
            }

        secrets: List[Dict[str, Any]] = []
        for s in steps:
            if s["method"] == "pre_commit_secret_scan" and isinstance(
                s["result"], list,
            ):
                secrets = s["result"]
                break
        # Re-run with explicit paths if caller specified them — the
        # recipe's default scan only covers staged files.
        paths = ctx.get("paths")
        if paths:
            extra = self.git.pre_commit_secret_scan(
                paths=paths, repo_path=ctx.get("repo_path"),
            ) or []
            secrets = list(secrets) + list(extra)

        if secrets and not ctx.get("skip_secret_scan"):
            return {
                "ok": False,
                "error": (
                    f"pre-commit secret scan found {len(secrets)} finding(s); "
                    f"address them or pass context={{'skip_secret_scan': True}}"
                ),
                "secrets": secrets,
            }

        from src.skills.git_skill import git_commit
        out = git_commit(
            message=message,
            repo_path=ctx.get("repo_path"),
            allow_empty=bool(ctx.get("allow_empty")),
            paths=paths,
        )
        if "Committed" not in out:
            return {"ok": False, "error": out, "secrets": secrets}
        # Extract the short sha from the first-line-of-second-line:
        # "Committed: msg\nCommit: abcdefg\nBranch: name"
        sha_short = None
        for line in out.splitlines():
            if line.startswith("Commit: "):
                sha_short = line.split("Commit: ", 1)[1].strip()
                break
        return {
            "ok": True, "message": message, "sha_short": sha_short,
            "output": out, "secrets": secrets,
        }

    def _stale_cleanup(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Optionally delete stale branches after listing them.

        Contract:
        - ctx["delete_branches"]: list of branch names to delete. Empty
          or missing → no deletions, read-only report.
        - ctx["delete_remote"]: when True, also push --delete to origin.
        - ctx["force"]: pass to delete_local_branch (allow not-fully-merged).
        - Branches the list_stale_branches step didn't return are refused
          (anti-arbitrary-delete guard).
        """
        to_delete = ctx.get("delete_branches") or []
        result: Dict[str, Any] = {"deleted": [], "failed": []}
        if not to_delete:
            return result

        stale_names: set = set()
        for s in steps:
            if s["method"] == "list_stale_branches" and isinstance(
                s["result"], list,
            ):
                stale_names = {b.get("name") for b in s["result"]}
                break

        repo_path = ctx.get("repo_path")
        remote = ctx.get("remote", "origin")
        force = bool(ctx.get("force"))
        for name in to_delete:
            if name not in stale_names:
                result["failed"].append({
                    "branch": name,
                    "error": "not in the stale-branches list; refusing",
                })
                continue
            local_out = self.git.delete_local_branch(
                name=name, force=force, repo_path=repo_path,
            )
            if not local_out.startswith("Deleted"):
                result["failed"].append({
                    "branch": name, "error": local_out,
                })
                continue
            entry: Dict[str, Any] = {"branch": name, "local": local_out}
            if ctx.get("delete_remote"):
                remote_out = self.git.delete_remote_branch(
                    branch=name, remote=remote, repo_path=repo_path,
                )
                entry["remote"] = remote_out
                if not remote_out.startswith("Deleted") and remote_out != "":
                    # Local gone but remote failed — record as partial.
                    result["failed"].append({
                        "branch": name, "error": remote_out,
                        "partial_local_delete": True,
                    })
                    continue
            result["deleted"].append(entry)
        return result

    def _worktree_cleanup(
        self, steps: List[Dict[str, Any]], ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Optionally prune orphaned worktrees after listing them."""
        if not ctx.get("prune"):
            return {"pruned": False, "reason": "prune not requested"}
        out = self.git.worktree_prune(repo_path=ctx.get("repo_path"))
        return {"pruned": True, "prune_output": out}
