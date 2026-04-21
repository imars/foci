# src/agents/git_expert.py
"""GitExpertAgent — orchestrator for git + GitHub workflows.

Phase 2 scaffold (v0.1.0):
- Intent classifier: deterministic keyword matcher (LLM-backed classifier
  is opt-in when llm_provider is passed; falls back to keywords on failure).
- Recipe-driven planner: intents map to deterministic step sequences
  defined in git_expert.yaml.
- Executor: runs steps against the GitSkill / GitHubSkill primitives
  from Phase 1a/1b; halts on first error and reports.
- Dry-run gate: any step from a destructive recipe returns the plan
  without executing until the caller passes execute=True.
- Access-model guard: refuses push-to-main unless the current git user
  matches the allowlist in git_expert.yaml.

Phase 3 (review + merge-readiness) and Phase 4 (rebase + conflict
resolver) will extend the recipe bank without rewriting this scaffold.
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
        print("🛠️  [GitExpertAgent v0.1.0] Initialized — "
              "read-only flows live; destructive flows dry-run only")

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

        # Destructive intents without a live recipe (commit_flow, sync_flow,
        # review_flow, recover_flow) are stubs until Phase 3/4 — return a
        # dry-run acknowledging the intent without running anything.
        if intent_meta.get("destructive") and (recipe is None or execute):
            return {
                "ok": True, "intent": intent, "dry_run": True,
                "reason": (
                    f"destructive intent '{intent}' is planned for Phase "
                    f"{intent_meta.get('phase', '?')} — returning dry-run plan"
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
        return {
            "ok": ok, "intent": intent, "dry_run": False,
            "plan": plan, "steps": steps,
            **({"error": error} if error else {}),
            "next_actions": self._next_actions(intent, steps),
        }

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
        out: Dict[str, Any] = {}
        for k, v in args.items():
            if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                key = v[1:-1]
                if key == "pr_number":
                    out[k] = pr_number
                else:
                    out[k] = ctx.get(key)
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
    ) -> List[str]:
        """Lightweight, deterministic hints based on observed results."""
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
                    failing = [
                        c for c in (s["result"] or [])
                        if (c.get("conclusion") or "").upper()
                        in ("FAILURE", "CANCELLED", "TIMED_OUT")
                    ]
                    if failing:
                        hints.append(
                            f"{len(failing)} failing check(s): "
                            + ", ".join(c.get("name", "?") for c in failing[:3])
                        )
                    else:
                        hints.append("all checks passing")
        if intent == "stale_cleanup":
            for s in steps:
                if s["method"] == "list_stale_branches":
                    stale = s["result"] or []
                    if stale:
                        hints.append(
                            f"{len(stale)} stale branch(es); deletion gated on Phase 5"
                        )
                    else:
                        hints.append("no stale branches")
        return hints
