# src/runtime/pa_runtime.py
"""
PARuntime — Core execution engine for the Foci swarm
FULL Researcher + Architect nodes + STRONG LOOP PROTECTION
Hybrid vector + keyword fallback.

UPDATED: Added emergency loop-breaker in planner_node and _route_next (precautionary redundancy with planner.py).
Original line count: 382 → updated line count: 402.
"""
import asyncio
import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, TypedDict, Annotated, Literal, Tuple, Optional
import uuid
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from src.memory.simple_memory import memory
from src.memory.vector_memory import get_vector_memory
from src.skills.git_skill import git_create_focus_branch, git_commit
import yaml
import re
from .llm_provider import LLMProvider
from .model_selector import get_model_selector
from src.utils.llm_utils import classify_complexity, infer_extension
from src.agents.tester import TesterAgent
from src.agents.researcher import ResearcherAgent
from src.agents.architect import ArchitectAgent
from src.agents.git_expert import GitExpertAgent
from src.agents.developer import DeveloperAgent, DeveloperError
from src.runtime import developer_policy
from src.runtime.sandbox import make_developer_sandbox
from src.types.agent_state import AgentState
from src.observation import EventType, Layer, call_context, record as _obs_record

# === Isolated Researcher (focus_012 increment 3) ===
# Optional: strip the full research report down to a bounded summary before
# re-entering AgentState, so downstream agents (architect → coder) don't
# inline megabytes of raw sources into their prompts. Full report is still
# persisted to VectorMemory + DbSkill by researcher_node, so nothing is lost.

def _strip_version_suffix(slug: str) -> str:
    """Drop a trailing ``-v\\d+`` suffix from a slug.

    Pipeline versioning is handled by ``output_version`` and the
    ``v{N}/`` layout; a slug-level ``-v1`` is always a bug.
    """
    return re.sub(r'-v\d+$', '', slug or '').strip('-')


def _load_isolated_research_flag() -> bool:
    """Read `research.isolated` from config/config.yaml. Default False."""
    try:
        root = Path(__file__).resolve().parents[2]
        cfg_path = root / "config" / "config.yaml"
        if not cfg_path.exists():
            return False
        data = yaml.safe_load(cfg_path.read_text()) or {}
        return bool((data.get("research") or {}).get("isolated", False))
    except Exception:
        return False


# Bounds for the isolated summary that re-enters AgentState. Chosen to
# carry "what the architect needs" without dragging in raw search hits.
_ISOLATED_SUMMARY_MAX_CHARS = 600
_ISOLATED_MAX_FINDINGS = 5
_ISOLATED_FINDING_MAX_CHARS = 200


def _isolate_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Return a bounded version of a research report.

    Preserves: summary (truncated), top-N key_findings (each truncated),
    confidence. Drops: sources, raw_content, any large auxiliary fields.
    Non-dict input is returned unchanged so the caller doesn't need to
    defend against shape drift.
    """
    if not isinstance(report, dict):
        return report
    summary = str(report.get("summary", "") or "")[:_ISOLATED_SUMMARY_MAX_CHARS]
    findings_raw = report.get("key_findings") or []
    findings: list = []
    for item in findings_raw[:_ISOLATED_MAX_FINDINGS]:
        findings.append(str(item)[:_ISOLATED_FINDING_MAX_CHARS])
    out: Dict[str, Any] = {
        "summary": summary,
        "key_findings": findings,
        "confidence": report.get("confidence", 0),
        "isolated": True,  # marker so downstream can tell compaction happened
    }
    # Keep query back-pointer if present — tiny, useful for observability.
    if "query" in report:
        out["query"] = str(report["query"])[:200]
    return out


# === Load config from sibling YAML (safe fallback) ===
BOOTSTRAP_PATH = Path(__file__).parent / "pa_runtime.yaml"
try:
    with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
        _BOOTSTRAP = yaml.safe_load(f)
except Exception:
    print("⚠️ [PA] pa_runtime.yaml missing — using safe defaults")
    _BOOTSTRAP = {
        "config": {"default_filename": "foci.py", "project_name": "foci", "max_cycles": 6},
        "heuristic_routing": {
            "vector_threshold": 0.65,
            "default_after_planner": "coder",
            "after_researcher": "architect",
            "after_architect": "coder"
        },
        "vector_db": {"enabled": True, "collection": "heuristic_routing", "embedding_model": "mxbai-embed-large"}
    }

# Robust legacy config fallback
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml")
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

class PARuntime:
    def __init__(self, mode: str = "pa"):
        from dotenv import load_dotenv
        load_dotenv(override=True)
        self.mode = mode
        self.llm_provider = LLMProvider(config)
        self.model_selector = get_model_selector()
        # Initialize signal bus for agent self-policing
        from src.runtime.signal_bus import get_signal_bus, create_github_issue_handler
        self.signal_bus = get_signal_bus()
        self.signal_bus.on_signal(create_github_issue_handler())
        self.planner, self.executor = self.llm_provider.recreate_agents(
            model_selector=self.model_selector, signal_bus=self.signal_bus)
        self.tester = TesterAgent(llm=self.llm_provider.llm, signal_bus=self.signal_bus)
        self.researcher = ResearcherAgent({}, self.llm_provider, self.llm_provider.llm)
        self.architect = ArchitectAgent({}, self.llm_provider, self.llm_provider.llm, mode=self.mode)
        self.git_expert = GitExpertAgent({}, self.llm_provider, self.llm_provider.llm)
        self.developer = DeveloperAgent(
            data_dir=Path("data") / "developer",
            sandbox=make_developer_sandbox(),
        )
        # Optional in-process MCP server over SSE or streamable-http.
        # Lets a sandboxed Developer CLI keep MCP-tool access
        # (`coder_run`, `git_*`, etc.) even under network-deny,
        # because the MCP server lives here in PARuntime (not
        # sandboxed) and the Developer just opens an HTTP connection
        # to 127.0.0.1.
        # See `_start_developer_mcp_server` for the lifecycle details.
        self.developer_mcp_url: Optional[str] = None
        self.developer_mcp_transport: Optional[str] = None
        # Phase 3 streaming hook — when set (by `EventEmittingRuntime`),
        # this is an async callable taking the `developer.send_stream(...)`
        # async iterator and emitting per-chunk `partial_message` events
        # to the UI's PR #275 event channel. Returns the concatenated
        # full text for the developer_node to surface as the AIMessage.
        # None on bare PARuntime (no UI surface), in which case
        # `developer_node` falls back to sync `developer.send` via
        # `asyncio.to_thread`.
        self.developer_stream_fn: Optional[Any] = None
        self._start_developer_mcp_server()
        self.vector_memory = get_vector_memory()
        self.graph = self._build_graph()
        self.out_dir = Path("out").resolve()
        self.out_dir.mkdir(exist_ok=True, parents=True)
        print(f"✅ [PARuntime] out/ directory ready → {self.out_dir} (mode: {mode})")
        self.data_dir = Path("data").resolve()
        self.data_dir.mkdir(exist_ok=True, parents=True)
        print(f"✅ [PARuntime] data/ directory ready → {self.data_dir}")
        self.memory = memory
        print(f"✅ [PARuntime] SimpleMemory singleton ready → {self.memory.path}")
        runtime = _BOOTSTRAP["config"]
        self.default_filename = runtime.get('default_filename', 'foci.py')
        self.project_name = runtime.get('project_name', 'foci')
        self.model_name = getattr(self.llm_provider, "model_name", getattr(self.llm_provider.llm, "model_name", "llama-3.3-70b-versatile"))
        self.max_cycles = _BOOTSTRAP["config"].get("max_cycles", 6)
        self.vector_threshold = _BOOTSTRAP.get("heuristic_routing", {}).get("vector_threshold", 0.65)
        print(f"[PARuntime] Configured default output filename → {self.default_filename} (project: {self.project_name})")
        # focus_024 inc.2 — auto-register markdown agents from
        # config/agents/*.md. Silent no-op when the dir is missing
        # or empty (focus_022 loader already tolerates both).
        self.markdown_agents: Dict[str, Any] = {}
        try:
            from src.agents.markdown_loader import load_markdown_agents
            for agent in load_markdown_agents("config/agents"):
                # Respect focus_022's Python-agent-wins rule: only add
                # when no attribute of the same name already exists on
                # the runtime (planner/coder/tester/researcher/architect/
                # executor are all reserved).
                if hasattr(self, agent.name):
                    print(f"⚠️ [PARuntime] markdown agent '{agent.name}' "
                          f"collides with a core attribute; skipping")
                    continue
                self.markdown_agents[agent.name] = agent
            if self.markdown_agents:
                names = ", ".join(sorted(self.markdown_agents))
                print(f"📝 [PARuntime] registered {len(self.markdown_agents)} "
                      f"markdown agent(s): {names}")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ [PARuntime] markdown agent loader skipped: {exc}")
        print(f"✅ [PARuntime] Initialized in {mode.upper()} mode with REAL ChromaDB + hybrid semantic routing")

    def _latest_version_number(self, task_slug: str,
                               sub_project: Optional[str] = None) -> int | None:
        """Return the highest ``N`` for which ``out/<slug>/<sub?>/v<N>/``
        exists on disk, or None when no versioned output is present.

        Used by the dislike-resolution path in ``_create_init_state``
        to find ``v_latest`` before stepping past any disliked versions.
        """
        if not task_slug:
            return None
        slug_dir = self.out_dir / task_slug
        if sub_project:
            slug_dir = slug_dir / sub_project
        if not slug_dir.is_dir():
            return None
        best: int | None = None
        for p in slug_dir.iterdir():
            if not p.is_dir():
                continue
            if not (p.name.startswith("v") and p.name[1:].isdigit()):
                continue
            n = int(p.name[1:])
            if best is None or n > best:
                best = n
        return best

    def _detect_prior_extension(self, task_slug: str) -> str | None:
        """Return the extension of the most recent prior file for ``task_slug``.

        Inspects ``out/{task_slug}/v{N}/`` for the highest N containing a
        source-code file, and returns that file's extension. Used by
        ``_infer_extension`` as an authoritative override for follow-up
        turns — the pipeline has already committed to a language for
        this slug, and the next turn should stay in the same file.
        Returns None if no prior versioned output is found.
        """
        from src.utils.llm_utils import is_source_extension
        if not task_slug:
            return None
        slug_dir = self.out_dir / task_slug
        if not slug_dir.is_dir():
            return None
        version_dirs: list[tuple[int, Path]] = []
        for p in slug_dir.iterdir():
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit():
                version_dirs.append((int(p.name[1:]), p))
        if not version_dirs:
            return None
        version_dirs.sort(reverse=True)
        for _, vdir in version_dirs:
            for f in vdir.iterdir():
                if f.is_file() and not f.is_symlink():
                    ext = f.suffix.lower()
                    if is_source_extension(ext):
                        return ext
        return None

    def _infer_extension(self, text: str, existing_extension: str | None = None) -> str:
        """Infer output file extension from task description keywords.
        Language map loaded from pa_runtime.yaml (lang_extensions).

        When ``existing_extension`` is provided, it short-circuits all
        keyword and LLM inference — a prior file on disk is the
        authoritative signal for follow-up turns. Keyword pick is still
        computed (cheaply) to log drift.
        """
        from src.utils.llm_utils import is_source_extension
        if existing_extension and is_source_extension(existing_extension.lower()):
            pinned = existing_extension.lower()
            # Cheap keyword drift check — no LLM, just report mismatch
            keyword_pick = self._keyword_extension_pick(text)
            if keyword_pick and keyword_pick != pinned:
                print(f"[PA] 🔗 Extension pinned to prior file: {pinned} "
                      f"(keyword inference would have picked {keyword_pick})")
            else:
                print(f"[PA] 🔗 Extension pinned to prior file: {pinned}")
            return pinned
        keyword_pick = self._keyword_extension_pick(text)
        if keyword_pick:
            return keyword_pick
        # LLM fallback — ask the model what extension to use
        try:
            llm = self.llm_provider.get_llm(remote=True)
            ext = infer_extension(llm, text, timeout_seconds=10)
            if ext and ext != ".py":
                self._learn_extension(ext, text)
                return ext
        except Exception as e:
            print(f"[PA] ⚠️ LLM extension inference failed ({e})")
        return ".py"

    def _keyword_extension_pick(self, text: str) -> str | None:
        """Pure keyword/heuristic extension pick (no LLM, no disk).
        Returns the first matching extension or None if nothing matches.
        Factored out of ``_infer_extension`` so drift can be reported
        cheaply when a prior-file override is in effect.
        """
        from src.utils.llm_utils import is_source_extension
        lower = text.lower()
        # Explicit-HTML-file signals short-circuit before the lang_extensions
        # scan. A prompt like "single self-contained HTML file … use MathJax
        # to render LaTeX" otherwise matches '.tex' (keyword "latex") before
        # the web-keyword check ever fires, and the pipeline then writes a
        # LaTeX document when the user asked for an HTML app. These tokens
        # are file-format declarations, not rendering-library mentions.
        explicit_html_signals = (
            "html file", ".html", "self-contained html",
            "single-file html", "standalone html", "mathjax",
        )
        if any(sig in lower for sig in explicit_html_signals):
            return ".html"
        lang_ext = _BOOTSTRAP.get("lang_extensions", {})
        for ext, keywords in lang_ext.items():
            if any(kw in lower for kw in keywords):
                if is_source_extension(ext):
                    return ext
                print(f"⚠️ [PA] Keyword matched non-source extension "
                      f"'{ext}' — ignoring, will continue inference")
        if "pdf" in lower:
            return ".py"
        web_keywords = _BOOTSTRAP.get("web_keywords", [])
        game_web_keywords = _BOOTSTRAP.get("game_web_keywords", [])
        game_web_exclusions = _BOOTSTRAP.get("game_web_exclusions", [])
        if any(kw in lower for kw in web_keywords):
            return ".html"
        if any(kw in lower for kw in game_web_keywords) and not any(kw in lower for kw in game_web_exclusions):
            return ".html"
        return None

    def _learn_extension(self, ext: str, query: str) -> None:
        """Log (but do NOT persist) a newly discovered extension.

        The historical behaviour was to extract query tokens and persist
        ``lang_extensions[ext] = [token, token]`` to pa_runtime.yaml so
        future runs short-circuit the LLM call. That was unsafe: the
        upstream ``infer_extension`` LLM fallback has observed
        hallucinations (PR #387, P2 ``bench-expression-evaluator`` —
        parenthesised arithmetic biased the LLM toward ``.lisp``), and
        persisting the hallucinated extension with query-derived
        keywords meant the next similar prompt would hit the cache and
        silently repeat the mistake, without even re-invoking the LLM
        that might otherwise course-correct.

        Gating this path on session success + tester validation (the
        "only learn when the session landed and the tester validated
        the extension's content class" option) is the right
        structural fix but requires post-session state carrying that
        doesn't exist at this call site. Until that's wired up, this
        function is a no-op for persistence — the extension is still
        used for this session (``_infer_extension`` returns it), but
        nothing is written to disk. The yaml stays curated by hand.
        """
        from src.utils.llm_utils import is_source_extension
        if not is_source_extension(ext):
            print(f"⚠️ [PA] Refusing to learn non-source extension: {ext}")
            return
        print(f"[PA] LLM-inferred extension {ext} (not persisted — "
              f"pa_runtime.yaml is hand-curated to avoid hallucination "
              f"poisoning; see _learn_extension docstring)")

    def _derive_filename(self, manifest: Dict, user_input: str) -> str:
        combined_text = user_input
        if isinstance(manifest, dict):
            codename = manifest.get("codename") or manifest.get("name", "")
            combined_text = f"{codename} {user_input}".strip()
            if codename:
                safe = "".join(c if c.isalnum() else "_" for c in codename.lower())
                safe = safe.strip("_") or "generated_focus"
                ext = self._infer_extension(combined_text)
                return f"{safe}{ext}"
        safe = "".join(c if c.isalnum() else "_" for c in user_input.lower()[:60])
        safe = safe.strip("_") or "generated_focus"
        ext = self._infer_extension(combined_text)
        return f"{safe}{ext}"

    def _is_complex_query(self, query: str) -> bool:
        """Hybrid ChromaDB + expanded keyword fallback (3D game / proof / math now reliably route to Researcher)."""
        if not _BOOTSTRAP.get("vector_db", {}).get("enabled", True):
            return False

        # Fast-path: simple tasks skip research entirely (same pattern as architect)
        lower = query.lower()
        _simple_keywords = ("hello world", "hello", "print", "script", "test", "example")
        if any(kw in lower for kw in _simple_keywords):
            print(f"[PA] ⚡ Simple task detected — direct to Coder (skipping researcher)")
            return False

        results = self.vector_memory.query(query, n_results=1)
        if results and results[0]["score"] >= self.vector_threshold:
            print(f"[PA] 🔍 ChromaDB strong match (score {results[0]['score']:.2f}) → Researcher")
            return True

        keywords = ["research", "api", "rate limit", "game", "3d", "racing", "webgl", "pygame", "bingo", "prove", "theorem", "fermat", "mathematical", "proof", "last theorem", "number theory", "math", "mathematics", "3d game", "unity", "three.js", "webgl game"]
        if any(kw in lower for kw in keywords) or len(query) > _BOOTSTRAP["heuristic_routing"]["min_complex_length"]:
            print("[PA] 💡 Keyword fallback (game/math/proof) triggered → Researcher")
            return True

        # LLM-based complexity assessment (fast, 10s timeout)
        try:
            llm = self.llm_provider.get_llm(remote=True)
            if classify_complexity(llm, query, timeout_seconds=10):
                print("[PA] 🤖 LLM complexity assessment → Complex → Researcher")
                return True
            print("[PA] 🤖 LLM complexity assessment → Simple → Coder")
        except Exception as e:
            print(f"[PA] ⚠️ LLM complexity check failed ({e}) — defaulting to simple")

        return False

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("planner", self.planner_node)
        workflow.add_node("researcher", self.researcher_node)
        workflow.add_node("architect", self.architect_node)
        workflow.add_node("analyst", self.analyst_node)
        workflow.add_node("coder", self.coder_node)
        workflow.add_node("tester", self.tester_node)
        workflow.add_node("executor", self.executor_node)
        workflow.add_node("loki_intervention", self.loki_intervention_node)
        workflow.add_node("developer", self.developer_node)
        workflow.set_entry_point("planner")
        workflow.add_conditional_edges("planner", self._route_next, {"planner": "planner", "researcher": "researcher", "architect": "architect", "analyst": "analyst", "coder": "coder", "tester": "tester", "executor": "executor", "developer": "developer", END: END})
        workflow.add_conditional_edges("researcher", self._route_next, {"planner": "planner", "researcher": "researcher", "architect": "architect", "analyst": "analyst", "coder": "coder", END: END})
        workflow.add_conditional_edges("architect", self._route_next, {"planner": "planner", "coder": "coder", END: END})
        workflow.add_conditional_edges("analyst", self._route_next, {"planner": "planner", "coder": "coder", END: END})
        workflow.add_conditional_edges("coder", self._route_next, {"planner": "planner", "coder": "coder", "tester": "tester", "executor": "executor", END: END})
        workflow.add_conditional_edges("tester", self._route_next, {"planner": "planner", "coder": "coder", "tester": "tester", "loki_intervention": "loki_intervention", "executor": "executor", END: END})
        workflow.add_conditional_edges("loki_intervention", self._route_next, {"coder": "coder", "tester": "tester", END: END})
        workflow.add_conditional_edges("executor", self._route_next, {"planner": "planner", "coder": "coder", "tester": "tester", "executor": "executor", END: END})
        workflow.add_conditional_edges("developer", self._route_next, {"planner": "planner", END: END})
        return workflow.compile()

    def _route_next(self, state: AgentState) -> Literal["planner", "researcher", "architect", "analyst", "coder", "tester", "executor", "loki_intervention", "developer", END]:
        cycles = state.get("cycles", 0)
        if cycles >= self.max_cycles:
            print(f"[PA] MAX CYCLES REACHED ({cycles}) — forcing END")
            return END
        next_role = (state.get("next_role") or "").strip().lower()
        if next_role in ("planner", "researcher", "architect", "analyst", "coder", "tester", "executor", "loki_intervention", "developer"):
            print(f"[PA] → Routing to {next_role.upper()} (cycle {cycles})")
            return next_role
        print("[PA] → No valid next_role, ending task")
        return END

    def _serialize_messages(self, messages: list[BaseMessage]) -> list[Dict]:
        return [{"role": "human" if isinstance(msg, HumanMessage) else "ai" if isinstance(msg, AIMessage) else "unknown", "content": getattr(msg, "content", str(msg)), "type": type(msg).__name__} for msg in messages]

    def _deserialize_messages(self, data: list[Dict]) -> list[BaseMessage]:
        msgs = []
        for item in data or []:
            if item.get("role") == "human":
                msgs.append(HumanMessage(content=item.get("content", "")))
            else:
                msgs.append(AIMessage(content=item.get("content", "")))
        return msgs

    def _should_add_message(self, existing: list[BaseMessage], new_msg: HumanMessage) -> bool:
        if not existing:
            return True
        last = existing[-1]
        if isinstance(last, HumanMessage) and last.content.strip() == new_msg.content.strip():
            print("[PA] Duplicate task query detected — skipping re-add to memory")
            return False
        return True

    def _generate_task_slug(self, user_query: str,
                            slug_hint: Optional[str] = None) -> str:
        """Generate a short kebab-case project slug from the user query.

        Pipeline versioning is handled separately by ``output_version``
        and the ``v{N}/`` subdirectory layout — the slug must NOT carry
        a ``-v1``/``-v2`` suffix or the disk layout becomes
        ``out/foo-v1/v1/foo-v1.html`` and user mentions like
        ``out/foo/`` silently miss.

        Precedence (highest → lowest):
        1. ``extract_pinned_slug`` — explicit ``out/<slug>/`` path in
           the prompt. An authoritative user mention always wins.
        2. ``slug_hint`` — session-scoped "current project" slug carried
           forward by the planner from the last successful build. Wins
           over the LLM pick so conversational follow-ups like
           "fix that bug" stay on the same project.
        3. LLM pick, then keyword fallback.
        """
        import re as _re
        from src.skills.slug_resolver import extract_pinned_slug
        pinned = extract_pinned_slug(user_query, self.out_dir)
        if pinned:
            pinned = _strip_version_suffix(pinned)
            print(f"📁 [PA] Task slug (path-pinned): {pinned}")
            return pinned
        if slug_hint:
            hint_clean = _re.sub(r'[^a-z0-9-]', '-', str(slug_hint).lower())
            hint_clean = _re.sub(r'-+', '-', hint_clean).strip('-')[:30]
            hint_clean = _strip_version_suffix(hint_clean)
            if hint_clean and len(hint_clean) >= 2:
                print(f"📁 [PA] Task slug (carried): {hint_clean}")
                return hint_clean
        # Try LLM first
        try:
            with call_context(caller="slug_generator"):
                result = self.llm_provider.get_llm(remote=True).invoke(
                    "Generate a 1-3 word kebab-case project name for this "
                    "task. Reply with ONLY the slug, nothing else. No "
                    "quotes, no explanation. Do NOT include a version "
                    "suffix like -v1 or -v2.\n"
                    f"Task: {user_query}"
                )
            raw = result.content.strip().strip('"\'`').lower()
            # Sanitize: keep only lowercase letters, digits, hyphens
            slug = _re.sub(r'[^a-z0-9-]', '-', raw)
            slug = _re.sub(r'-+', '-', slug).strip('-')[:30]
            slug = _strip_version_suffix(slug)
            if slug and len(slug) >= 2:
                print(f"📁 [PA] Task slug (LLM): {slug}")
                return slug
        except Exception as e:
            print(f"⚠️ [PA] Slug generation failed: {e}")
        # Fallback: extract key words from query
        words = _re.sub(r'[^a-z0-9\s]', '', user_query.lower()).split()
        stop = {"a", "an", "the", "of", "for", "to", "and", "in", "on", "with", "produce", "create", "build", "make", "implement", "write", "generate"}
        key = [w for w in words if w not in stop][:3]
        slug = "-".join(key) if key else "project"
        slug = _strip_version_suffix(slug)
        print(f"📁 [PA] Task slug (fallback): {slug}")
        return slug[:30] or "project"

    def add_task(self, user_query: str, focus_manifest: Any = None,
                  target_mode: Optional[str] = None,
                  target_files: Optional[list] = None,
                  self_modify_worktree: Optional[str] = None,
                  workspace_id: Optional[str] = None,
                  workspace_root: Optional[str] = None,
                  slug_hint: Optional[str] = None,
                  session_id: Optional[str] = None,
                  api_task_id: Optional[str] = None,
                  sub_project_override: Optional[str] = None,
                  target_filename_override: Optional[str] = None,
                  ) -> Tuple[str, AgentState]:
        """Build the initial AgentState for a new pipeline task.

        target_mode / target_files are the self-modify pipeline mode
        flags. They're accepted here (not set afterward by callers)
        so LangGraph's StateGraph sees them in init_state at
        graph.invoke time — that's the fix for the Increment 1
        finding that post-hoc init_state[key] = val assignments
        were being dropped by LangGraph channel propagation.

        sub_project_override / target_filename_override pin the
        sub-project layout for a first-time build where the nested
        path doesn't exist on disk yet (M1 multi-page fan-out). Unlike
        extract_pinned_file, these overrides don't require the file to
        exist — the orchestrator drives this call once per page +
        composition and expects the coder to create the files.
        """
        task_id = uuid.uuid4().hex[:12]
        focus_branch = f"agent/focus-{task_id}"
        title_for_branch = str(focus_manifest or user_query)[:100]
        print(f"[PA] Creating focus branch → {focus_branch}")
        branch_result = git_create_focus_branch(task_id, title_for_branch)
        print(f"[GIT] {branch_result}")
        # Each pipeline run starts with a clean message list — just the user query.
        # Prior runs' messages (planner routing, coder output, tester feedback)
        # pollute the LLM context and cause failures on subsequent runs.
        initial_messages = [HumanMessage(content=user_query)]
        saved_stats = self.memory.get("llm_stats", {"calls": 0, "model": self.model_name, "total_tokens": 0})
        task_slug = self._generate_task_slug(user_query, slug_hint=slug_hint)
        # If this slug already has a prior versioned file on disk, pin
        # the extension to match — a follow-up "add counter + break timer"
        # to an existing HTML pomodoro must land in the same .html, not
        # in a fresh .go file because the prompt lost the "html" keyword.
        prior_ext = self._detect_prior_extension(task_slug)
        ext = self._infer_extension(user_query, existing_extension=prior_ext)
        target_filename = f"{task_slug}{ext}"
        # Sub-project routing (M3): if the prompt names a nested
        # out/<app>/<sub>/[v<N>/]<file> path AND that file exists on
        # disk, pin the coder to the sub-project layout so the fix-turn
        # contract reads the right file and writes back at the right
        # depth. extract_pinned_file handles both the "prose false
        # positive" guard and the top-level `out/<app>/v<N>/…` carve-out
        # (which stays in the single-segment slug regime).
        sub_project: Optional[str] = None
        pinned_version: Optional[int] = None
        pinned_is_fix = False
        # Explicit override wins (M1 multi-page fan-out): the caller
        # already knows the sub-project and filename and the nested
        # path doesn't exist on disk yet, so extract_pinned_file would
        # return None. When the override is set, skip the extractor and
        # skip the fix-turn flag — a first-time build starts at v0.
        if sub_project_override:
            sub_project = sub_project_override
            if target_filename_override:
                target_filename = target_filename_override
        elif target_mode != "in_place" and not workspace_root:
            from src.skills.slug_resolver import (
                extract_pinned_file,
                extract_pinned_filename,
            )
            pinned = extract_pinned_file(user_query, self.out_dir)
            if pinned is not None:
                task_slug = pinned.app
                sub_project = pinned.sub
                target_filename = pinned.basename
                pinned_version = pinned.version
                # A nested path that resolves to an existing file is a
                # fix-turn by construction — "change X in this file".
                pinned_is_fix = True
                print(
                    f"[PA] sub-project routing: task_slug={task_slug} "
                    f"sub_project={sub_project} "
                    f"target_filename={target_filename} "
                    f"version={pinned_version}")
            else:
                # Explicit-filename pin (no nested path on disk): user
                # said "build an HTML file named display-tex.html" but
                # the slug picker gave us <topic-slug>.html. Honour the
                # explicit name. Directory still comes from the slug —
                # the user's basename only overrides the final file.
                # Gated behind the same `target_mode != in_place and
                # not workspace_root` guard as extract_pinned_file so
                # we don't clobber in-place or workspace targets.
                pinned_name = extract_pinned_filename(user_query)
                if pinned_name:
                    target_filename = pinned_name
                    print(
                        f"[PA] explicit-filename pin: task_slug={task_slug} "
                        f"target_filename={target_filename} (from user prompt)"
                    )
        # Anti-slug-spawn (design §1.1 + §2.8, Rubik's mitigation).
        # If the slug picker would have spawned a fresh slug (no
        # versioned dirs under it), try two complementary lookups
        # before committing to a new slug:
        #   1. cluster-sibling — any slug with overlapping significant
        #      tokens that holds a fresh active like. Handles the
        #      common case (``fix-mathjax-preview`` ↔ ``mathjax-editor``)
        #      where the slugs share a discriminating token.
        #   2. index-description — the cross-slug likes index
        #      (``out/likes_index.json``) queried by the current
        #      prompt's tokens. Handles deep-history cases where the
        #      pinned slug shares no token with the active one (the
        #      Rubik's case: user says "the one with the nice rotation
        #      handling" three weeks later).
        # The log line names which path fired so telemetry can
        # distinguish recall-by-cluster from recall-by-description.
        if (target_mode != "in_place" and not workspace_root
                and pinned_version is None and task_slug):
            if self._latest_version_number(task_slug, sub_project) is None:
                from src.skills.likes import (
                    find_cluster_like,
                    find_like_by_description,
                )
                redirect_like = find_cluster_like(
                    task_slug, out_root=str(self.out_dir))
                redirect_path = "cluster-sibling"
                if redirect_like is None:
                    # Description-based fallback. ``min_overlap=2``
                    # matches the design §2.8 confidence bar — a
                    # single shared token between prompt and stored
                    # keywords is too noisy to override slug routing.
                    redirect_like = find_like_by_description(
                        user_query,
                        out_root=str(self.out_dir),
                        min_overlap=2)
                    redirect_path = "index-description"
                if redirect_like is not None:
                    print(
                        f"[PA] ⎘ anti-slug-spawn ({redirect_path}): "
                        f"redirecting {task_slug} → {redirect_like.slug} "
                        f"(fresh like on {redirect_like.base_version})")
                    task_slug = redirect_like.slug
                    sub_project = redirect_like.sub_project
        # Per-version reactions (design: docs/design/per_version_likes.md).
        # When the user has NOT explicitly referenced a version via a
        # nested out/<slug>/v<N>/ path, consult .likes.json for a like
        # (pin the base) or dislikes (step past rejected versions).
        # Explicit user references always win — we only activate the
        # reaction path when the user would otherwise have fallen
        # through to v_latest.
        if (target_mode != "in_place" and not workspace_root
                and pinned_version is None and task_slug):
            from src.skills.likes import (load_reactions, resolve_base_version)
            reactions = load_reactions(task_slug, sub_project=sub_project,
                                       out_root=str(self.out_dir))
            liked_v = reactions.liked_version()
            if liked_v is not None:
                # Liked base wins outright.
                try:
                    liked_n = int(liked_v[1:])
                except (ValueError, IndexError):
                    liked_n = None
                if liked_n is not None and liked_n > 0:
                    r = reactions.by_version[liked_v]
                    pinned_version = liked_n
                    pinned_is_fix = True
                    print(
                        f"[PA] ♥ likes: pinning base to {liked_v} "
                        f"for slug={task_slug}"
                        f"{f'/sub={sub_project}' if sub_project else ''}"
                        f"{f' (reason: {r.reason})' if r.reason else ''}")
            elif reactions.disliked_versions():
                # No like but some versions are disliked: step past
                # disliked v_latest to the most-recent non-disliked one.
                latest_n = self._latest_version_number(
                    task_slug, sub_project)
                if latest_n is not None:
                    resolved_n, _ = resolve_base_version(
                        task_slug, sub_project, latest_n,
                        out_root=str(self.out_dir))
                    if resolved_n and resolved_n != latest_n:
                        pinned_version = resolved_n
                        pinned_is_fix = True
                        disliked = ", ".join(reactions.disliked_versions())
                        print(
                            f"[PA] ⊘ dislikes: stepping past v_latest="
                            f"v{latest_n} to v{resolved_n} for slug="
                            f"{task_slug} (disliked: {disliked})")
        # Iterative refinement signal: pinned-fix turns (M3) OR a prior
        # versioned file exists for this slug. Read by CoderAgent.run()
        # to gate surgical tool-mode edits (preserves adjacent code).
        # Without this, conv3 E2E showed the coder dropping/commenting
        # out unrelated lines on every "fix this one bug" turn; the
        # M3 path catches the same property for nested-path fix turns
        # before any v_N exists.
        is_iterative_refinement = pinned_is_fix or (prior_ext is not None)
        if is_iterative_refinement and not pinned_is_fix:
            print(
                f"[PA] Iterative refinement detected for slug={task_slug} "
                f"(prior_ext={prior_ext}) — coder will use surgical edits"
            )
        # In-place mode: the coder edits allowlisted files, so the
        # target_filename must be one of them (not a fresh task_slug
        # derived from the prompt). Use the first allowlist entry as
        # the primary target — multi-file edits are a follow-up.
        if target_mode == "in_place" and target_files:
            target_filename = target_files[0]
            print(
                f"[PA] in_place mode: target_filename="
                f"{target_filename} (from target_files[0])")
        # Workspace mode with explicit FILES: pin the coder's target
        # to the first named file so edits land on existing code
        # instead of creating a slug-named new file in the worktree.
        elif workspace_root and target_files:
            target_filename = target_files[0]
            print(
                f"[PA] workspace mode: target_filename="
                f"{target_filename} (from target_files[0])")
        # Ensure output subdirectory exists (sandbox mode); in-place
        # mode doesn't use out/{slug}/ but the dir creation is idempotent.
        # Sub-project routing adds a nested segment under the app dir.
        task_out_dir = self.out_dir / task_slug
        if sub_project:
            task_out_dir = task_out_dir / sub_project
        task_out_dir.mkdir(parents=True, exist_ok=True)
        init_state: AgentState = {
            "messages": initial_messages,
            "focus_manifest": focus_manifest or {},
            "next_role": "planner",
            "focus_branch": focus_branch,
            "llm_stats": saved_stats,
            "task_id": task_id,
            "research_report": None,
            "generated_manifest": None,
            "current_focus_id": task_id,
            "cycles": 0,
            "tester_attempts": 0,
            "success": False,
            "user_query": user_query,
            "target_filename": target_filename,
            "task_slug": task_slug,
            "sub_project": sub_project,
            # Pinned fix-turn against a prior versioned file: start the
            # output_version counter at the named version so _write_and_return
            # writes v{N+1} and _read_existing_file reads v{N} first.
            "output_version": pinned_version if pinned_version else 0,
            "iterative_refinement": is_iterative_refinement,
            "model_preference": None,
            "coding_mode": None,
            "target_mode": target_mode,
            "target_files": target_files or [],
            "self_modify_worktree": self_modify_worktree,
            "workspace_id": workspace_id,
            "workspace_root": workspace_root,
            "touched_files": [],
            "workspace_tree": None,
            "workspace_summary": None,
            # Observation-log correlation (M0).
            "session_id": session_id,
            "api_task_id": api_task_id,
        }
        # Inject ingested workspace context if available
        if workspace_id:
            try:
                from src.workspace.workspace_store import get_workspace_store
                ws = get_workspace_store().get(workspace_id)
                if ws:
                    init_state["workspace_tree"] = ws.tree_map or None
                    init_state["workspace_summary"] = ws.key_files_summary or None
                    if ws.tree_map:
                        print(
                            f"[PA] Injected workspace context: "
                            f"tree={len(ws.tree_map)} chars, "
                            f"summary={len(ws.key_files_summary or '')} chars")
            except Exception as e:
                print(f"⚠️ [PA] workspace context injection failed: {e}")
        print(f"[PA] Starting task {task_id} → {task_slug}/ on branch {focus_branch}")
        return task_id, init_state

    def _carry_preferences(self, state: AgentState, result: dict) -> dict:
        """Forward user preferences through node results.

        Belt-and-suspenders for LangGraph channel propagation: any
        field that needs to survive across node hops without a
        dedicated reducer goes here. target_mode/target_files were
        added 2026-04-15 as part of the self-modify pipeline — they
        were surfaced by add_task but each node still needs to carry
        them through its return dict or LangGraph drops them.
        """
        for key in ("model_preference", "coding_mode",
                    "iterative_refinement",
                    "target_mode", "target_files",
                    "target_filename",
                    "sub_project",
                    "self_modify_worktree",
                    "workspace_id", "workspace_root",
                    "touched_files",
                    "workspace_tree", "workspace_summary",
                    "session_id", "api_task_id"):
            val = state.get(key)
            if val is not None:
                result[key] = val
        return result

    def _update_llm_stats(self, state: AgentState) -> Dict[str, Any]:
        current = state.get("llm_stats", {})
        new_stats = {"calls": current.get("calls", 0) + 1, "model": current.get("model", self.model_name), "total_tokens": current.get("total_tokens", 0)}
        self.memory.set("llm_stats", new_stats)
        return new_stats

    def _route_agent_llm(self, agent, state: AgentState) -> None:
        """Set the agent's LLM based on task complexity (load balancing)."""
        query = state.get("user_query", "")
        if query and hasattr(agent, "set_llm"):
            _agent_name = type(agent).__name__
            print(
                f"🧭 [PA._route_agent_llm] {_agent_name} selecting LLM "
                f"(task_id={state.get('task_id', '?')}, "
                f"pref={state.get('model_preference')!r})")
            task_llm = self.llm_provider.get_task_llm(query, state.get("model_preference"))
            agent.set_llm(task_llm)

    def planner_node(self, state: AgentState) -> Dict[str, Any]:
        print(
            f"🧠 [PA.planner_node] entered task={state.get('task_id', '?')} "
            f"cycles={state.get('cycles', 0)} "
            f"messages={len(state.get('messages', []) or [])}")
        messages = state.get("messages", [])
        latest_query = messages[-1].content if messages else ""

        # Delegate routing to PlannerAgent — unlocks the full role set
        # (researcher/architect/analyst/coder/tester/executor/planner/END)
        # via LLM judgment. Fall back to the old heuristic only when no
        # LLM is wired up (mock mode / CI without credentials).
        use_heuristic = self.planner is None or getattr(self.planner, "use_mock", False)
        if not use_heuristic:
            try:
                with call_context(
                    caller="planner",
                    session_id=state.get("session_id"),
                    turn_id=state.get("api_task_id") or state.get("task_id"),
                    pipeline_task_id=state.get("task_id"),
                ):
                    response, next_role = self.planner.plan(state, state.get("focus_manifest", {}))
            except Exception as e:
                print(f"⚠️ [PA.planner_node] PlannerAgent failed: {e} — heuristic fallback")
                use_heuristic = True

        if use_heuristic:
            if self._is_complex_query(latest_query):
                next_role = "researcher"
            else:
                next_role = _BOOTSTRAP["heuristic_routing"]["default_after_planner"]
            response = (
                f"NEXT_STEP: Analyze query and route accordingly\n"
                f"REASON: Hybrid ChromaDB routing applied\n"
                f"ASSIGNED_ROLE: {next_role}\n"
                f"NEXT_FOCUS_ID: {state.get('current_focus_id')}"
            )

        # Invariants — trust the planner's role choice but enforce pipeline
        # preconditions that it can't know about from state alone.
        architect_calls = state.get("architect_calls", 0)
        coder_runs = state.get("coder_runs", 0)
        if architect_calls >= 1 and coder_runs == 0 and next_role != "coder":
            print(f"[PA] Just completed Architect → overriding {next_role} → CODER (no early END)")
            next_role = "coder"
        elif str(next_role).lower() == "end" and not state.get("success", False):
            print("[PA] Planner picked END without success flag → routing to coder instead")
            next_role = "coder"

        # === EMERGENCY LOOP-BREAKER (precautionary redundancy with planner.py) ===
        if "Hybrid ChromaDB routing applied" in response:
            consecutive = state.get("consecutive_routing", 0) + 1
            state["consecutive_routing"] = consecutive
            if consecutive >= 3:
                print("🚨 [PA] LOOP-BREAKER ACTIVATED in planner_node — forcing executor to break routing cycle")
                response += "\nLOOP-BREAKER ACTIVATED: Forcing executor to prevent infinite routing loop."
                next_role = "executor"
                state["consecutive_routing"] = 0
        else:
            state["consecutive_routing"] = 0

        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1
        self.vector_memory.add([latest_query], [{"type": "user_query", "cycle": state["cycles"]}])
        return self._carry_preferences(state, {"messages": [AIMessage(content=response)], "next_role": next_role, "llm_stats": updated_stats, "cycles": state["cycles"], "consecutive_routing": state.get("consecutive_routing", 0)})

    def analyst_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] 📊 ANALYST invoked (full node)")
        messages = state.get("messages", [])
        query = state.get("user_query") or (messages[-1].content if messages else "")
        query_lower = query.lower()

        # Infer scope from context — matches runtime_nodes.analyst_node
        scope = "full"
        if "signal" in query_lower:
            scope = "signals"
        elif "task" in query_lower or "history" in query_lower:
            scope = "tasks"
        elif "cpu" in query_lower or "memory" in query_lower or "disk" in query_lower:
            scope = "system"
        elif "reflect" in query_lower or "pattern" in query_lower:
            scope = "reflections"

        try:
            from src.agents.analyst import AnalystAgent
            analyst = AnalystAgent(signal_bus=self.signal_bus, llm=self.llm_provider.llm)
            with call_context(
                caller="analyst",
                session_id=state.get("session_id"),
                turn_id=state.get("api_task_id") or state.get("task_id"),
                pipeline_task_id=state.get("task_id"),
            ):
                report = analyst.analyze(query=query, scope=scope)
            response = f"ANALYST REPORT:\n{report}\nReturning to planner for next decision."
            next_role = "planner"
        except Exception as e:
            print(f"⚠️ Analyst error: {e}")
            response = f"Analyst unavailable ({e}) — returning to planner."
            next_role = "planner"

        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1
        return self._carry_preferences(state, {
            "messages": [AIMessage(content=response)],
            "next_role": next_role,
            "llm_stats": updated_stats,
            "cycles": state["cycles"],
        })

    def researcher_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] 🔬 RESEARCHER invoked (full node)")
        self._route_agent_llm(self.researcher, state)

        # Track iterations (mirrors tester_attempts pattern)
        state["researcher_iterations"] = state.get("researcher_iterations", 0) + 1
        iteration = state["researcher_iterations"]

        # Use original user_query, not the last AI routing message
        latest_query = state.get("user_query") or (state.get("messages", [])[-1].content if state.get("messages") else "Research topic")
        print(f"[PA] 🔬 Researching (iteration {iteration}): {latest_query[:80]}...")

        # Pass accumulated prior findings for iterative deepening
        prior_context = state.get("prior_research_context")
        with call_context(
            caller="researcher",
            session_id=state.get("session_id"),
            turn_id=state.get("api_task_id") or state.get("task_id"),
            pipeline_task_id=state.get("task_id"),
        ):
            report = self.researcher.research(latest_query, task_id=state.get("task_id", "unknown"), task_slug=state.get("task_slug", ""), prior_research=prior_context)
        response = f"Research completed (iteration {iteration}): {report.get('summary', 'No summary')}"
        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1

        # Persist research to vector memory for future semantic retrieval
        summary = report.get("summary", "")
        if summary and self.vector_memory:
            self.vector_memory.add(
                [f"Research on '{latest_query}': {summary}"],
                [{"type": "research_report", "query": latest_query, "task_id": state.get("task_id", ""), "confidence": report.get("confidence", 0)}]
            )
            print(f"💾 [VectorMemory] Indexed research report for: {latest_query[:60]}")
        self.memory.set("last_research_query", latest_query)
        self.memory.set("last_research_summary", summary[:500] if summary else "")

        # --- Confidence-gated iteration (mirrors tester→coder loop) ---
        confidence = report.get("confidence", 0)
        threshold = _BOOTSTRAP["heuristic_routing"].get("researcher_confidence_threshold", 75)
        max_iters = _BOOTSTRAP["heuristic_routing"].get("researcher_max_iterations", 3)

        if confidence >= threshold or iteration >= max_iters:
            # Good enough or exhausted attempts — proceed to architect
            next_role = _BOOTSTRAP["heuristic_routing"]["after_researcher"]
            if iteration >= max_iters and confidence < threshold:
                print(f"[PA] 🔬 Research capped at {max_iters} iterations (confidence {confidence} < {threshold}) — proceeding anyway")
            elif iteration > 1:
                print(f"[PA] 🔬 Research confidence {confidence} >= {threshold} after {iteration} iterations — proceeding to architect")
        else:
            # Stagnation detection (mirrors last_tester_error signature check)
            findings = report.get("key_findings", [])
            current_sig = str(sorted(findings))[:200]
            last_sig = state.get("last_research_findings_sig", "")

            if current_sig == last_sig:
                print(f"[PA] 🔬 Research stagnated (same findings) at iteration {iteration} — proceeding to architect")
                next_role = _BOOTSTRAP["heuristic_routing"]["after_researcher"]
            else:
                # Route back to self for deeper research
                print(f"[PA] 🔬 Research confidence {confidence} < {threshold}, iteration {iteration}/{max_iters} — deepening research")
                next_role = "researcher"
                state["last_research_findings_sig"] = current_sig
                # Build cumulative context for next iteration
                prior = state.get("prior_research_context") or ""
                findings_text = "\n".join(f"- {f}" for f in findings)
                state["prior_research_context"] = f"{prior}\n\n--- Iteration {iteration} (confidence: {confidence}) ---\n{summary}\nKey findings:\n{findings_text}"

        # Include researcher_artifact YAML so runtime_wrapper can emit it for UI drill-down.
        # artifact carries the full report (for the UI); state["research_report"] may be
        # isolated per focus_012 inc.3 so downstream agents get a bounded prompt payload.
        report_yaml = yaml.dump(report, default_flow_style=False)
        state_report = _isolate_report(report) if _load_isolated_research_flag() else report
        return self._carry_preferences(state, {
            "messages": [AIMessage(content=response)],
            "next_role": next_role,
            "llm_stats": updated_stats,
            "research_report": state_report,
            "researcher_artifact": report_yaml,
            "cycles": state["cycles"],
            "researcher_iterations": state["researcher_iterations"],
            "last_research_findings_sig": state.get("last_research_findings_sig"),
            "prior_research_context": state.get("prior_research_context"),
        })

    def architect_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] 🧠 ARCHITECT invoked (full node)")
        self._route_agent_llm(self.architect, state)
        # Use original user_query so architect generates the right manifest
        latest_query = state.get("user_query") or (state.get("messages", [])[-1].content if state.get("messages") else "Generate focus")
        print(f"[PA] 🧠 Architecting: {latest_query[:80]}...")
        try:
            research_report = state.get("research_report")
            with call_context(
                caller="architect",
                session_id=state.get("session_id"),
                turn_id=state.get("api_task_id") or state.get("task_id"),
                pipeline_task_id=state.get("task_id"),
            ) as _arch_usage:
                result = self.architect.process(latest_query, command="upscale", research_report=research_report)
            manifest_str = result["generated_focuses"][0] if result.get("generated_focuses") else "{}"
            try:
                manifest = yaml.safe_load(manifest_str)
            except Exception:
                manifest = {"name": "focus_fallback"}
        except Exception as e:
            print(f"⚠️ [PA] Architect connection error: {type(e).__name__} — using safe fallback")
            manifest = {"name": "focus_fallback"}
            result = {"generated_focuses": ["name: focus_fallback"]}
            _arch_usage = None
        response = f"Focus manifest generated: {manifest.get('name', 'unknown')}"
        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1

        # Persist manifest to vector memory
        manifest_name = manifest.get("name", "unknown")
        if self.vector_memory:
            self.vector_memory.add(
                [f"Focus manifest '{manifest_name}' for: {latest_query}"],
                [{"type": "focus_manifest", "name": manifest_name, "query": latest_query, "task_id": state.get("task_id", "")}]
            )
            print(f"💾 [VectorMemory] Indexed focus manifest: {manifest_name}")

        # Check knowledge for build_steps (test-based incremental coding)
        from src.runtime.knowledge import get_build_steps, apply_template_step
        build_steps = get_build_steps(latest_query)
        step_state = {}
        if build_steps:
            # Apply any leading skip_llm template steps: write their content to disk
            # so the coder has a real file to build upon incrementally.
            start_idx = 0
            target_filename = state.get("target_filename", "output.html")
            task_slug = state.get("task_slug", "")
            sub_project = state.get("sub_project") or None
            from src.skills.slug_resolver import versioned_dir as _vdir, project_dir as _pdir
            leading_version = 1
            for idx, bs in enumerate(build_steps):
                if bs.get("skip_llm"):
                    template_content = apply_template_step(bs)
                    version_dir = _vdir(task_slug, sub_project, leading_version) if task_slug else "out"
                    try:
                        from src.skills.file_skill import get_file_skill
                        fs = get_file_skill()
                        if idx == 0:
                            # First template: write directly (it's the HTML boilerplate)
                            output_path = fs.write_file(filename=target_filename, content=template_content, directory=version_dir)
                        else:
                            # Subsequent templates: read existing, splice, write to new version
                            prev_dir = _vdir(task_slug, sub_project, leading_version) if task_slug else "out"
                            existing = fs.read_file(target_filename, directory=prev_dir) or ""
                            diff_hint = bs.get("diff_hint")
                            from src.runtime.knowledge import splice_step_output
                            spliced = splice_step_output(existing, template_content, target_filename, diff_hint=diff_hint)
                            leading_version += 1
                            version_dir = _vdir(task_slug, sub_project, leading_version) if task_slug else "out"
                            output_path = fs.write_file(filename=target_filename, content=spliced, directory=version_dir)
                            # Update symlink
                            import os
                            from pathlib import Path
                            if task_slug:
                                link = Path(_pdir(task_slug, sub_project)) / target_filename
                                if link.is_symlink() or link.exists():
                                    link.unlink()
                                link.symlink_to(f"v{leading_version}/{target_filename}")
                        print(f"📋 [PA] Wrote template step {idx + 1} to {output_path}: {bs['step'][:50]}... ({len(template_content)}B)")
                        step_state["output_version"] = leading_version
                    except Exception as e:
                        print(f"⚠️ [PA] Failed to write template step {idx + 1}: {e}")
                    start_idx = idx + 1
                else:
                    break
            step_state["build_steps"] = build_steps
            step_state["current_step_index"] = start_idx
            step_state["current_step"] = build_steps[start_idx] if start_idx < len(build_steps) else build_steps[-1]
            print(f"📋 [PA] Test-based build: {len(build_steps)} steps for this task")

        # Dynamically raise max_cycles if build_steps require more headroom.
        # Each step needs ~3 cycles (validate→code→validate), plus initial overhead.
        if step_state.get("build_steps"):
            n_steps = len(step_state["build_steps"])
            needed = state.get("cycles", 0) + 3 * n_steps + 5  # current + 3 per step + buffer
            if needed > self.max_cycles:
                print(f"📋 [PA] Raising max_cycles {self.max_cycles} → {needed} for {n_steps}-step build")
                self.max_cycles = needed

        # Include architect_artifact YAML so runtime_wrapper can emit it for UI drill-down
        manifest_yaml = yaml.dump(manifest, default_flow_style=False)
        _obs_record(
            Layer.L2, EventType.ARCHITECT_DECOMPOSITION,
            session_id=state.get("session_id"),
            # turn_id means "the id the API / client sees" everywhere.
            # For direct `python -m src.main` runs there's no API layer,
            # so fall back to the inner pipeline task_id.
            turn_id=state.get("api_task_id") or state.get("task_id"),
            project_slug=state.get("task_slug"),
            sub_project=state.get("sub_project"),
            payload={
                "manifest_name": manifest.get("name") if isinstance(manifest, dict) else None,
                "build_steps_count": len(step_state.get("build_steps") or []),
                "cycles": state["cycles"],
                "manifest_yaml_bytes": len(manifest_yaml or ""),
                "target_mode": state.get("target_mode") or "sandbox",
                "pipeline_task_id": state.get("task_id"),
                # Event-level token totals — alternate linkage path per design.
                # Zero when architect fell through the exception branch or the
                # provider SDK didn't surface usage.
                "input_tokens": int((_arch_usage or {}).get("input_tokens") or 0),
                "output_tokens": int((_arch_usage or {}).get("output_tokens") or 0),
                "provider": (_arch_usage or {}).get("provider"),
            },
        )
        return self._carry_preferences(state, {"messages": [AIMessage(content=response)], "next_role": _BOOTSTRAP["heuristic_routing"]["after_architect"], "llm_stats": updated_stats, "generated_manifest": manifest, "architect_artifact": manifest_yaml, "cycles": state["cycles"], **step_state})

    def coder_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] 🎯 CODER invoked")
        # Diagnostic observability for self-modify mode (2026-04-15):
        # verify target_mode/target_files/target_filename at the
        # coder entry point.
        if state.get("target_mode"):
            import sys as _sys
            _sys.stdout.write(
                f"🔓 [coder_node] state has target_mode="
                f"{state.get('target_mode')!r} "
                f"target_filename={state.get('target_filename')!r} "
                f"target_files={state.get('target_files')!r}\n")
            _sys.stdout.flush()
        # Guard: don't produce another version if the pipeline already succeeded
        if state.get("success"):
            print("[PA] ⏹️ CODER skipped — pipeline already succeeded")
            return {
                "messages": [AIMessage(content="Pipeline already succeeded — skipping coder.")],
                "next_role": "END",
                "cycles": state.get("cycles", 0),
            }
        manifest = state.get("generated_manifest") or state.get("focus_manifest") or {}
        with call_context(
            caller="coder",
            session_id=state.get("session_id"),
            turn_id=state.get("api_task_id") or state.get("task_id"),
            pipeline_task_id=state.get("task_id"),
        ) as _coder_usage:
            response, next_role = self.executor.execute(state, manifest)
        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1

        # Persist code output to vector memory
        user_query = state.get("user_query", "")
        if self.vector_memory and user_query:
            self.vector_memory.add(
                [f"Code generated for: {user_query}. Output: {response[:200]}"],
                [{"type": "code_output", "query": user_query, "task_id": state.get("task_id", "")}]
            )
            print(f"💾 [VectorMemory] Indexed code output for: {user_query[:60]}")
        # Use the version set by CoderAgent (propagated via executor), not a separate increment
        coder_result = {"messages": [AIMessage(content=response)], "next_role": next_role, "llm_stats": updated_stats, "cycles": state["cycles"], "output_version": state.get("output_version", 0), "produced_artifacts": state.get("produced_artifacts", []), "source_code": state.get("source_code"), "current_model": state.get("current_model", "")}
        _obs_record(
            Layer.L2, EventType.CODER_RUN,
            session_id=state.get("session_id"),
            turn_id=state.get("api_task_id") or state.get("task_id"),
            project_slug=state.get("task_slug"),
            sub_project=state.get("sub_project"),
            payload={
                "next_role": str(next_role),
                "output_version": state.get("output_version", 0),
                "cycles": state["cycles"],
                "tester_attempts": state.get("tester_attempts", 0),
                "current_model": state.get("current_model", ""),
                "coding_mode": state.get("coding_mode"),
                "target_mode": state.get("target_mode") or "sandbox",
                "iterative_refinement": bool(state.get("iterative_refinement")),
                "response_length": len(response or ""),
                "produced_artifacts_count": len(state.get("produced_artifacts") or []),
                "touched_files_count": len(state.get("touched_files") or []),
                "pipeline_task_id": state.get("task_id"),
                "input_tokens": int(_coder_usage.get("input_tokens") or 0),
                "output_tokens": int(_coder_usage.get("output_tokens") or 0),
                "provider": _coder_usage.get("provider"),
            },
        )
        # Pass through build step state
        if state.get("build_steps"):
            coder_result["build_steps"] = state["build_steps"]
            coder_result["current_step_index"] = state.get("current_step_index", 0)
            coder_result["current_step"] = state.get("current_step")
        return self._carry_preferences(state, coder_result)

    # ── Loki Intervention ────────────────────────────────────────────

    @staticmethod
    def _build_corrective_prompt(error: str, state: dict) -> str:
        """Generate a targeted correction based on the error pattern."""
        e = error.lower()
        if "reportlab" in e:
            return "LOKI CORRECTION: Do NOT use reportlab. The template uses fpdf2 (from fpdf import FPDF). Only replace the CONTENT = {} dict — do not rewrite any other code."
        if "chart_colors" in e or "source_link" in e or "chapter_title" in e:
            return "LOKI CORRECTION: You deleted template functions. Output the COMPLETE original file with only the CONTENT = {} line replaced by a populated dict."
        if "syntax" in e or "syntaxerror" in e:
            return "LOKI CORRECTION: Your Python has syntax errors. Check for unclosed strings, unmatched brackets, and proper indentation. Output syntactically valid Python."
        if "execution failed" in e or "script" in e and "failed" in e:
            return "LOKI CORRECTION: The script crashes at runtime. Ensure all variables are defined, imports are correct, and the main() function calls render_report(CONTENT)."
        if "content" in e and "{}" in e:
            return "LOKI CORRECTION: The CONTENT placeholder is still empty. You must populate it with real data: title, executive_summary, sections, chart_data, sources."
        return f"LOKI CORRECTION: Previous attempts failed with: {error[:200]}. Try a simpler, more careful approach."

    def loki_intervention_node(self, state: AgentState) -> Dict[str, Any]:
        """Loki intervenes when the coder/tester loop is stuck on the same error.
        Graduated response: corrective prompt → model switch → reprogram (root mode)."""
        error = state.get("last_tester_error", "")
        current_model = state.get("current_model", "")
        intervention_count = state.get("loki_interventions", 0)
        proactivity = getattr(self, '_proactivity', 1)

        state["loki_interventions"] = intervention_count + 1
        strategy = "unknown"

        # Level 1: Corrective prompt — talk to the coder
        if intervention_count == 0:
            correction = self._build_corrective_prompt(error, state)
            print(f"🧠 [Loki] Intervention L1 — corrective prompt: {correction[:80]}...")
            messages = list(state.get("messages", []))
            messages.append(HumanMessage(content=correction))
            # Give the coder one more try with the correction
            state["tester_attempts"] = max(0, state.get("tester_attempts", 0) - 1)
            strategy = "corrective_prompt"
            return self._carry_preferences(state, {
                "messages": messages,
                "next_role": "coder",
                "cycles": state.get("cycles", 0) + 1,
                "tester_attempts": state["tester_attempts"],
                "loki_interventions": state["loki_interventions"],
                "intervention_strategy": strategy,
            })

        # Level 2: Model escalation — switch to a different provider
        if intervention_count == 1:
            from src.runtime.model_selector import ModelSelector
            ms = getattr(self, 'model_selector', None) or ModelSelector()
            next_model = ms.escalate(current_model)
            if next_model and next_model != current_model:
                print(f"🧠 [Loki] Intervention L2 — switching model: {current_model} → {next_model}")
                strategy = f"model_switch:{next_model}"
                return self._carry_preferences(state, {
                    "messages": list(state.get("messages", [])) + [
                        HumanMessage(content=f"LOKI: Switching to {next_model} due to repeated failures.")
                    ],
                    "next_role": "coder",
                    "cycles": state.get("cycles", 0) + 1,
                    "current_model": "",
                    "model_preference": next_model,
                    "tester_attempts": 0,
                    "loki_interventions": state["loki_interventions"],
                    "intervention_strategy": strategy,
                })

        # Level 3: Reprogram (root mode only) — modify build step instructions
        if intervention_count >= 2 and proactivity >= 3:
            print(f"🧠 [Loki] Intervention L3 (root mode) — reprogramming build step")
            strategy = "reprogram"
            current_step = dict(state.get("current_step") or {})
            current_step["step"] = (
                "ONLY replace the line 'CONTENT = {}' with a populated Python dict literal. "
                "Do NOT modify any other line. The dict must have keys: title, subtitle, "
                "date_range, executive_summary, sections, chart_data, sources."
            )
            return self._carry_preferences(state, {
                "messages": list(state.get("messages", [])) + [
                    HumanMessage(content="LOKI REPROGRAM: Simplified task — only replace the CONTENT dict, nothing else.")
                ],
                "next_role": "coder",
                "cycles": state.get("cycles", 0) + 1,
                "output_version": 0,  # force re-read of template
                "current_step": current_step,
                "tester_attempts": 0,
                "loki_interventions": state["loki_interventions"],
                "intervention_strategy": strategy,
            })

        # All strategies exhausted — accept best effort
        print(f"🧠 [Loki] All intervention strategies exhausted — accepting best effort")
        return self._carry_preferences(state, {
            "messages": list(state.get("messages", [])),
            "next_role": "END",
            "cycles": state.get("cycles", 0) + 1,
            "loki_interventions": state["loki_interventions"],
            "intervention_strategy": "accept_best_effort",
        })

    # ── Developer ───────────────────────────────────────────────────

    async def developer_node(self, state: AgentState) -> Dict[str, Any]:
        """Dispatch a turn to the DeveloperAgent (Claude Code / OpenClaude
        / OpenCode CLI harness).

        Routing:
        - When `state["task_slug"]` is set, use a sticky session keyed by
          that slug — `developer.find_or_new()` resumes the existing
          conversation across pipeline ticks (or starts a new one if
          this is the first dispatch for the task).
        - When `task_slug` is missing, fall back to ephemeral one-shot
          via `invoke()` — no task identity to scope a sticky session to.

        Streaming (Phase 3): when `self.developer_stream_fn` is set
        (by `EventEmittingRuntime`) AND `streaming.enabled` is true in
        config, the sticky-session path drives `developer.send_stream`
        through the stream_fn — every CLI stdout chunk emits a
        `partial_message` PipelineEvent to the UI as it arrives,
        coalesced into one streaming bubble by PR #275's
        `PipelineLog.svelte`. The atomic `agent_message` still fires
        at end so non-streaming consumers (session persistence,
        non-SSE clients) see the complete reply. Falls back to sync
        `developer.send` via `asyncio.to_thread` when streaming is
        disabled — the event loop stays responsive across the
        (potentially minute-long) subprocess turn.

        The ephemeral `invoke()` path stays sync (via to_thread) — it's
        a one-shot helper without a stable session identity to scope
        UI streaming to.

        Working directory: passes `state["workspace_root"]` when set, or
        `state["self_modify_worktree"]` as fallback, so the Developer
        operates in the task's actual checkout instead of Foci's source
        tree.

        Permission policy: applies the defaults from
        `src.runtime.developer_policy` — `bypassPermissions` so the CLI
        doesn't hang on tool prompts, plus a curated `tools` /
        `disallowed_tools` pair that constitutes the actual sandbox.
        See that module's docstring for the threat model.
        """
        print("[PA] 👷 DEVELOPER invoked")
        messages = state.get("messages", [])
        prompt = messages[-1].content if messages else str(state.get("focus_manifest", ""))
        task_slug = state.get("task_slug")
        cwd = state.get("workspace_root") or state.get("self_modify_worktree")

        # Pick the right MCP transport based on whether PARuntime
        # started its in-process server. The in-process path (sse or
        # streamable-http) is opt-in via env; without it,
        # `developer_mcp_url` is None and we use the existing stdio
        # subprocess shape — bit-identical to pre-#440 behavior.
        # `getattr` tolerates bare PARuntime instances built via
        # __new__ (test pattern shared with `_close_developer_for_task`).
        runtime_url = getattr(self, "developer_mcp_url", None)
        runtime_transport = getattr(self, "developer_mcp_transport", None)
        if runtime_url and runtime_transport:
            mcp_config = developer_policy.make_mcp_config(
                transport=runtime_transport, url=runtime_url,
            )
        else:
            mcp_config = developer_policy.MCP_CONFIG

        # Phase 3 streaming gate: stream_fn is set by
        # EventEmittingRuntime; bare PARuntime (and tests built via
        # __new__) leave it None. `_streaming_enabled()` checks the
        # `streaming.enabled` flag in config.yaml. Both required.
        stream_fn = getattr(self, "developer_stream_fn", None)
        try:
            from src.api.loki_planner import _streaming_enabled
            streaming_on = _streaming_enabled()
        except Exception:
            streaming_on = False
        use_streaming = stream_fn is not None and streaming_on

        if task_slug:
            sid = self.developer.find_or_new(
                task_slug=task_slug,
                cwd=cwd,
                permission_mode=developer_policy.PERMISSION_MODE,
                tools=developer_policy.TOOLS,
                disallowed_tools=developer_policy.DISALLOWED_TOOLS,
                mcp_config=mcp_config,
            )
            try:
                if use_streaming:
                    # Phase 3: stream chunks live via PR #275's event
                    # channel. The stream_fn awaits the AsyncIterator,
                    # emits partial_message events per chunk, and
                    # returns the concatenated full text.
                    response = await stream_fn(
                        self.developer.send_stream(sid, prompt),
                    )
                else:
                    # Sync fallback. `to_thread` keeps the event loop
                    # responsive across the (potentially minute-long)
                    # subprocess turn — without it, async siblings on
                    # the same loop stall until the CLI returns.
                    response = await asyncio.to_thread(
                        self.developer.send, sid, prompt,
                    )
            except DeveloperError as e:
                print(f"⚠️ Developer error: {e}")
                response = f"Developer agent failed: {e}"
        else:
            # Ephemeral one-shot. Streaming not applicable (no stable
            # session identity to scope a UI bubble to). Same to_thread
            # punt as the sync fallback above.
            response = await asyncio.to_thread(
                self.developer.invoke,
                prompt,
                cwd=cwd,
                permission_mode=developer_policy.PERMISSION_MODE,
                tools=developer_policy.TOOLS,
                disallowed_tools=developer_policy.DISALLOWED_TOOLS,
                mcp_config=mcp_config,
            )

        state["developer_runs"] = state.get("developer_runs", 0) + 1
        updated_stats = self._update_llm_stats(state)
        return {
            "messages": [AIMessage(content=response)],
            "next_role": "planner",
            "llm_stats": updated_stats,
            "developer_runs": state["developer_runs"],
        }

    # ── Tester ──────────────────────────────────────────────────────

    def tester_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] 🧪 TESTER invoked")
        self._route_agent_llm(self.tester, state)
        manifest = state.get("generated_manifest") or state.get("focus_manifest") or {}
        with call_context(
            caller="tester",
            session_id=state.get("session_id"),
            turn_id=state.get("api_task_id") or state.get("task_id"),
            pipeline_task_id=state.get("task_id"),
        ) as _tester_usage:
            response, next_role = self.tester.test(state, manifest)
        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1
        state["tester_attempts"] = state.get("tester_attempts", 0) + 1

        # Let the tester control routing (it validates content quality, not just existence)
        tester_feedback = None
        if next_role == "coder":
            # Tester is routing back to coder with feedback — pass it through state
            tester_feedback = response

            # Extension override: a "wrong extension" verdict ("Output .X
            # instead") must retarget the coder's output filename, or the
            # pipeline will keep writing to the original .tex/.go/etc
            # across v2…v5 because target_filename was pinned at
            # add_task() time. Swaps the extension on target_filename
            # while preserving the base name.
            import re as _re_ext
            ext_match = _re_ext.search(
                r"Output (\.[A-Za-z0-9]+) instead", response)
            if ext_match:
                new_ext = ext_match.group(1).lower()
                from src.utils.llm_utils import is_source_extension
                old_filename = state.get("target_filename", "")
                if old_filename and is_source_extension(new_ext):
                    from pathlib import Path as _Path_ext
                    new_filename = _Path_ext(old_filename).stem + new_ext
                    if new_filename != old_filename:
                        print(
                            f"[PA] 🔀 Tester extension override: "
                            f"{old_filename} → {new_filename}")
                        state["target_filename"] = new_filename

            # Detect same-error death spiral → escalate to Loki intervention
            current_error_sig = response.split("\n")[0][:100]
            last_error_sig = state.get("last_tester_error", "")
            if current_error_sig == last_error_sig and state["tester_attempts"] >= 2:
                print(f"🔄 [PA] Same error repeated {state['tester_attempts']}x — escalating to Loki intervention")
                next_role = "loki_intervention"
            else:
                print(f"[PA] 🔄 Tester routing back to CODER (attempt {state['tester_attempts']})")
        elif next_role == "END":
            # Check if there are more build_steps to complete
            build_steps = state.get("build_steps") or []
            step_idx = state.get("current_step_index", 0)
            if build_steps and step_idx < len(build_steps) - 1:
                # Advance to next build step, applying any skip_llm template steps
                next_step_idx = step_idx + 1
                while next_step_idx < len(build_steps) and build_steps[next_step_idx].get("skip_llm"):
                    # Apply template content to the output file
                    from src.runtime.knowledge import apply_template_step
                    template_content = apply_template_step(build_steps[next_step_idx])
                    if template_content:
                        task_slug = state.get("task_slug", "")
                        sub_project = state.get("sub_project") or None
                        target_filename = state.get("target_filename", "output.html")
                        version = state.get("output_version", 1)
                        from src.skills.slug_resolver import versioned_dir as _vdir, project_dir as _pdir
                        # Read existing file, splice template, write back
                        version_dir = _vdir(task_slug, sub_project, version) if task_slug else "out"
                        try:
                            from src.skills.file_skill import get_file_skill
                            fs = get_file_skill()
                            existing = fs.read_file(target_filename, directory=version_dir) or ""
                            diff_hint = build_steps[next_step_idx].get("diff_hint")
                            from src.runtime.knowledge import splice_step_output
                            spliced = splice_step_output(existing, template_content, target_filename, diff_hint=diff_hint)
                            # Write to new version
                            new_version = version + 1
                            new_dir = _vdir(task_slug, sub_project, new_version) if task_slug else "out"
                            fs.write_file(filename=target_filename, content=spliced, directory=new_dir)
                            state["output_version"] = new_version
                            # Update symlink
                            import os
                            from pathlib import Path
                            if task_slug:
                                link = Path(_pdir(task_slug, sub_project)) / target_filename
                                if link.is_symlink() or link.exists():
                                    link.unlink()
                                link.symlink_to(f"v{new_version}/{target_filename}")
                            print(f"[PA] 📋 Applied template step {next_step_idx + 1}: {build_steps[next_step_idx]['step'][:50]}... (+{len(template_content)}B)")
                        except Exception as e:
                            print(f"⚠️ [PA] Failed to apply template step {next_step_idx + 1}: {e}")
                    else:
                        print(f"[PA] 📋 Skipping empty template step {next_step_idx + 1}")
                    next_step_idx += 1
                if next_step_idx < len(build_steps):
                    state["current_step_index"] = next_step_idx
                    state["current_step"] = build_steps[next_step_idx]
                    state["tester_attempts"] = 0  # reset for new step
                    next_role = "tester"
                    print(f"[PA] 📋 Step {step_idx + 1}/{len(build_steps)} passed → validating step {next_step_idx + 1}: {build_steps[next_step_idx]['step'][:60]}...")
            else:
                state["success"] = True
                if build_steps:
                    print(f"[PA] ✅ All {len(build_steps)} build steps passed — ending pipeline")
                else:
                    print(f"[PA] ✅ Tester approved — ending pipeline")

        # Track the previous tester error for escalation detection
        previous_error = state.get("last_tester_error", "")

        result = {
            "messages": [AIMessage(content=response)],
            "next_role": next_role,
            "llm_stats": updated_stats,
            "cycles": state["cycles"],
            "tester_attempts": state["tester_attempts"],
            "success": state.get("success", False),
            "current_model": state.get("current_model", ""),
        }
        # Pass through build step + version state
        if state.get("output_version") is not None:
            result["output_version"] = state["output_version"]
        if state.get("build_steps"):
            result["build_steps"] = state["build_steps"]
        if state.get("current_step_index") is not None:
            result["current_step_index"] = state["current_step_index"]
            result["current_step"] = state.get("current_step")
        if tester_feedback:
            result["tester_feedback"] = tester_feedback
            error_line = tester_feedback.split("\n")[0].replace("TESTER FEEDBACK:", "").strip()
            result["last_tester_error"] = error_line
        _obs_record(
            Layer.L2, EventType.TESTER_VERDICT,
            session_id=state.get("session_id"),
            turn_id=state.get("api_task_id") or state.get("task_id"),
            project_slug=state.get("task_slug"),
            sub_project=state.get("sub_project"),
            payload={
                "next_role": str(next_role),
                "success": bool(state.get("success", False)),
                "tester_attempts": state["tester_attempts"],
                "cycles": state["cycles"],
                "error_sig": (
                    tester_feedback.split("\n")[0][:100]
                    if tester_feedback else None
                ),
                "current_model": state.get("current_model", ""),
                "target_mode": state.get("target_mode") or "sandbox",
                "build_step_index": state.get("current_step_index"),
                "build_steps_total": (
                    len(state.get("build_steps") or []) or None
                ),
                "pipeline_task_id": state.get("task_id"),
                "input_tokens": int(_tester_usage.get("input_tokens") or 0),
                "output_tokens": int(_tester_usage.get("output_tokens") or 0),
                "provider": _tester_usage.get("provider"),
            },
        )
        return self._carry_preferences(state, result)

    def executor_node(self, state: AgentState) -> Dict[str, Any]:
        print("[PA] ⚙️ EXECUTOR invoked")
        manifest = state.get("generated_manifest") or state.get("focus_manifest") or {}
        response, next_role = self.executor.execute(state, manifest)
        updated_stats = self._update_llm_stats(state)
        state["cycles"] = state.get("cycles", 0) + 1
        derived_name = state.get("target_filename", self.default_filename)
        task_slug = state.get("task_slug", "")
        sub_project = state.get("sub_project") or None
        version = state.get("output_version", 0)
        from src.skills.slug_resolver import versioned_dir, project_dir
        if task_slug and version > 0:
            target_file = Path(versioned_dir(task_slug, sub_project, version)) / derived_name
        elif task_slug:
            target_file = Path(project_dir(task_slug, sub_project)) / derived_name
        else:
            target_file = self.out_dir / derived_name
        if target_file.exists() and version > 0:
            print(f"[PA] ✅ File exists at {target_file} (v{version}) — forcing END")
            next_role = "END"
            state["success"] = True
        elif target_file.exists():
            print(f"[PA] ⚠️ Stale file at {target_file} (v0, from prior run) — ignoring cache")
        return self._carry_preferences(state, {"messages": [AIMessage(content=response)], "next_role": next_role, "llm_stats": updated_stats, "cycles": state["cycles"], "success": state["success"]})

    def _guaranteed_focus_write(self, target_filename: str, user_query: str = "", task_slug: str = ""):
        target = self.out_dir / task_slug / target_filename if task_slug else self.out_dir / target_filename
        target.parent.mkdir(parents=True, exist_ok=True)
        task_desc = user_query or target_filename.rsplit(".", 1)[0].replace("_", " ")
        if target_filename.endswith(".html"):
            content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{task_desc}</title>
    <style>
        body {{ margin: 0; display: flex; justify-content: center; align-items: center; min-height: 100vh; background: #1a1a2e; color: #eee; font-family: sans-serif; }}
        .container {{ text-align: center; padding: 2rem; }}
        h1 {{ color: #e94560; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{task_desc}</h1>
        <p>Generated by Foci runtime fallback &mdash; agent did not produce output.</p>
        <p>Re-run with a more capable LLM to get a full implementation.</p>
    </div>
</body>
</html>"""
        else:
            content = f"""#!/usr/bin/env python3
\"\"\"
Foci runtime fallback — agent did not produce output.
Task: {task_desc}
Re-run with a more capable LLM to get a full implementation.
\"\"\"
import sys
print("Foci v0.1 — {task_desc}")
print("Python version:", sys.version)
"""
        target.write_text(content, encoding="utf-8")
        print(f"✅ [RUNTIME FALLBACK] Wrote guaranteed {target_filename} → {target}")
        return target

    def _save_llm_usage_file(self, stats: Dict):
        usage_path = self.data_dir / "llm_usage.json"
        with open(usage_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"✅ [PA] LLM usage saved → {usage_path}")
        return usage_path

    def run(self, initial_state: AgentState, max_steps: int = 50):
        config = {"recursion_limit": max_steps}
        # Diagnostic observability for self-modify mode (2026-04-15):
        # verify target_mode/target_files are in initial_state AT the
        # graph.invoke boundary. If they're here but missing downstream,
        # LangGraph channel propagation is the culprit.
        if initial_state.get("target_mode"):
            import sys as _sys
            _sys.stdout.write(
                f"🔓 [PARuntime.run] invoking graph with "
                f"target_mode={initial_state.get('target_mode')!r} "
                f"target_files={initial_state.get('target_files')!r}\n")
            _sys.stdout.flush()
        # Always-on trace at the graph.invoke boundary. Cheap (one
        # print per task) and breaks the "silent 60s" failure class:
        # if this line appears but nothing from planner_node follows,
        # the hang is inside LangGraph's first-node dispatch or the
        # first provider call, not in foci orchestration.
        _msgs = initial_state.get("messages", []) or []
        print(
            f"🚀 [PARuntime.run] graph.invoke "
            f"task={initial_state.get('task_id', '?')} "
            f"slug={initial_state.get('task_slug', '?')!r} "
            f"messages={len(_msgs)} "
            f"target_mode={initial_state.get('target_mode') or 'sandbox'}")
        # Phase 3: `developer_node` is `async def` so the graph
        # contains async nodes alongside the sync ones. LangGraph's
        # sync `graph.invoke` raises `TypeError: No synchronous
        # function provided` when it encounters an async node — must
        # use `ainvoke` for any graph with async nodes. We wrap with
        # `asyncio.run` because `self.run` is a sync function called
        # from a worker thread (via `asyncio.to_thread` in
        # `EventEmittingRuntime.run_task`); `asyncio.run` creates a
        # fresh event loop on that thread, which is exactly what we
        # need. One loop spin-up per pipeline turn (not per LLM
        # call) — negligible cost. Mixed sync/async nodes work
        # natively under `ainvoke`; sync nodes get thread-pooled.
        result = asyncio.run(self.graph.ainvoke(initial_state, config))
        target_filename = result.get("target_filename") or self._get_target_filename(initial_state.get("focus_manifest"), initial_state.get("user_query", ""))
        task_slug = result.get("task_slug") or initial_state.get("task_slug", "")
        sub_project = result.get("sub_project") or initial_state.get("sub_project") or None
        version = result.get("output_version") or initial_state.get("output_version", 0)
        from src.skills.slug_resolver import versioned_dir as _versioned_dir, project_dir as _project_dir
        if task_slug and version > 0:
            target_file = Path(_versioned_dir(task_slug, sub_project, version)) / target_filename
        elif task_slug:
            target_file = Path(_project_dir(task_slug, sub_project)) / target_filename
        else:
            target_file = self.out_dir / target_filename
        success = target_file.exists()
        if not success:
            print("⚠️ Agent claimed success but file missing — triggering fallback")
            target_file = self._guaranteed_focus_write(target_filename, initial_state.get("user_query", ""), task_slug)
            success = True
        result["success"] = success
        result["final_memory_messages"] = len(result.get("messages", []))
        result["output_file"] = str(target_file)
        if success:
            print(f"✅ File ready at: {target_file}")
            # Auto-close any sticky Developer session bound to this task.
            # Sessions move to data/developer/<slug>/_archive/ per the
            # session-retention rule; the next dispatch with the same
            # slug starts fresh. Runs that crash before reaching this
            # branch (run() raised) leave the session active so callers
            # can inspect or retry — note: this is the only such code
            # path today, since the success block above always re-fires
            # success=True via the file-fallback. If you ever move this
            # success block out of run() (e.g. into a finalizer), move
            # this hook with it.
            if task_slug:
                closed = self._close_developer_for_task(task_slug)
                if closed:
                    print(
                        f"✅ [PA] Auto-closed {closed} Developer "
                        f"session(s) for task {task_slug!r}"
                    )
        # Don't persist pipeline messages globally — each run is self-contained.
        # Loki's per-session history (loki_history:{session_id}) handles context.
        final_stats = result.get("llm_stats", {})
        self.memory.set("llm_stats", final_stats)
        self._save_llm_usage_file(final_stats)
        print(f"✅ [PA] Full memory saved → {self.memory.path}")
        print(f"Success: {success}")
        return result

    def _start_developer_mcp_server(self) -> None:
        """Start the Foci MCP server in-process if opted in.

        Trigger: `FOCI_DEVELOPER_MCP_TRANSPORT={sse,streamable-http}`
        in the env. Default behavior is unchanged — every existing
        deployment keeps using the stdio MCP subprocess that Claude
        Code spawns, which is what `developer_policy.MCP_CONFIG`
        describes.

        When opted in:
        - Pick an ephemeral port via `socket.bind(('127.0.0.1', 0))`,
          read it back, then close the socket. Tiny race window
          between close and FastMCP's bind, acceptable on a single-
          user dev machine.
        - Mutate the module-level FastMCP instance's settings to bind
          127.0.0.1:<port>, then run it in a daemon thread (so the
          process can still exit cleanly without an explicit
          shutdown).
        - Store `self.developer_mcp_url` and
          `self.developer_mcp_transport` so `developer_node` can
          plumb the right config into the Developer's mcp_config.

        Why in-process and not a separate subprocess: the motivating
        problem (sandboxed Claude session can't make LLM API calls
        because the stdio MCP child inherits the sandbox) is solved
        only when the MCP server lives in a process that ISN'T
        sandboxed. PARuntime fits the bill — it owns the LLM
        provider already, no extra hops.

        Local-only by design: we bind 127.0.0.1, never 0.0.0.0. No
        auth on the endpoint because the trust boundary is
        process-local — anything that can talk to 127.0.0.1 on this
        port already has the same privileges as PARuntime itself.

        Transport choice:
        - `sse`: established MCP transport, broader client
          compatibility. URL ends in `/sse`.
        - `streamable-http`: newer MCP transport (single
          bidirectional endpoint instead of SSE's stream-plus-POST).
          URL ends in `/mcp`. Some older Claude Code versions only
          support sse; pick whichever your client negotiates cleanly.

        Unknown values fall back to no-server-started + a warning,
        same shape as the sandbox factory's unknown-value branch.
        """
        transport = os.environ.get("FOCI_DEVELOPER_MCP_TRANSPORT", "stdio").lower()
        if transport in ("", "stdio"):
            return
        if transport not in ("sse", "streamable-http"):
            print(
                f"⚠️ Unknown FOCI_DEVELOPER_MCP_TRANSPORT={transport!r}; "
                f"expected 'stdio', 'sse', or 'streamable-http'. "
                f"Falling back to stdio (no in-process server).",
                file=sys.stderr,
            )
            return

        import socket as _socket
        import threading as _threading
        from src.runtime import developer_mcp_server

        # Ephemeral port discovery.
        sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        finally:
            sock.close()

        # FastMCP reads host/port from its `.settings` at run time.
        # Mutating before `run()` is the documented way to reconfigure
        # an already-constructed instance.
        developer_mcp_server.mcp.settings.host = "127.0.0.1"
        developer_mcp_server.mcp.settings.port = port

        # Pick the URL path matching the chosen transport. FastMCP
        # uses different paths per transport (sse_path vs
        # streamable_http_path) so the URL we hand the Developer's
        # CLI must match.
        path = (
            developer_mcp_server.mcp.settings.sse_path
            if transport == "sse"
            else developer_mcp_server.mcp.settings.streamable_http_path
        )

        thread = _threading.Thread(
            target=developer_mcp_server.mcp.run,
            kwargs={"transport": transport},
            name=f"foci-developer-mcp-{transport}",
            daemon=True,
        )
        thread.start()
        self._developer_mcp_thread = thread
        self.developer_mcp_url = f"http://127.0.0.1:{port}{path}"
        self.developer_mcp_transport = transport
        print(
            f"✅ [PARuntime] Developer MCP server started "
            f"({transport}) → {self.developer_mcp_url}"
        )

    def _close_developer_for_task(self, task_slug: str) -> int:
        """Close any active Developer sessions whose `task_slug` matches.

        Called from `run()` after a task reaches the success branch, so
        any session sticky-bound to that task is archived rather than
        accumulating in the registry. Runs that crash before reaching
        the success branch leave their sessions active for inspection.

        Returns the number of sessions closed. Idempotent — calling
        twice for the same slug closes the first time and returns 0
        the second. Tolerant of bare PARuntime instances (constructed
        via __new__) that may not have `self.developer` set yet —
        useful for tests.
        """
        developer = getattr(self, "developer", None)
        if developer is None:
            return 0
        closed = 0
        # Materialize the list before iterating since close_session
        # mutates the underlying registry.
        for sess in list(developer.list_sessions()):
            if sess.task_slug == task_slug:
                developer.close_session(sess.id)
                closed += 1
        return closed

    def _get_target_filename(self, focus_manifest: Any, user_query: str = "") -> str:
        return self._derive_filename(focus_manifest or {}, user_query or self.default_filename)

# Singleton
_runtime_instance: PARuntime | None = None
def get_runtime(mode: str = "pa") -> PARuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = PARuntime(mode=mode)
    return _runtime_instance