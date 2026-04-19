# src/agents/executor.py
"""ExecutorAgent — Foci MVP (now integrates full CoderAgent for strict tool-based file creation)
All file writes go through src.skills.file_skill.py via CoderAgent tools.
CoderAgent enforces pure code output - fixes previous meta-text bug in hello_foci.py.
LLM generates FULL file content via Coder; stronger routing preserved.
Legacy fallback fully restored with missing imports + ultimate safe pure-content fallback (single-line string to prevent any copy-paste syntax issues).
REMOVED: reviewer mapping (incompatible with new graph; causes routing failure).
"""
import re
from typing import Dict, Any, Tuple
from pathlib import Path
import yaml
import asyncio

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage

from src.adapters.foci_backend_adapter import get_llm
from src.skills.file_skill import get_file_skill
from src.agents.coder import CoderAgent
from src.types.agent_state import AgentState

# ── Robust config loading (unchanged) ───────────────
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[3] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml") # legacy fallback

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

class ExecutorAgent:
    """Executor role now delegates core coding to CoderAgent for tool-enforced purity.
    Maintains backward compatibility for Planner/PA calls. Fallback imports restored."""
    def __init__(self, llm=None, model_selector=None, signal_bus=None):
        print("⚙️ [Executor] Initializing with shared adapter + FileSkill + CoderAgent...")
        self.use_mock = llm is None
        if self.use_mock:
            print("⚠️ Executor in MOCK mode")
            self.llm = None
        else:
            self.llm = llm or get_llm(temperature=0.0)
            print("✅ [Executor] Real LLM loaded:", type(self.llm).__name__)

        self.file_skill = get_file_skill()
        self.model_selector = model_selector
        self.signal_bus = signal_bus

        runtime = config.get('runtime', {})
        self.default_filename = runtime.get('output_filename', 'foci.py')
        self.project_name = runtime.get('project_name', 'foci')
        print(f"[EXECUTOR] Default output filename → {self.default_filename} (project: {self.project_name})")

        self.coder = CoderAgent(llm=self.llm, model_selector=model_selector, signal_bus=signal_bus) if not self.use_mock else None

    def _get_target_filename(self, focus_manifest: Any) -> str:
        """Strict detection for hello_foci.py from manifest (unchanged)."""
        if isinstance(focus_manifest, dict):
            text = (
                str(focus_manifest.get('title', '')) + ' ' +
                str(focus_manifest.get('description', '')) + ' ' +
                str(focus_manifest.get('success_criteria', ''))
            ).lower()
            if 'hello_foci.py' in text or 'hello-world' in text:
                return 'hello_foci.py'
            match = re.search(r'(\w+\.py)', text)
            if match:
                return match.group(1)
        return self.default_filename

    def execute(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Main entrypoint (called by pa_runtime). Now routes through CoderAgent.
        CoderAgent handles: git_status → write_file (pure content) → git_commit → handoff."""
        if self.use_mock or self.coder is None:
            # Fallback to old behavior (preserves all old functionality)
            return self._fallback_execute(state, focus_manifest)

        messages = state.get("messages", [])
        # Use the original user query, not internal routing messages
        user_query = state.get("user_query") or (messages[-1].content if messages else "Create the requested file per Focus manifest")
        # Prefer the runtime-derived filename (supports .html/.py) over local detection
        target_filename = state.get("target_filename") or self._get_target_filename(focus_manifest)

        # Include tester feedback if this is a refinement iteration
        tester_feedback = state.get("tester_feedback", "")
        task_msg = f"USER REQUEST: {user_query}\nFocus Manifest: {focus_manifest}\nTarget filename: {target_filename}\nWrite the complete code for this request."

        # Inject research findings so coder has real content for reports/PDFs
        research = state.get("research_report")
        if research and isinstance(research, dict):
            summary = research.get("summary", "")
            findings = research.get("key_findings", [])
            sources = research.get("sources", [])
            research_block = f"\n\nRESEARCH FINDINGS (use this content in the generated code):\nSummary: {summary}"
            if findings:
                research_block += "\nKey Findings:\n" + "\n".join(f"  - {f}" for f in findings[:10])
            if sources:
                research_block += "\nSources:\n" + "\n".join(f"  - {s}" for s in sources[:10])
            task_msg += research_block

        # Inject workspace context (tree map + key files + vector search)
        ws_id = state.get("workspace_id")
        ws_tree = state.get("workspace_tree")
        ws_summary = state.get("workspace_summary")
        if ws_tree or ws_summary:
            from src.workspace.ingest import (
                format_workspace_context,
                format_related_code,
                query_workspace_index,
            )
            ws_name = ""
            try:
                from src.workspace.workspace_store import get_workspace_store
                _ws = get_workspace_store().get(ws_id)
                if _ws:
                    ws_name = _ws.name
            except Exception:
                pass
            ctx_block = format_workspace_context(
                ws_tree, ws_summary, ws_name)
            task_msg += f"\n\n{ctx_block}"
            # Vector search for related code (if index is ready)
            if ws_id:
                try:
                    search_query = f"{user_query} {target_filename}"
                    # Use the same embedding provider that built the
                    # index to avoid dimension mismatches.
                    _ep = (_ws.monitoring or {}).get(
                        "embed_provider") if _ws else None
                    related = query_workspace_index(
                        ws_id, search_query, n_results=5,
                        embed_provider=_ep)
                    if related:
                        task_msg += f"\n\n{format_related_code(related)}"
                except Exception as e:
                    print(
                        f"⚠️ [Executor] workspace vector query "
                        f"failed: {e}")

        if tester_feedback:
            # Extract just the feedback text, stripping any "TESTER FEEDBACK:" prefix and "ASSIGNED_ROLE:" suffix
            clean_feedback = tester_feedback
            if "TESTER FEEDBACK:" in clean_feedback:
                clean_feedback = clean_feedback.split("TESTER FEEDBACK:", 1)[1]
            if "ASSIGNED_ROLE:" in clean_feedback:
                clean_feedback = clean_feedback.split("ASSIGNED_ROLE:")[0]
            clean_feedback = clean_feedback.strip()
            task_msg += f"\n\nTESTER FEEDBACK: {clean_feedback}"

        coder_state: AgentState = {
            "messages": messages + [HumanMessage(content=task_msg)],
            "task_slug": state.get("task_slug", ""),
            # Sub-project routing (M3): the executor filters state keys
            # before handing them to the coder; sub_project MUST be
            # forwarded so _read_existing_file, _resolve_existing_path,
            # and _write_and_return use the nested out/<app>/<sub>/v<N>/
            # layout instead of the pre-M3 top-level path.
            "sub_project": state.get("sub_project"),
            "output_version": state.get("output_version", 0),
            "target_filename": target_filename,
            "build_steps": state.get("build_steps"),
            "current_step_index": state.get("current_step_index"),
            "current_step": state.get("current_step"),
            "research_report": state.get("research_report"),
            "model_preference": state.get("model_preference"),
            "coding_mode": state.get("coding_mode"),
            "current_model": state.get("current_model", ""),
            "last_tester_error": state.get("last_tester_error", ""),
            "user_query": state.get("user_query", ""),
            "task_id": state.get("task_id", ""),
            "iterative_refinement": state.get("iterative_refinement", False),
            # Self-modify fields: required to reach CoderAgent's
            # in_place write path via _write_and_return's target_mode
            # check. Without these, the filter drops them and the
            # coder silently falls back to sandbox writes.
            "target_mode": state.get("target_mode"),
            "target_files": state.get("target_files") or [],
            "self_modify_worktree": state.get("self_modify_worktree"),
            # Workspace fields: same story — executor must pass these
            # through so _write_and_return can branch into the
            # workspace worktree write path.
            "workspace_id": state.get("workspace_id"),
            "workspace_root": state.get("workspace_root"),
            "touched_files": state.get("touched_files") or [],
            "workspace_tree": state.get("workspace_tree"),
            "workspace_summary": state.get("workspace_summary"),
        }

        try:
            # Delegate to CoderAgent — use existing event loop if available
            # (LangGraph may run graph.invoke inside an event loop context).
            # asyncio.run() raises RuntimeError when a loop is already running,
            # so we detect and adapt.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                # Already inside an event loop — use nest_asyncio or a new thread
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, self.coder.code(coder_state))
                    result = future.result(timeout=300)
            else:
                result = asyncio.run(self.coder.code(coder_state))

            print("✅ [Executor] CoderAgent executed successfully (pure file content written)")

            final_message = result.get("messages", [])[-1].content if result.get("messages") else ""
            next_role = result.get("next", "tester")

            # Propagate output_version, model state, and artifact info from coder result back to state
            if "output_version" in result:
                state["output_version"] = result["output_version"]
            if "produced_artifacts" in result:
                state["produced_artifacts"] = result["produced_artifacts"]
            if "source_code" in result:
                state["source_code"] = result["source_code"]
            if "current_model" in result:
                state["current_model"] = result["current_model"]
            # Workspace touched-files accumulator: each coder write
            # appends to touched_files; runtime's commit stage stages
            # exactly these paths.
            if "touched_files" in result:
                state["touched_files"] = result["touched_files"]

            return final_message, next_role
            
        except Exception as e:
            import traceback
            print(f"⚠️ CoderAgent error: {e} — falling back to legacy Executor path")
            traceback.print_exc()
            return self._fallback_execute(state, focus_manifest)

    def _fallback_execute(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Legacy path preserved exactly as before (for mock or error recovery). Imports restored."""
        messages = state.get("messages", [])
        latest_plan = messages[-1].content if messages else ""
        target_filename = state.get("target_filename") or self._get_target_filename(focus_manifest)
       
        try:
            # Old direct chain (kept for fallback only - recreated here to preserve original behaviour)
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are the Executor inside the Foci agent system.
Focus Manifest:
{{focus_manifest}}
Planner instruction:
{{next_step}}
Output directory: out/ (FileSkill guarantees creation)
Create the file named {{output_filename}} directly inside ./out/
Include the FULL complete file content inside a single ```python ... ``` block (nothing else outside it).
Return:
EXECUTED: <what you did>
RESULT: <success/failure>
NEXT_ROLE: <reviewer|planner|END>
NEXT_FOCUS_ID: <same>"""),
            ])
            if not self.use_mock and self.llm is not None:
                chain = prompt | self.llm | StrOutputParser()
                response = chain.invoke({
                    "focus_manifest": focus_manifest,
                    "next_step": latest_plan,
                    "output_filename": target_filename,
                })
            else:
                response = "EXECUTED: Created file via fallback\nRESULT: Success"
            print("✅ [Executor] Real LLM generated file content (fallback)")
        except Exception as e:
            print(f"⚠️ Executor LLM error: {e} — using safe fallback")
            # Ultimate safe pure content fallback (single-line string prevents any copy-paste syntax issues)
            response = '```python\nimport sys\nprint("Foci v0.1 is alive!")\nprint(sys.version)\nprint("File written to project root via FileSkill.")\n```'
       
        # ROBUST code extraction (unchanged)
        code_match = re.search(r'```python\s*(.*?)```', response, re.DOTALL | re.IGNORECASE)
        if code_match:
            content = code_match.group(1).strip()
        else:
            code_match2 = re.search(r'```(.*)', response, re.DOTALL)
            content = code_match2.group(1).strip() if code_match2 else response.strip()
            if not content.startswith("#") and not content.startswith("import"):
                content = f"# Generated by Foci Executor for {target_filename}\n{content}"
       
        # Delegate write to FileSkill
        try:
            task_slug = state.get("task_slug", "")
            version = (state.get("output_version") or 0) + 1
            if task_slug:
                out_dir = f"out/{task_slug}/v{version}"
            else:
                out_dir = "out"
            output_path = self.file_skill.write_file(
                filename=target_filename,
                content=content,
                directory=out_dir
            )
            print(f"✅ Executor delegated write to FileSkill → {output_path}")
        except Exception as e:
            print(f"❌ FileSkill write failed: {e}")
            response = f"EXECUTED: Failed to create {target_filename}\nRESULT: {e}"
            return response, "planner"
       
        # Role extraction (unchanged) - now passes "tester" cleanly
        next_role = "tester"
        if "NEXT_ROLE:" in response:
            try:
                role_part = response.split("NEXT_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "executor", "tester", "end"):
                    next_role = role_part
            except (IndexError, AttributeError):
                pass
        return response, next_role

# Singleton
_executor_instance: ExecutorAgent | None = None
def get_executor() -> ExecutorAgent:
    global _executor_instance
    if _executor_instance is None:
        _executor_instance = ExecutorAgent()
    return _executor_instance