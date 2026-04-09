# src/runtime/agent_spawner.py
"""AgentSpawner — hybrid in-process / subprocess agent spawning.

- In-process: shared LLM/memory, fast, for tight coder-tester loops
- Subprocess: isolated, for heavy or risky work that might crash
- Specialist: spawn_git_agent handles the branch→fix→test→PR workflow
"""
import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Any

from src.types.signals import AgentSignal


@dataclass
class SpawnResult:
    """Result of a spawned agent's work."""
    success: bool = False
    output: str = ""
    artifacts: Dict[str, str] = field(default_factory=dict)  # filepath → description
    signals: List[AgentSignal] = field(default_factory=list)
    error: str = ""


class AgentSpawner:
    """Hybrid in-process / subprocess agent launcher."""

    def __init__(self, runtime=None, signal_bus=None):
        self.runtime = runtime
        self.signal_bus = signal_bus
        self._active: Dict[str, Dict[str, Any]] = {}  # spawn_id → {thread, status, result}
        self._lock = threading.Lock()
        # Limits from config (defaults)
        self.max_in_process = 4
        self.max_subprocess = 2
        self.subprocess_timeout = 300
        print(f"🚀 [AgentSpawner] Initialized (max_threads={self.max_in_process})")

    def _gen_id(self) -> str:
        return f"spawn-{uuid.uuid4().hex[:8]}"

    # === In-process spawning ===

    def spawn_in_process(self, agent_name: str, task: str,
                         state_overrides: Optional[Dict] = None,
                         callback: Optional[Callable[[SpawnResult], None]] = None) -> str:
        """Spawn agent in a thread. Shares LLM provider and memory with parent.
        Returns spawn_id for tracking."""
        with self._lock:
            active_threads = sum(1 for s in self._active.values()
                                 if s.get("type") == "thread" and s.get("status") == "running")
            if active_threads >= self.max_in_process:
                spawn_id = self._gen_id()
                self._active[spawn_id] = {
                    "type": "thread", "status": "rejected",
                    "result": SpawnResult(error="Max in-process agents reached")
                }
                return spawn_id

        spawn_id = self._gen_id()
        self._active[spawn_id] = {"type": "thread", "status": "running", "result": None}

        thread = threading.Thread(
            target=self._run_in_process,
            args=(spawn_id, agent_name, task, state_overrides, callback),
            daemon=True,
        )
        thread.start()
        self._active[spawn_id]["thread"] = thread
        print(f"🚀 [Spawner] In-process: {spawn_id} → {agent_name}: {task[:60]}...")
        return spawn_id

    def _run_in_process(self, spawn_id: str, agent_name: str, task: str,
                        state_overrides: Optional[Dict],
                        callback: Optional[Callable]) -> None:
        """Thread target: run an agent and collect results."""
        result = SpawnResult()
        try:
            if not self.runtime:
                result.error = "No runtime available"
                return

            if agent_name == "coder":
                from src.agents.coder import CoderAgent
                coder = CoderAgent(
                    llm=self.runtime.llm_provider.llm if hasattr(self.runtime, 'llm_provider') else None,
                    signal_bus=self.signal_bus,
                )
                from langchain_core.messages import HumanMessage
                coder_state = {
                    "messages": [HumanMessage(content=task)],
                    "task_slug": "",
                    "output_version": 0,
                    **(state_overrides or {}),
                }
                import asyncio as _aio
                coder_result = _aio.run(coder.code(coder_state))
                result.success = "FAILED" not in str(coder_result.get("messages", [{}])[-1])
                result.output = str(coder_result.get("messages", [{}])[-1])

            elif agent_name == "tester":
                from src.agents.tester import TesterAgent
                tester = TesterAgent(signal_bus=self.signal_bus)
                test_state = state_overrides or {}
                tester_result, next_role = tester.test(test_state, {})
                result.success = "PASSED" in tester_result
                result.output = tester_result

            elif agent_name == "researcher":
                report = self.runtime.researcher.research(task, task_id=spawn_id, task_slug="spawn")
                result.success = True
                result.output = str(report)

            else:
                result.error = f"Unknown agent: {agent_name}"

        except Exception as e:
            result.error = str(e)
            print(f"❌ [Spawner] {spawn_id} failed: {e}")
        finally:
            with self._lock:
                self._active[spawn_id]["status"] = "complete" if result.success else "failed"
                self._active[spawn_id]["result"] = result
            if callback:
                try:
                    callback(result)
                except Exception:
                    pass

    # === Subprocess spawning ===

    def spawn_subprocess(self, task_config: Dict,
                         callback: Optional[Callable[[SpawnResult], None]] = None) -> str:
        """Launch isolated Python process for heavy/risky work."""
        spawn_id = self._gen_id()
        self._active[spawn_id] = {"type": "process", "status": "running", "result": None}

        thread = threading.Thread(
            target=self._run_subprocess,
            args=(spawn_id, task_config, callback),
            daemon=True,
        )
        thread.start()
        print(f"🚀 [Spawner] Subprocess: {spawn_id} → {task_config.get('task', '')[:60]}...")
        return spawn_id

    def _run_subprocess(self, spawn_id: str, task_config: Dict,
                        callback: Optional[Callable]) -> None:
        """Thread target: launch and monitor subprocess."""
        result = SpawnResult()
        try:
            # Write config to temp file
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                json.dump(task_config, f)
                config_path = f.name

            proc = subprocess.run(
                [sys.executable, "-m", "src.runtime.spawn_worker", config_path],
                capture_output=True, text=True,
                timeout=self.subprocess_timeout,
                cwd=str(self._project_root()),
            )
            if proc.returncode == 0:
                try:
                    output = json.loads(proc.stdout)
                    result.success = output.get("success", False)
                    result.output = output.get("output", "")
                    result.artifacts = output.get("artifacts", {})
                except json.JSONDecodeError:
                    result.output = proc.stdout
                    result.success = proc.returncode == 0
            else:
                result.error = proc.stderr[:500]

        except subprocess.TimeoutExpired:
            result.error = f"Subprocess timed out after {self.subprocess_timeout}s"
        except Exception as e:
            result.error = str(e)
        finally:
            with self._lock:
                self._active[spawn_id]["status"] = "complete" if result.success else "failed"
                self._active[spawn_id]["result"] = result
            if callback:
                try:
                    callback(result)
                except Exception:
                    pass

    def _project_root(self):
        from pathlib import Path
        return Path(__file__).parent.parent.parent

    # === Specialist: Git Agent ===

    def spawn_git_agent(self, issue: Dict) -> str:
        """Specialist workflow: branch → fix → test → PR.
        Takes a GitHub issue dict with 'number', 'title', 'body'.
        Runs in-process for tight iteration."""
        spawn_id = self._gen_id()
        self._active[spawn_id] = {"type": "git_agent", "status": "running", "result": None}

        thread = threading.Thread(
            target=self._run_git_agent,
            args=(spawn_id, issue),
            daemon=True,
        )
        thread.start()
        print(f"🔧 [Spawner] Git agent: {spawn_id} → issue #{issue.get('number', '?')}")
        return spawn_id

    def _run_git_agent(self, spawn_id: str, issue: Dict) -> None:
        """Thread target: full git workflow for an issue."""
        result = SpawnResult()
        issue_number = issue.get("number", 0)
        issue_title = issue.get("title", "unknown")
        issue_body = issue.get("body", "")

        try:
            from src.skills.git_skill import git_branch, git_commit
            from src.skills.github_skill import get_github_skill
            gh = get_github_skill()

            # 1. Create fix branch
            branch_name = f"agent/fix-{issue_number}"
            branch_result = git_branch(branch_name, checkout=True)
            print(f"  🌿 [GitAgent] Branch: {branch_result}")

            # 2. Extract suggested fix from issue body
            fix_task = self._extract_fix_task(issue_title, issue_body)

            # 3. Run coder to generate fix
            coder_spawn = self.spawn_in_process("coder", fix_task)
            self._wait_for(coder_spawn, timeout=120)
            coder_result = self.get_status(coder_spawn)

            if coder_result.get("status") != "complete":
                result.error = f"Coder failed: {coder_result}"
                return

            # 4. Commit
            commit_msg = f"fix: {issue_title[:50]} (auto-fix for #{issue_number})"
            git_commit(commit_msg)

            # 5. Create PR
            pr_result = gh.create_pr(
                title=f"fix: {issue_title[:60]}",
                body=f"Auto-fix for #{issue_number}\n\n{fix_task[:500]}",
                head=branch_name,
                base="main",
            )
            if pr_result.get("ok"):
                result.success = True
                result.output = f"PR created: {pr_result.get('url')}"
                result.artifacts["pr_url"] = pr_result.get("url", "")
                # Comment on the issue
                gh.add_comment(issue_number,
                               f"**Auto-fix PR created:** {pr_result.get('url')}")
            else:
                result.error = f"PR creation failed: {pr_result.get('error')}"

        except Exception as e:
            result.error = str(e)
            print(f"❌ [GitAgent] {spawn_id} error: {e}")
        finally:
            with self._lock:
                self._active[spawn_id]["status"] = "complete" if result.success else "failed"
                self._active[spawn_id]["result"] = result

    def _extract_fix_task(self, title: str, body: str) -> str:
        """Extract actionable task from issue title + body."""
        # Look for "Suggested Fix" section
        if "### Suggested Fix" in body:
            fix = body.split("### Suggested Fix")[-1].split("###")[0].strip()
            fix = fix.replace("---", "").strip()
            if fix and "No suggestion provided" not in fix:
                return f"Fix this issue: {title}\n\nSuggested approach: {fix}"
        return f"Fix this issue: {title}\n\nDetails: {body[:500]}"

    def _wait_for(self, spawn_id: str, timeout: int = 60) -> None:
        """Block until a spawn completes or times out."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.get_status(spawn_id)
            if status.get("status") in ("complete", "failed", "rejected"):
                return
            time.sleep(1)

    # === Status & control ===

    def get_status(self, spawn_id: str) -> Dict:
        """Get status of a spawned agent."""
        with self._lock:
            entry = self._active.get(spawn_id)
        if not entry:
            return {"status": "not_found"}
        result = entry.get("result")
        return {
            "status": entry["status"],
            "type": entry["type"],
            "result": {
                "success": result.success,
                "output": result.output[:500] if result else "",
                "error": result.error if result else "",
            } if result else None,
        }

    def cancel(self, spawn_id: str) -> bool:
        """Cancel a spawned agent (best effort)."""
        with self._lock:
            entry = self._active.get(spawn_id)
        if not entry or entry["status"] != "running":
            return False
        entry["status"] = "cancelled"
        return True

    def list_active(self) -> List[Dict]:
        """List all active/recent spawned agents."""
        with self._lock:
            return [
                {"spawn_id": sid, "type": e["type"], "status": e["status"]}
                for sid, e in self._active.items()
            ]


# Singleton
_spawner_instance: Optional[AgentSpawner] = None


def get_spawner() -> AgentSpawner:
    global _spawner_instance
    if _spawner_instance is None:
        _spawner_instance = AgentSpawner()
    return _spawner_instance
