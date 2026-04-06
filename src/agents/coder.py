# src/agents/coder.py
"""
CoderAgent — dual-mode code generation (tool-calling + text extraction)
Loads prompt + config from sibling coder.yaml.
Supports iterative refinement via tester feedback.
"""
from src.types.agent_state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import re
import yaml
from pathlib import Path
from src.memory.simple_memory import SimpleMemory
from src.skills.file_skill import get_file_skill
from src.skills.git_skill import git_status, git_commit

# === Load config & prompt from sibling YAML ===
BOOTSTRAP_PATH = Path(__file__).parent / "coder.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    _BOOTSTRAP = yaml.safe_load(f)

CODER_SYSTEM_PROMPT = _BOOTSTRAP["system_prompt"]
TEXT_EXTRACTION_PROMPT = _BOOTSTRAP.get("text_extraction_prompt", "Write the complete code. Output ONLY code, no explanations.")


def create_coder_chain(llm: BaseLanguageModel, tools: list[BaseTool]) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])
    if tools:
        llm_with_tools = llm.bind_tools(tools)
    else:
        llm_with_tools = llm
    chain = prompt | llm_with_tools
    print(f"✅ Coder chain created (tools: {len(tools)})")
    return chain


def _extract_code(text: str) -> str | None:
    """Extract code from LLM response, stripping markdown fences."""
    if not text:
        return None
    # Try fenced code blocks
    blocks = re.findall(r"```\w*\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[0].strip()
    # No fences — strip any leading/trailing fence remnants
    cleaned = re.sub(r"^```\w*\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    return cleaned if cleaned else None


def _validate_content(content: str, filename: str, config: dict) -> tuple[bool, str]:
    """Validate generated content. Returns (is_valid, feedback_message)."""
    val_cfg = config.get("iteration", {}).get("validation", {})
    is_html = filename.endswith((".html", ".htm"))

    if not content or len(content.strip()) < 20:
        return False, "Generated content is empty or trivially short."

    if is_html:
        min_bytes = val_cfg.get("html_min_bytes", 200)
        if len(content) < min_bytes:
            return False, f"HTML file is too short ({len(content)} bytes, need {min_bytes}+). Include a complete implementation."
        if val_cfg.get("html_require_closing", True) and "</html>" not in content:
            return False, "HTML is truncated — missing </html> closing tag. Output the COMPLETE file."
        return True, ""

    # Python validation
    min_bytes = val_cfg.get("python_min_bytes", 100)
    if len(content) < min_bytes:
        return False, f"Python file is too short ({len(content)} bytes, need {min_bytes}+). Include a complete implementation."
    if val_cfg.get("python_require_parseable", True):
        try:
            import ast
            ast.parse(content)
        except SyntaxError as e:
            return False, f"Python syntax error: {e}. Fix the syntax and output the complete corrected file."
    return True, ""


class CoderAgent:
    """Dual-mode CoderAgent: tries tool-calling first (remote LLMs), falls back to
    text extraction (local models). Supports iterative refinement via tester feedback."""

    def __init__(self, llm=None, tools=None):
        self.llm = llm or get_llm()
        self.tools = tools or ALL_TOOLS
        self.memory = SimpleMemory()
        self.chain = create_coder_chain(self.llm, self.tools)
        self.file_skill = get_file_skill()
        self.config = _BOOTSTRAP
        self.max_attempts = self.config.get("iteration", {}).get("max_attempts", 5)
        print(f"✅ [CoderAgent] v{self.config['version']} (tools: {len(self.tools)}, max_iter: {self.max_attempts})")

    def _parse_task_context(self, messages: list) -> dict:
        """Extract target_filename, user_request, and tester_feedback from messages."""
        ctx = {"target_filename": "foci.py", "user_request": "", "tester_feedback": ""}
        for msg in reversed(messages):
            if not isinstance(msg, HumanMessage):
                continue
            if msg.content.startswith("Current git_status:"):
                continue
            if "Target filename:" in msg.content:
                match = re.search(r"Target filename:\s*([^\n]+)", msg.content)
                if match:
                    ctx["target_filename"] = match.group(1).strip()
            if "USER REQUEST:" in msg.content:
                ctx["user_request"] = msg.content.split("USER REQUEST:")[1].split("\n")[0].strip()
            if "Task:" in msg.content:
                task_match = re.search(r"Task:\s*(.+)", msg.content)
                if task_match and not ctx["user_request"]:
                    ctx["user_request"] = task_match.group(1).strip()
            if "TESTER FEEDBACK:" in msg.content:
                ctx["tester_feedback"] = msg.content.split("TESTER FEEDBACK:")[1].strip()
            if ctx["user_request"] or "Target filename:" in msg.content:
                break
        return ctx

    async def code(self, state: AgentState) -> dict:
        messages = list(state.get("messages", []))

        # Add git status context
        try:
            messages.append(HumanMessage(content=f"Current git_status:\n{git_status()}"))
        except Exception:
            messages.append(HumanMessage(content="Current git_status: unavailable"))

        ctx = self._parse_task_context(messages)
        target_filename = ctx["target_filename"]
        user_request = ctx["user_request"]
        tester_feedback = ctx["tester_feedback"]

        # === MODE 1: Tool-calling (remote LLMs with structured output) ===
        response = await self.chain.ainvoke({"messages": messages})
        tool_executed = False

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                args = tool_call["args"]
                tool = next((t for t in self.tools if getattr(t, "name", None) == tool_name), None)
                if tool:
                    try:
                        result = tool.invoke(args) if hasattr(tool, "invoke") else await tool.ainvoke(args)
                        messages.append(ToolMessage(
                            content=str(result),
                            tool_call_id=tool_call.get("id", tool_call.get("name", ""))
                        ))
                        if tool_name == "write_file":
                            tool_executed = True
                    except Exception:
                        pass
            if tool_executed:
                response = await self.chain.ainvoke({"messages": messages})
                final_content = getattr(response, "content", str(response))
                commit_result = git_commit(f"{self.config['commit_message_prefix']} {target_filename}")
                print(f"✅ [CoderAgent] Tool-calling mode wrote {target_filename}")
                return {
                    "messages": state.get("messages", []) + [AIMessage(content=f"Handoff to tester: wrote {target_filename} via tools.")],
                    "next": "tester"
                }

        # === MODE 2: Text extraction (local models / fallback) ===
        print(f"🔧 [CoderAgent] Text extraction mode for: {user_request[:60]}...")
        llm_response_text = getattr(response, "content", str(response))
        content = _extract_code(llm_response_text)

        # Validate the extraction
        if content:
            is_valid, feedback = _validate_content(content, target_filename, self.config)
            if not is_valid:
                print(f"⚠️ [CoderAgent] Initial response invalid: {feedback}")
                content = None

        # If first extraction failed, re-prompt with focused instruction
        if not content and user_request:
            print(f"🔧 [CoderAgent] Re-prompting with text extraction prompt...")
            feedback_context = ""
            if tester_feedback:
                feedback_context = f"\n\nPREVIOUS TESTER FEEDBACK (fix these issues):\n{tester_feedback}\n"
            prompt = (
                f"{TEXT_EXTRACTION_PROMPT}\n\n"
                f"Task: {user_request}\n"
                f"Target file: {target_filename}\n"
                f"{feedback_context}"
            )
            try:
                retry_response = self.llm.invoke(prompt)
                raw = retry_response.content.strip()
                content = _extract_code(raw)
                if content:
                    is_valid, feedback = _validate_content(content, target_filename, self.config)
                    if not is_valid:
                        print(f"⚠️ [CoderAgent] Re-prompt also invalid: {feedback}")
                        content = None
            except Exception as e:
                print(f"⚠️ [CoderAgent] Re-prompt failed: {e}")

        # Write whatever we have
        if content:
            try:
                output_path = self.file_skill.write_file(filename=target_filename, content=content, directory="out")
                git_commit(f"{self.config['commit_message_prefix']} {target_filename}")
                print(f"✅ [CoderAgent] Text extraction wrote {target_filename} → {output_path} ({len(content)} chars)")
                summary = f"Handoff to tester: wrote {target_filename} ({len(content)} chars) via text extraction."
            except Exception as e:
                print(f"❌ [CoderAgent] Write failed: {e}")
                summary = f"Handoff to tester: FAILED to write {target_filename}: {e}"
        else:
            summary = f"Handoff to tester: FAILED to generate valid code for {target_filename}. LLM did not produce usable output."
            print(f"❌ [CoderAgent] No valid content generated for {target_filename}")

        self.memory.add_message(AIMessage(content=summary))
        return {
            "messages": state.get("messages", []) + [AIMessage(content=summary)],
            "next": "tester"
        }


# Project-specific imports (kept for fallback)
try:
    from src.llm_provider import get_llm
    from src.tools import ALL_TOOLS
except ImportError:
    ALL_TOOLS = []
    def get_llm():
        raise RuntimeError("get_llm not available")
