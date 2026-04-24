# src/agents/coder.py
"""
CoderAgent — tri-mode incremental code generation:
  1. Tool-calling (remote LLMs with structured output)
  2. Text extraction — full-file regeneration (large local/cloud models)
  3. Diff-based — snippet-only output, spliced programmatically (small local models)

Loads prompt + config from sibling coder.yaml.
Builds files incrementally: reads existing output, extends/fixes based on tester feedback.
"""
import asyncio
from src.types.agent_state import AgentState
from src.utils.fallback_llm import _is_rate_limit_error
from src.utils.llm_utils import safe_invoke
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
from src.skills.git_skill import git_commit
from src.runtime.knowledge import get_coder_rules, get_model_hint, splice_step_output

# === Load config & prompt from sibling YAML ===
BOOTSTRAP_PATH = Path(__file__).parent / "coder.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    _BOOTSTRAP = yaml.safe_load(f)


def _resolve_system_prompt(raw: str, cfg: dict) -> str:
    """Apply the deferred-skill-schema transform (focus_012 increment 1)
    and append promoted invariants (M2 of self_improvement_loop.md).

    Default behaviour (`skills.eager_load=true`) returns the prompt with
    promoted invariants appended. With `skills.eager_load=false` the
    verbose "MCP LAYER" boilerplate is stripped and replaced with the
    compact skill registry index — agents fetch full skill schemas on
    demand via `SkillRegistry.schema_text(names=[...])`.
    """
    skills_cfg = (cfg.get("skills") or {})
    if skills_cfg.get("eager_load", True):
        return _append_promoted_invariants(raw)
    stripped = re.sub(
        r"\n\s*MCP LAYER:.*?(?=\n\s*CRITICAL)",
        "\n",
        raw,
        flags=re.DOTALL,
    )
    try:
        from src.skills.registry import get_skill_registry
        index = get_skill_registry().index_text()
    except Exception:  # noqa: BLE001 — deferred loading must never break boot
        index = ""
    if index:
        stripped = stripped.rstrip() + "\n\n" + index + "\n"
    return _append_promoted_invariants(stripped)


_PROMOTIONS_PATH = Path(__file__).parent / "coder_promotions.yaml"


def _append_promoted_invariants(prompt: str) -> str:
    """Append the M2 promoted-invariants block when coder_promotions.yaml
    has entries. Returns the prompt unchanged when the file is missing,
    empty, or unreadable — promotion must never break boot.
    """
    try:
        if not _PROMOTIONS_PATH.exists():
            return prompt
        with open(_PROMOTIONS_PATH, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        invariants = data.get("invariants") or []
        if not invariants:
            return prompt
        from src.learner.promotions import render_invariants_block
        block = render_invariants_block(invariants)
    except Exception:  # noqa: BLE001
        return prompt
    if not block:
        return prompt
    return prompt.rstrip() + "\n\n" + block + "\n"


CODER_SYSTEM_PROMPT = _resolve_system_prompt(_BOOTSTRAP["system_prompt"], _BOOTSTRAP)
TEXT_EXTRACTION_PROMPT = _BOOTSTRAP.get("text_extraction_prompt", "Write the complete code. Output ONLY code, no explanations.")
INCREMENTAL_PROMPT = _BOOTSTRAP.get("incremental_prompt", "")
# Lisp target-language variant (experimental, optional). Non-empty only
# when coder.yaml defines lisp_prompt. Prepended to initial and
# incremental prompts when AgentState.language == "lisp". Empty string
# when absent — language-unspecified tasks are unaffected.
LISP_PROMPT = _BOOTSTRAP.get("lisp_prompt", "")


def _language_guidance(language: str | None) -> str:
    """Return the target-language prompt block for `language`, or "".

    Currently only "lisp" has a registered variant; any other value
    returns "" and the coder falls back to the default language
    detection (by target_filename extension) that's lived in
    text_extraction_prompt / incremental_prompt for years.

    Keeping this as a single switch — rather than a per-language
    registry — is deliberate: Lisp is an experiment ("can we
    outperform the legacy pipeline?"); if it earns its place, later
    languages get added here one at a time rather than up-front.
    """
    if not language:
        return ""
    if language.lower() == "lisp":
        return LISP_PROMPT
    return ""


def create_coder_chain(llm: BaseLanguageModel, tools: list[BaseTool]) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])
    if tools:
        llm_with_tools = llm.bind_tools(tools)
    else:
        llm_with_tools = llm
    return prompt | llm_with_tools


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)


def _sanitize_cjk(text: str) -> str:
    """Remove non-ASCII characters that deepseek-v3 sometimes emits in code.
    Handles fullwidth ASCII variants (U+FF01..U+FF5E → ASCII) and strips
    CJK ideographs/emoji everywhere — including inside string literals, since
    in generated code these are always LLM spam, never intentional content.
    Also cleans up orphaned hyphens left after CJK removal."""
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        result = []
        for ch in line:
            cp = ord(ch)
            if 0xFF01 <= cp <= 0xFF5E:
                result.append(chr(cp - 0xFEE0))  # fullwidth → ASCII
            elif cp > 0x7F:
                pass  # strip CJK/emoji everywhere
            else:
                result.append(ch)
        cleaned.append(''.join(result))
    # Clean up orphaned hyphens left after CJK stripping:
    # e.g. "rotateToＭove" → "rotateTo---Move" → "rotateToMove"
    # Collapse runs of 2+ hyphens between word chars into nothing.
    out = '\n'.join(cleaned)
    out = re.sub(r'(?<=\w)-{2,}(?=\w)', '', out)
    # Also collapse 2+ hyphens at start/end of string literals: '---z' → 'z'
    out = re.sub(r"(?<=['\"])-{2,}", '', out)
    out = re.sub(r"-{2,}(?=['\"])", '', out)
    return out


def _sanitize_latex(text: str) -> str:
    """Fix common LaTeX issues that crash pdflatex.
    - Escape unescaped % (comment char) inside text lines
    - Escape unescaped & outside tabular environments
    - Escape unescaped # in text
    Only touches lines that aren't LaTeX commands/comments."""
    lines = text.split("\n")
    result = []
    # Environments where & is a column separator — don't escape it there
    tabular_envs = ("\\begin{tabular", "\\end{tabular",
                     "\\begin{align", "\\end{align",
                     "\\begin{array", "\\end{array",
                     "\\begin{eqnarray", "\\end{eqnarray")
    in_tabular = False
    for line in lines:
        stripped = line.lstrip()
        # Track tabular-like environments for & escaping
        if any(env in line for env in tabular_envs):
            if "\\begin{" in line:
                in_tabular = True
            if "\\end{" in line:
                in_tabular = False
        # Skip comment lines and \url{} lines (% in URLs is handled by hyperref)
        if stripped.startswith("%") or "\\url{" in line or "\\href{" in line:
            result.append(line)
            continue
        # Escape unescaped %
        if "%" in line:
            line = re.sub(r'(?<!\\)%', r'\\%', line)
        # Escape unescaped & (but not inside tabular/align environments)
        if "&" in line and not in_tabular:
            line = re.sub(r'(?<!\\)&', r'\\&', line)
        # Escape unescaped #
        if "#" in line:
            line = re.sub(r'(?<!\\)#', r'\\#', line)
        result.append(line)
    return "\n".join(result)


def _unwrap_python_html(text: str) -> str | None:
    """Detect Python-that-writes-HTML and extract the raw HTML content.

    Small models sometimes wrap HTML in print()/f-strings instead of
    outputting it directly.  This recovers the HTML from patterns like:
      print('''<!DOCTYPE html>...''')
      html = \"\"\"<!DOCTYPE html>...\"\"\"
    """
    # Match print(...) or variable = ... wrapping a triple-quoted HTML string
    m = re.search(
        r'(?:print\s*\(\s*|=\s*)(?:f\s*)?'          # print( or var = [f]
        r"(?:\"{3}|'{3})"                              # opening triple quote
        r'(<!DOCTYPE\s+html\b.*?)'                    # captured HTML content
        r"(?:\"{3}|'{3})",                             # closing triple quote
        text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    # Also catch bare HTML buried inside Python boilerplate
    m2 = re.search(r'(<!DOCTYPE\s+html\b.*</html>)', text, re.DOTALL | re.IGNORECASE)
    if m2 and re.search(r'^(?:import |from |def |print\()', text.strip()):
        return m2.group(1).strip()
    return None


# Markers of a fabricated "tool call" narration block. Small models sometimes
# invent these in prose and the whole block leaks into the written file.
_NARRATION_MARKERS = (
    "ADMIN_NOTE:",
    "BEGINNING_FILE_WRITE:",
    "BEGINNING_FILE_READ:",
    "FILE_CONTENT:",
    "END_WRITE",
    "END_READ",
    "BEGINNING_GIT_COMMIT",
    "BEGINNING_GIT_STATUS",
)
_NARRATION_TERMINATOR_RE = re.compile(
    r"\n\s*(?:END_WRITE|END_READ|END_COMMIT|END_STATUS|"
    r"BEGINNING_GIT_COMMIT|BEGINNING_GIT_STATUS|"
    r"BEGINNING_FILE_READ|BEGINNING_FILE_WRITE)\b"
)
_NARRATION_BODY_START_RES = (
    re.compile(r"<!DOCTYPE\s+html\b", re.IGNORECASE),
    re.compile(r"<html\b", re.IGNORECASE),
    re.compile(r"\\documentclass\b"),
    re.compile(r"^#!/", re.MULTILINE),
    re.compile(r"^```\w*\s*\n", re.MULTILINE),
)


def _strip_tool_narration(text: str) -> str:
    """Strip fabricated tool-invocation narration that wraps real content.

    Observed on task 348787d000e0 (2026-04-19): a model prefixed the file
    body with ``ADMIN_NOTE:`` / ``BEGINNING_FILE_WRITE:`` / ``FILE_CONTENT:``
    lines and appended ``END_WRITE`` + git-status narration. None are real
    tool calls — they're prose the model invented, and they were concatenated
    in front of ``<!DOCTYPE html>`` and written to disk verbatim.
    """
    if not any(m in text for m in _NARRATION_MARKERS):
        return text

    # Prefer the explicit body marker if the narration is well-formed.
    m = re.search(r"FILE_CONTENT:\s*\n", text)
    if m:
        text = text[m.end():]
    else:
        # Fall back to scanning for the first plausible body start.
        body_start = None
        for pat in _NARRATION_BODY_START_RES:
            mm = pat.search(text)
            if mm and (body_start is None or mm.start() < body_start):
                body_start = mm.start()
        if body_start is not None:
            text = text[body_start:]

    # Cut off any trailing narration (END_WRITE, git-status blocks, ...).
    term = _NARRATION_TERMINATOR_RE.search(text)
    if term:
        text = text[:term.start()]
    return text.strip()


def _extract_code(text: str) -> str | None:
    """Extract code from LLM response, stripping think blocks and markdown fences."""
    if not text:
        return None
    text = _strip_think_blocks(text)
    text = _strip_tool_narration(text)

    # Recover HTML from Python-that-writes-HTML (common small-model failure)
    unwrapped = _unwrap_python_html(text)
    if unwrapped:
        return _sanitize_cjk(unwrapped)

    blocks = re.findall(r"```\w*\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        block = blocks[0].strip()
        # Check inside the code block too
        inner_unwrap = _unwrap_python_html(block)
        if inner_unwrap:
            return _sanitize_cjk(inner_unwrap)
        # LaTeX inside a code fence (model may use ```python or ```latex)
        if "\\documentclass" in block:
            latex_match = re.search(
                r"(\\documentclass.*?\\end\{document\})", block, re.DOTALL)
            if latex_match:
                return _sanitize_latex(latex_match.group(1).strip())
        return _sanitize_cjk(block)
    # For LaTeX: extract from \documentclass to \end{document} if present
    # Handles LaTeX embedded in Python strings or tool-call wrappers
    latex_match = re.search(
        r"(\\documentclass.*?\\end\{document\})", text, re.DOTALL)
    if latex_match:
        return _sanitize_latex(latex_match.group(1).strip())

    cleaned = re.sub(r"^```\w*\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    return _sanitize_cjk(cleaned) if cleaned else None


_FENCE_WRAP_RE = re.compile(
    r"^\s*```[^\n]*\n(.*?)\n```\s*\Z", re.DOTALL)


def _contains_closing_html(content: str) -> bool:
    """Robust </html> presence check (see tester._contains_closing_html).

    Tolerates trailing whitespace/newlines/BOM and a surrounding
    markdown code fence so a well-formed file isn't falsely flagged as
    truncated by a wrapper that survived extraction.
    """
    if not content:
        return False
    text = content.lstrip("\ufeff").strip()
    m = _FENCE_WRAP_RE.match(text)
    if m:
        text = m.group(1).strip()
    return "</html>" in text.lower()


def _validate_content(content: str, filename: str, config: dict) -> tuple[bool, str]:
    """Validate generated content. Returns (is_valid, feedback_message)."""
    val_cfg = config.get("iteration", {}).get("validation", {})
    is_html = filename.endswith((".html", ".htm"))

    if not content or len(content.strip()) < 20:
        return False, "Generated content is empty or trivially short."

    if is_html:
        min_bytes = val_cfg.get("html_min_bytes", 200)
        if len(content) < min_bytes:
            return False, f"HTML is too short ({len(content)} bytes, need {min_bytes}+)."
        if val_cfg.get("html_require_closing", True) and not _contains_closing_html(content):
            return False, "HTML is truncated — missing </html> closing tag."
        # Reject Python-wrapped HTML that slipped through extraction
        first_line = content.strip().split("\n", 1)[0].strip()
        if re.match(r'^(import |from |def |print\(|html\s*=)', first_line):
            return False, (
                "Output is Python code, not raw HTML. "
                "Write the HTML file content directly — start with <!DOCTYPE html>. "
                "Do NOT write Python that generates or prints HTML."
            )
        return True, ""

    is_python = filename.endswith(".py")
    is_latex = filename.endswith(".tex")
    min_bytes = val_cfg.get("python_min_bytes", 100)
    if len(content) < min_bytes:
        lang = Path(filename).suffix.lstrip('.') or 'code'
        return False, f"{lang} file is too short ({len(content)} bytes, need {min_bytes}+)."
    if is_python and val_cfg.get("python_require_parseable", True):
        try:
            import ast
            ast.parse(content)
        except SyntaxError as e:
            return False, f"Python syntax error: {e}."
    if is_latex:
        # Reject Python code wrapped around LaTeX
        first_line = content.strip().split("\n", 1)[0].strip()
        if re.match(r'^(import |from |def |print\(|html\s*=)', first_line):
            return False, (
                "Output is Python code, not LaTeX. "
                "Write the .tex file content directly — start with \\documentclass. "
                "Do NOT write Python that generates or prints LaTeX."
            )
        if "\\documentclass" not in content:
            return False, "LaTeX file missing \\documentclass declaration."
        if "\\end{document}" not in content:
            return False, "LaTeX file missing \\end{document}."
        # Check for common brace mismatches that cause fatal pdflatex errors
        open_braces = content.count("{")
        close_braces = content.count("}")
        if open_braces != close_braces:
            return False, f"LaTeX has mismatched braces: {open_braces} open vs {close_braces} close. Check all \\textit{{}}, \\textbf{{}}, \\section{{}} etc. have closing braces."
    return True, ""


def _safe_invoke(llm, prompt, timeout_seconds: int = 120):
    """Backward-compat wrapper — delegates to shared safe_invoke."""
    return safe_invoke(llm, prompt, timeout_seconds=timeout_seconds)


def _check_ollama_model(model_name: str, host: str = "http://localhost:11434") -> bool:
    """Quick check if an Ollama model is responsive (not just listed but loadable)."""
    import urllib.request, json
    try:
        req = urllib.request.Request(
            f"{host}/api/generate",
            data=json.dumps({"model": model_name, "prompt": "hi", "stream": False,
                             "options": {"num_predict": 1}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=10)
        return resp.status == 200
    except Exception:
        return False


class CoderAgent:
    """Dual-mode CoderAgent with incremental builds and model escalation.
    Tries tool-calling (remote LLMs), falls back to text extraction (local models).
    Reads existing file and extends it when tester provides feedback.
    Escalates to larger models when stuck on repeated errors."""

    def __init__(self, llm=None, tools=None, model_selector=None, signal_bus=None):
        self.llm = llm or get_llm()
        self.tools = tools or ALL_TOOLS
        self.memory = SimpleMemory()
        self.chain = create_coder_chain(self.llm, self.tools)
        self.file_skill = get_file_skill()
        self.config = _BOOTSTRAP
        self.model_selector = model_selector
        self.signal_bus = signal_bus
        self.max_attempts = self.config.get("iteration", {}).get("max_attempts", 5)
        print(f"✅ [CoderAgent] v{self.config['version']} (tools: {len(self.tools)}, max_iter: {self.max_attempts})")

    # ------------------------------------------------------------------
    # Tool mode (focus_016 inc.3) — surgical editing via EditingSkill
    # ------------------------------------------------------------------
    # Self-contained entry: does not route through the existing
    # full-file / text-extraction / diff-splice paths. Caller passes
    # an existing file path + an instruction; we ask the LLM for a
    # JSON list of edit_file operations and apply them via
    # EditingSkill.edit_file (which enforces uniqueness + permissions).
    #
    # The JSON format is intentionally trivial so any model can
    # produce it:
    #
    #     {"edits": [
    #        {"old_string": "...", "new_string": "..."},
    #        {"old_string": "...", "new_string": "...", "replace_all": true}
    #     ]}

    TOOL_MODE_SYSTEM_PROMPT = (
        "You are editing an existing file with surgical precision. "
        "Return a JSON object with an 'edits' list where each entry has "
        "'old_string' and 'new_string' (and optional 'replace_all'). "
        "old_string must match EXACTLY (whitespace-sensitive) and must "
        "be unique in the file unless replace_all=true. Do not include "
        "explanatory prose outside the JSON."
    )

    def run_tool_mode(
        self,
        target_file: str,
        instruction: str,
        llm=None,
        max_edits: int = 10,
    ) -> dict:
        """Apply a set of surgical edits to an existing file.

        Returns: {
          ok: bool,
          edits_applied: int,
          bytes_before: int,
          bytes_after: int,
          file_edits: [{path, bytes_changed, occurrences_replaced}, ...],
          error?: str,
        }
        """
        import json as _json
        from pathlib import Path as _P
        from src.skills.editing_skill import (
            get_editing_skill, EditError, EditMatchError,
        )

        skill = get_editing_skill()
        path = _P(target_file)
        if not path.exists():
            return {"ok": False, "edits_applied": 0,
                    "bytes_before": 0, "bytes_after": 0,
                    "file_edits": [],
                    "error": f"tool_mode: target file not found: {path}"}

        # Slurp file into a cat-n view to embed in the prompt.
        file_view = skill.read_file(str(path))
        bytes_before = path.stat().st_size

        llm_to_use = llm or self.llm
        if llm_to_use is None:
            return {"ok": False, "edits_applied": 0,
                    "bytes_before": bytes_before, "bytes_after": bytes_before,
                    "file_edits": [],
                    "error": "tool_mode: no LLM available"}

        prompt = (
            f"{self.TOOL_MODE_SYSTEM_PROMPT}\n\n"
            f"TARGET FILE: {path}\n"
            f"FILE CONTENTS (cat -n style):\n{file_view}\n\n"
            f"INSTRUCTION:\n{instruction}\n\n"
            f"Respond with JSON only."
        )
        try:
            response = llm_to_use.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "edits_applied": 0,
                    "bytes_before": bytes_before, "bytes_after": bytes_before,
                    "file_edits": [],
                    "error": f"tool_mode: LLM call failed: {exc}"}

        text = getattr(response, "content", None) or str(response)
        # Tolerate fenced JSON blocks.
        if "```" in text:
            m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
            if m:
                text = m.group(1)
        try:
            spec = _json.loads(text)
        except Exception as exc:
            return {"ok": False, "edits_applied": 0,
                    "bytes_before": bytes_before, "bytes_after": bytes_before,
                    "file_edits": [],
                    "error": f"tool_mode: invalid JSON from LLM: {exc}"}

        edits = spec.get("edits") or []
        if not isinstance(edits, list):
            return {"ok": False, "edits_applied": 0,
                    "bytes_before": bytes_before, "bytes_after": bytes_before,
                    "file_edits": [],
                    "error": "tool_mode: 'edits' must be a list"}
        edits = edits[: int(max_edits)]

        file_edits: list = []
        applied = 0
        error: str | None = None
        for ed in edits:
            if not isinstance(ed, dict):
                continue
            try:
                res = skill.edit_file(
                    str(path),
                    ed.get("old_string", ""),
                    ed.get("new_string", ""),
                    replace_all=bool(ed.get("replace_all", False)),
                )
            except (EditError, EditMatchError) as exc:
                error = f"tool_mode: edit failed: {exc}"
                break
            if not res.get("ok"):
                error = res.get("reason") or "tool_mode: edit refused"
                break
            applied += 1
            file_edits.append({
                "path": str(path),
                "bytes_changed": res.get("bytes_after", 0) - res.get("bytes_before", 0),
                "occurrences_replaced": res.get("occurrences_replaced", 0),
                "idempotent": res.get("idempotent", False),
            })

        bytes_after = path.stat().st_size if path.exists() else 0
        return {
            "ok": error is None,
            "edits_applied": applied,
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
            "file_edits": file_edits,
            "error": error,
        }

    def _parse_task_context(self, messages: list) -> dict:
        """Extract target_filename, user_request, and tester_feedback from messages."""
        ctx = {"target_filename": "foci.py", "user_request": "", "tester_feedback": ""}
        for msg in reversed(messages):
            if not isinstance(msg, HumanMessage):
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
                # Get everything after the LAST "TESTER FEEDBACK:" to handle nested prefixes
                parts = msg.content.split("TESTER FEEDBACK:")
                raw_feedback = parts[-1].strip()
                # Strip any trailing "ASSIGNED_ROLE:" metadata
                if "ASSIGNED_ROLE:" in raw_feedback:
                    raw_feedback = raw_feedback.split("ASSIGNED_ROLE:")[0].strip()
                ctx["tester_feedback"] = raw_feedback
            if ctx["user_request"] or "Target filename:" in msg.content:
                break
        return ctx

    def _read_existing_file(self, filename: str, state: dict = None) -> str | None:
        """Read the latest version of the output file if it exists.

        In sandbox mode: reads from out/{task_slug}/v{N}/{filename}.
        In in_place mode (target_mode == "in_place"): reads the file
        at its absolute path inside the self-modify worktree. The
        worktree root is supplied via state["self_modify_worktree"]
        (Increment 3 change — previously read from the main project
        root, which is wrong for worktree-isolated runs).
        """
        st = state or {}
        target_mode = st.get("target_mode")
        if target_mode == "in_place":
            from pathlib import Path as _P
            worktree = st.get("self_modify_worktree")
            if worktree:
                root = _P(worktree)
            else:
                # Fallback: project root. This path should never fire
                # in normal use since _run_pipeline_background sets
                # self_modify_worktree before graph.invoke.
                root = _P(__file__).resolve().parent.parent.parent
                print(
                    f"⚠️ [CoderAgent] in_place read has no worktree — "
                    f"falling back to project root (unsafe)")
            abs_path = root / filename
            try:
                content = abs_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return None
            except Exception as e:
                print(f"⚠️ [CoderAgent] in_place read failed {filename}: {e}")
                return None
            if content and len(content.strip()) > 20:
                return content
            return None
        task_slug = st.get("task_slug", "")
        sub_project = st.get("sub_project") or None
        version = st.get("output_version", 0)
        from src.skills.slug_resolver import versioned_dir, project_dir
        if task_slug and version > 0:
            directory = versioned_dir(task_slug, sub_project, version)
        elif task_slug:
            directory = project_dir(task_slug, sub_project)
        else:
            directory = "out"
        content = self.file_skill.read_file(filename, directory=directory)
        if content and len(content.strip()) > 20:
            return content
        return None

    def _resolve_existing_path(self, filename: str, state: dict = None) -> Path | None:
        """Return the absolute path the coder last read via `_read_existing_file`.

        Used by the Read-before-Edit gate in fix-turn mode to register
        the target path as read. Mirrors the logic of `_read_existing_file`
        without actually re-reading — kept as a separate helper so the
        two codepaths don't drift. Returns None when no candidate path
        can be resolved (in which case the gate falls back to using the
        raw filename, which will match the mark_read call that uses the
        same string).
        """
        st = state or {}
        target_mode = st.get("target_mode")
        if target_mode == "in_place":
            worktree = st.get("self_modify_worktree")
            if worktree:
                return (Path(worktree) / filename).resolve()
            return (Path(__file__).resolve().parent.parent.parent / filename).resolve()
        task_slug = st.get("task_slug", "")
        sub_project = st.get("sub_project") or None
        version = st.get("output_version", 0)
        from src.skills.slug_resolver import versioned_dir, project_dir
        if task_slug and version > 0:
            base = Path(versioned_dir(task_slug, sub_project, version))
        elif task_slug:
            base = Path(project_dir(task_slug, sub_project))
        else:
            base = Path("out")
        return (base / filename).resolve()

    def _step_context(self, current_step: dict = None) -> str:
        """Format current build step for prompt injection."""
        if not current_step:
            return ""
        return (
            f"\n\nCURRENT BUILD STEP (implement ONLY this step, keep all existing code):\n"
            f"  {current_step.get('step', '')}\n"
            f"ACCEPTANCE TEST (your code must contain these):\n"
            f"  {current_step.get('test', '')}\n"
        )

    # === Diff-based generation (small local models) ===

    def _should_use_diff_mode(self, model_name: str, existing_code_len: int) -> bool:
        """Decide whether to use diff-based (snippet-only) generation.
        Returns True when the model is small and the file is already large."""
        diff_cfg = self.config.get("diff_mode", {})
        if not diff_cfg.get("enabled", False):
            return False
        if not self.model_selector or not model_name:
            return False
        # Cloud/remote models are fast enough for full-file
        if model_name.startswith("__") or "cloud" in model_name:
            return False
        max_params = diff_cfg.get("max_model_params_b", 8.0)
        min_bytes = diff_cfg.get("min_existing_bytes", 500)
        params_b = self.model_selector.get_model_params(model_name)
        if params_b <= 0 or params_b >= max_params:
            return False
        if existing_code_len < min_bytes:
            return False
        return True

    def _should_use_tool_mode(self, model_name: str, existing_code_len: int,
                               is_iterative: bool = False) -> bool:
        """Decide whether to use tool-mode (surgical SEARCH/REPLACE) editing.
        Returns True when the model is small/medium and the file is large enough
        to be worth a surgical edit. Caller must also verify there is a
        fix directive to apply — tool mode only applies to edit paths.

        Skips models below min_model_params_b: very small models (~1.7B)
        cannot reliably emit valid SEARCH/REPLACE JSON, so tool-mode
        attempts waste a round-trip and fall through to diff mode anyway.

        ``is_iterative`` relaxes the cloud-model exclusion. Full-file
        rewrites from cloud models silently drop prior fixes on
        conversational refinement turns (equation-editor E2E T5/T8/T10,
        2026-04-19: T8 reverted T5's v2→v3 API fix; T10 shuffled the
        typeset call). On iterative refinements, surgical edits are
        higher-value than regeneration regardless of model size.
        """
        cfg = self.config.get("tool_mode", {})
        if not cfg.get("enabled", False):
            return False
        if not self.model_selector or not model_name:
            return False
        # Cloud/remote models: fine with full rewrites for fresh builds,
        # but drop fixes on iterative refinement — allow tool mode there.
        is_cloud = model_name.startswith("__") or "cloud" in model_name
        if is_cloud and not is_iterative:
            return False
        min_params = cfg.get("min_model_params_b", 3.0)
        max_params = cfg.get("max_model_params_b", 32.0)
        min_bytes = cfg.get("min_existing_bytes", 200)
        # Cloud-iterative path bypasses the param-size floor — remote
        # models are known-capable of emitting valid SEARCH/REPLACE JSON.
        if not is_cloud:
            params_b = self.model_selector.get_model_params(model_name)
            if params_b <= 0 or params_b < min_params or params_b >= max_params:
                return False
        if existing_code_len < min_bytes:
            return False
        return True

    # Extra guidance appended on the retry attempt after a parse/match
    # failure. Small models tend to paraphrase or omit old_string; being
    # blunt about the rules recovers a useful fraction of those failures.
    TOOL_MODE_RETRY_PROMPT = (
        "Your previous attempt FAILED with this error:\n  {prior_error}\n\n"
        "Rules you MUST follow this time:\n"
        "  1. old_string must be COPIED VERBATIM from the file above — "
        "every space, tab, newline, and punctuation mark must match.\n"
        "  2. old_string must be NON-EMPTY and must appear EXACTLY ONCE "
        "in the file. If you need to change many occurrences, pick a "
        "unique snippet or use replace_all=true.\n"
        "  3. Output ONLY the JSON object. No prose, no markdown fences, "
        "no <think> blocks.\n"
        "  4. If you cannot construct a valid edit, return "
        '{{"edits": []}} — do not guess.\n'
    )

    def _apply_edits_in_memory(
        self, existing_code: str, target_filename: str, instruction: str,
        llm, max_edits: int = 10, prior_error: str | None = None,
        editing_skill=None, read_path: str | None = None,
    ) -> tuple[str | None, list[dict], str | None]:
        """Ask the LLM for SEARCH/REPLACE edits as JSON and apply them to
        an in-memory copy of existing_code. Does NOT touch disk — the
        caller is responsible for passing the result through the usual
        versioned write path.

        JSON contract (same as run_tool_mode):
            {"edits": [
                {"old_string": "...", "new_string": "..."},
                {"old_string": "...", "new_string": "...", "replace_all": true}
            ]}

        When prior_error is set the prompt includes explicit retry
        guidance (TOOL_MODE_RETRY_PROMPT) so the model can correct a
        paraphrased/non-unique/empty old_string from the first attempt.

        Returns (edited_code | None, applied_edits, error_or_None).
        Edits are rejected if old_string is empty, absent from the file,
        or non-unique (unless replace_all=true). A rejected edit aborts
        the whole batch rather than applying a partial fix.

        When an ``editing_skill`` with an active Read-before-Edit gate is
        passed, the gate is checked against ``read_path`` before any LLM
        call — the in-memory splice is logically equivalent to
        ``EditingSkill.edit_file`` and must honour the same contract
        (P1: docs/design/per_concept_sub_projects.md §6.5).
        """
        import json as _json

        if editing_skill is not None and getattr(
            editing_skill, "_require_read_before_edit", False
        ):
            gate_path = read_path or target_filename
            if not editing_skill.has_read(gate_path):
                return None, [], (
                    f"Read-before-Edit gate: {gate_path} was not read "
                    f"this turn; coder must issue an explicit read "
                    f"before applying surgical edits."
                )

        # Build a cat -n style view so the model can see line numbers
        # when reasoning about which region to edit.
        numbered = "\n".join(
            f"{i + 1}\t{line}" for i, line in enumerate(existing_code.splitlines())
        )
        retry_block = ""
        if prior_error:
            retry_block = "\n" + self.TOOL_MODE_RETRY_PROMPT.format(
                prior_error=prior_error[:300]) + "\n"
        prompt = (
            f"{self.TOOL_MODE_SYSTEM_PROMPT}\n\n"
            f"TARGET FILE: {target_filename}\n"
            f"FILE CONTENTS (cat -n style, {len(existing_code)} bytes):\n{numbered}\n"
            f"{retry_block}\n"
            f"INSTRUCTION:\n{instruction}\n\n"
            f"Respond with JSON only."
        )
        try:
            response = _safe_invoke(llm, prompt)
        except Exception as exc:  # noqa: BLE001
            return None, [], f"LLM call failed: {exc}"

        text = getattr(response, "content", None) or str(response)
        # Strip <think> blocks that some local models emit
        text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
        # Tolerate fenced JSON blocks
        if "```" in text:
            m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
            if m:
                text = m.group(1)
        # Last-chance: grab the outermost {...} if there's surrounding prose
        if not text.lstrip().startswith("{"):
            m = re.search(r"(\{[\s\S]*\})", text)
            if m:
                text = m.group(1)
        try:
            spec = _json.loads(text)
        except Exception as exc:
            return None, [], f"invalid JSON from LLM: {exc}"

        edits = spec.get("edits")
        if not isinstance(edits, list) or not edits:
            return None, [], "'edits' must be a non-empty list"
        edits = edits[: int(max_edits)]

        code = existing_code
        applied: list[dict] = []
        for ed in edits:
            if not isinstance(ed, dict):
                continue
            old = ed.get("old_string", "")
            new = ed.get("new_string", "")
            replace_all = bool(ed.get("replace_all", False))
            if not isinstance(old, str) or old == "":
                return None, applied, "old_string must be a non-empty string"
            if not isinstance(new, str):
                return None, applied, "new_string must be a string"
            if old == new:
                return None, applied, "old_string and new_string are identical"
            if old not in code:
                # Idempotency: if new_string already present, treat as no-op
                if new and new in code:
                    applied.append({"old": old[:40], "new": new[:40],
                                    "occurrences": 0, "idempotent": True})
                    continue
                return None, applied, f"old_string not found in file: {old[:80]!r}"
            count = code.count(old)
            if count > 1 and not replace_all:
                return None, applied, (
                    f"old_string appears {count} times — narrow the match "
                    f"or set replace_all=true: {old[:80]!r}"
                )
            if replace_all:
                code = code.replace(old, new)
            else:
                code = code.replace(old, new, 1)
            applied.append({"old": old[:40], "new": new[:40],
                            "occurrences": count if replace_all else 1,
                            "idempotent": False})

        if not applied:
            return None, [], "no edits applied"
        return code, applied, None

    def _build_diff_prompt(self, user_request: str, target_filename: str,
                           existing_code_len: int, tester_feedback: str,
                           current_step: dict = None,
                           research_context: str = "") -> str:
        """Build a prompt that asks for ONLY the new code snippet."""
        diff_cfg = self.config.get("diff_mode", {})
        prompt_parts = [diff_cfg.get("prompt", "Output ONLY the new code snippet to add.")]
        domain_rules = get_coder_rules(user_request)
        if domain_rules:
            prompt_parts.append(f"\n{domain_rules}")
        if research_context:
            prompt_parts.append(f"\n=== RESEARCH FINDINGS (use this data for content) ===\n{research_context}\n=== END RESEARCH FINDINGS ===")
        step_ctx = self._step_context(current_step)
        if step_ctx:
            prompt_parts.append(step_ctx)
        prompt_parts.append(f"\nTask: {user_request}")
        prompt_parts.append(f"Target file: {target_filename} (current size: {existing_code_len} bytes)")
        if tester_feedback:
            prompt_parts.append(f"\nTESTER FEEDBACK: {tester_feedback}")
        if current_step and current_step.get("test"):
            prompt_parts.append(f"\nREQUIRED PATTERNS (must appear in your output):\n  {current_step['test']}")
        prompt_parts.append(f"\nOutput ONLY the code snippet to add:")
        return "\n".join(prompt_parts)

    def _splice_snippet(self, existing_code: str, snippet: str, filename: str,
                        diff_hint: str = None) -> str:
        """Splice a code snippet into an existing file.
        Delegates to shared splice_step_output in knowledge.py."""
        return splice_step_output(existing_code, snippet, filename, diff_hint=diff_hint)

    def _build_incremental_prompt(self, user_request: str, target_filename: str,
                                   existing_code: str, tester_feedback: str,
                                   current_step: dict = None,
                                   research_context: str = "",
                                   state: dict = None,
                                   language: str | None = None) -> str:
        """Build a prompt that asks the LLM to extend/fix existing code.

        When ``state`` carries a ``task_slug``, per-project preferences
        (``.preferences.json`` — must_preserve/must_avoid) and
        per-version dislikes (``.likes.json`` reactions of kind
        ``dislike``) are injected as a USER PREFERENCES block. Design:
        docs/design/per_version_likes.md §2.3 item 1, §2.7.
        ``language`` optionally selects a Lisp-bottom-up guidance
        block; see coder.yaml:lisp_prompt.
        """
        prompt_parts = [INCREMENTAL_PROMPT or TEXT_EXTRACTION_PROMPT]
        lang_block = _language_guidance(language)
        if lang_block:
            prompt_parts.append(lang_block)
        domain_rules = get_coder_rules(user_request)
        if domain_rules:
            prompt_parts.append(f"\n{domain_rules}")
        loki_site_block = self._loki_site_context(target_filename)
        if loki_site_block:
            prompt_parts.append(loki_site_block)
        prefs_block = self._user_preferences_context(state)
        if prefs_block:
            prompt_parts.append(prefs_block)
        if research_context:
            prompt_parts.append(f"\n=== RESEARCH FINDINGS (use this data for content) ===\n{research_context}\n=== END RESEARCH FINDINGS ===")
        step_ctx = self._step_context(current_step)
        if step_ctx:
            prompt_parts.append(step_ctx)
        prompt_parts.append(f"\nTask: {user_request}")
        prompt_parts.append(f"Target file: {target_filename}")
        prompt_parts.append(f"\n--- BEGIN CURRENT FILE ({target_filename}) — preserve ALL existing code ---")
        prompt_parts.append(existing_code)
        prompt_parts.append(f"--- END CURRENT FILE ---")
        if tester_feedback:
            prompt_parts.append(f"\nTESTER FEEDBACK (fix these specific issues):\n{tester_feedback}")
        prompt_parts.append(f"\nOutput the COMPLETE updated file. Include ALL existing code plus your fixes/additions. Do NOT rewrite or replace existing functions.")
        return "\n".join(prompt_parts)

    def _user_preferences_context(self, state: dict | None) -> str:
        """Format the user's ``must_preserve`` + ``must_avoid`` entries
        and any disliked-version reasons as a prompt block.

        Returns an empty string when ``state`` is missing, the slug is
        absent, or neither sidecar has any content — the block only
        appears when there's actual content to convey, so regular
        builds don't carry empty-section noise.
        """
        if not state:
            return ""
        task_slug = state.get("task_slug")
        if not task_slug:
            return ""
        sub_project = state.get("sub_project") or None
        # Prefer an explicit out_root from state; fall back to the
        # file_skill's out_dir when it's a real path (string or Path);
        # finally, the module default. Guarding against MagicMocks
        # matters for unit tests that stub file_skill — without the
        # check the Mock leaks into the loader and path joins break.
        out_root: str | None = None
        raw = state.get("out_root")
        if isinstance(raw, (str, Path)):
            out_root = str(raw)
        if not out_root:
            out_dir = getattr(getattr(self, "file_skill", None), "out_dir", None)
            if isinstance(out_dir, (str, Path)):
                out_root = str(out_dir)
        try:
            from src.skills.likes import load_preferences, load_reactions
            kwargs: dict[str, object] = {"sub_project": sub_project}
            if out_root:
                kwargs["out_root"] = out_root
            prefs = load_preferences(task_slug, **kwargs)
            reactions = load_reactions(task_slug, **kwargs)
        except Exception as exc:   # noqa: BLE001
            print(f"⚠️ [CoderAgent] preferences load failed: {exc}")
            return ""
        must_preserve = list(prefs.must_preserve)
        must_avoid = list(prefs.must_avoid)
        disliked_notes: list[str] = []
        for v, r in reactions.by_version.items():
            if r.kind != "dislike":
                continue
            if r.reason:
                disliked_notes.append(f"{v}: {r.reason}")
            else:
                disliked_notes.append(v)
        if not must_preserve and not must_avoid and not disliked_notes:
            return ""
        parts = ["\n=== USER PREFERENCES (honour these across this edit) ==="]
        if must_preserve:
            parts.append("MUST PRESERVE (do not remove, restyle, or regress):")
            for entry in must_preserve:
                parts.append(f"  - {entry}")
        if must_avoid:
            parts.append("MUST AVOID (the user has rejected these):")
            for entry in must_avoid:
                parts.append(f"  - {entry}")
        if disliked_notes:
            parts.append("DISLIKED PRIOR VERSIONS (do not regress toward these shapes):")
            for note in disliked_notes:
                parts.append(f"  - {note}")
        parts.append("=== END USER PREFERENCES ===")
        return "\n".join(parts)

    _LOKI_SITE_ROOT = Path(__file__).resolve().parent.parent.parent / "loki-site"

    def _loki_site_context(self, target_filename: str) -> str:
        """Inject loki-site/DESIGN.md as an authoritative guide when the
        target is inside loki-site/. The doc carries the exact palette,
        font stack, rune convention, anti-patterns, and tester checklist.
        Without this, the LLM hallucinates palette values and invents
        marketing copy on every run; with it, the pipeline has a stable
        ground-truth reference for first-pass compliance.
        """
        if not target_filename.startswith("loki-site/"):
            return ""
        design_path = self._LOKI_SITE_ROOT / "DESIGN.md"
        try:
            design = design_path.read_text(encoding="utf-8")
        except Exception:
            return ""
        return (
            "\n=== LOKI-SITE DESIGN RULES (authoritative — follow these exactly, "
            "do NOT invent palette values, fonts, or copy) ===\n"
            + design
            + "\n=== END LOKI-SITE DESIGN RULES ===\n"
        )

    def _get_available_packages(self, target_filename: str) -> str:
        """Return a short context block listing installed packages for Python tasks."""
        if not target_filename.endswith(".py"):
            return ""
        try:
            from src.skills.dependency_skill import get_dependency_skill
            cats = get_dependency_skill().list_installed()
            # Build a concise list excluding the _all bucket
            parts = []
            for cat, pkgs in cats.items():
                if cat == "_all":
                    continue
                parts.append(f"{cat}: {', '.join(pkgs)}")
            if parts:
                return (
                    "\nAVAILABLE PACKAGES (already installed — prefer these, no pip install needed):\n  "
                    + "\n  ".join(parts) + "\n"
                )
        except Exception:
            pass
        return ""

    def _build_initial_prompt(self, user_request: str, target_filename: str,
                               current_step: dict = None,
                               research_context: str = "",
                               language: str | None = None) -> str:
        """Build a prompt for the first iteration (no existing code)."""
        domain_rules = get_coder_rules(user_request)
        domain_block = f"\n{domain_rules}\n" if domain_rules else ""
        research_block = ""
        if research_context:
            research_block = f"\n=== RESEARCH FINDINGS (use this data for content) ===\n{research_context}\n=== END RESEARCH FINDINGS ===\n"
        step_ctx = self._step_context(current_step)
        env_block = self._get_available_packages(target_filename)
        loki_site_block = self._loki_site_context(target_filename)
        lang_guidance = _language_guidance(language)
        lang_block = f"\n{lang_guidance}\n" if lang_guidance else ""
        return (
            f"{TEXT_EXTRACTION_PROMPT}\n{lang_block}{domain_block}{loki_site_block}{research_block}{env_block}{step_ctx}\n"
            f"Task: {user_request}\n"
            f"Target file: {target_filename}\n"
        )

    async def code(self, state: AgentState) -> dict:
        messages = list(state.get("messages", []))

        ctx = self._parse_task_context(messages)
        # state["target_filename"] is the authoritative value — add_task
        # pins it from sub-project routing (M3), in_place mode pins from
        # target_files[0], and tester feedback can swap its extension.
        # Message parsing is a legacy fallback for orchestrators that
        # don't populate state; using it as the primary source lets a
        # stale prior task_msg or a fresh slug-derived filename override
        # the pinned basename and miss the sub-project fixture (M3.1 —
        # the basename leg of PR #346's three-way fix).
        state_filename = state.get("target_filename")
        target_filename = state_filename or ctx["target_filename"]
        user_request = ctx["user_request"]
        tester_feedback = ctx["tester_feedback"]

        # Extract research context so it survives across tester feedback loops
        _research_report = state.get("research_report")
        _research_context = ""
        if _research_report and isinstance(_research_report, dict):
            import yaml as _yaml
            _research_context = _yaml.dump(_research_report, default_flow_style=False, sort_keys=False)[:3000]

        is_iterative_refinement = state.get("iterative_refinement", False)

        # === MODE 1: Tool-calling (remote LLMs with structured output) ===
        # Skip tool-calling for iterative refinement — Mode 2 (incremental build)
        # handles it properly with existing code context and modification instructions.
        response = None
        tool_executed = False
        if not is_iterative_refinement:
            try:
                response = await asyncio.wait_for(
                    self.chain.ainvoke({"messages": messages}),
                    timeout=120
                )
            except asyncio.TimeoutError:
                print(f"⚠️ [CoderAgent] Chain LLM timed out after 120s — will use model_selector")
            except Exception as chain_err:
                print(f"⚠️ [CoderAgent] Chain LLM failed: {chain_err} — will use model_selector")
        else:
            print(f"🔄 [CoderAgent] Skipping tool-calling mode — iterative refinement uses incremental build")

        if response and hasattr(response, "tool_calls") and response.tool_calls:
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
                _ts = state.get("task_slug") or ""
                if _ts:
                    git_commit(
                        f"{self.config['commit_message_prefix']} {target_filename}",
                        paths=[f"out/{_ts}/"],
                    )
                else:
                    print(f"⚠️ [CoderAgent] Tool-calling mode has no task_slug — skipping commit to avoid sweeping unrelated edits")
                print(f"✅ [CoderAgent] Tool-calling mode wrote {target_filename}")
                return {
                    "messages": state.get("messages", []) + [AIMessage(content=f"Handoff to tester: wrote {target_filename} via tools.")],
                    "next": "tester"
                }

        # === Resolve user preferences (state → SimpleMemory fallback) ===
        from src.memory.simple_memory import SimpleMemory
        _mem = SimpleMemory()
        model_preference = state.get("model_preference") or _mem.get("task_model_preference")
        coding_mode = state.get("coding_mode") or _mem.get("task_coding_mode")
        # Language is strictly per-task — no SimpleMemory fallback. Unlike
        # model_preference and coding_mode (which persist as "sticky user
        # preferences"), language is a per-build instruction: a user who
        # once said "in Lisp" must not have every subsequent task silently
        # inherit that target. Observed 2026-04-20 in PR live test — an
        # HTML build following a Lisp build picked up language=lisp via
        # singleton memory; file-extension detection rescued the output
        # but the leak would bite smaller models.
        language = state.get("language")
        # Domain knowledge can override model (e.g. PDF tasks use faster provider)
        domain_model_hint = get_model_hint(user_request)
        if domain_model_hint:
            model_preference = domain_model_hint
            print(f"🎯 [CoderAgent] Domain model hint: {domain_model_hint}")
        print(f"🎯 [CoderAgent] Preferences: model={model_preference}, coding={coding_mode}, language={language or 'auto'}")

        # Self-modify mode observable (Increment 1 — behavior unchanged,
        # just proves the flag reaches the coder node).
        target_mode = state.get("target_mode")
        target_files = state.get("target_files") or []
        if target_mode == "in_place":
            import sys as _sys
            _sys.stdout.write(
                f"🔓 [CoderAgent] target_mode=in_place "
                f"target_files={target_files or '(empty)'} "
                f"(Increment 1: flag observed)\n")
            _sys.stdout.flush()

        # === MODEL ESCALATION: switch to a larger model if stuck ===
        last_error = state.get("last_tester_error", "")
        current_model = state.get("current_model", "")
        llm_for_generation = self.llm  # default to current LLM

        if tester_feedback and last_error and self.model_selector:
            current_error_sig = tester_feedback.strip()[:100]
            last_error_sig = last_error.strip()[:100]
            if current_error_sig == last_error_sig:
                print(f"⚠️ [CoderAgent] Same error repeated — attempting model escalation")
                next_model = self.model_selector.escalate(current_model)
                if next_model:
                    try:
                        llm_for_generation = self.model_selector.get_llm(next_model)
                        current_model = next_model
                        print(f"⬆️ [CoderAgent] Escalated to {next_model}")
                    except Exception as e:
                        print(f"⚠️ [CoderAgent] Escalation to {next_model} failed: {e}")
        elif not current_model and self.model_selector and user_request:
            selected = self.model_selector.select_model(
                user_request, preference=model_preference,
                iterative_refinement=is_iterative_refinement,
            )
            if selected:
                # Health check: verify Ollama model is responsive before committing
                # Skip the Ollama health probe for any remote sentinel
                # (__cerebras__, __github__, …) — it would spuriously flag
                # them "not responsive" and escalate off a perfectly
                # healthy remote.
                is_remote = selected.startswith("__") and selected.endswith("__")
                if not is_remote and "cloud" not in selected:
                    if not _check_ollama_model(selected):
                        print(f"⚠️ [CoderAgent] Model {selected} not responsive — escalating")
                        escalated = self.model_selector.escalate(selected)
                        if escalated:
                            selected = escalated
                            print(f"⬆️ [CoderAgent] Health-check escalated to {selected}")
                try:
                    llm_for_generation = self.model_selector.get_llm(selected)
                    current_model = selected
                except Exception as e:
                    print(f"⚠️ [ModelSelector] Could not load {selected}: {e}")

        # === MODE 2: Text extraction with incremental builds ===
        existing_code = self._read_existing_file(target_filename, state)
        # Incremental if we have tester feedback OR if a prior build step already wrote code
        # (e.g. Step 1 wrote a template via skip_llm, and Step 2 needs to extend it)
        # Also incremental if this is an iterative refinement (prior build in session)
        step_idx = state.get("current_step_index") or 0
        is_incremental = bool(existing_code and (tester_feedback or step_idx > 0 or is_iterative_refinement))

        # Get current build step (if using test-based decomposition)
        current_step = state.get("current_step")
        if current_step:
            step_idx = state.get("current_step_index") or 0
            total = len(state.get("build_steps", []))
            print(f"📋 [CoderAgent] Build step {step_idx + 1}/{total}: {current_step.get('step', '')[:60]}...")
            # Per-step filename override (enables multi-file builds)
            if current_step.get("filename"):
                target_filename = current_step["filename"]
                print(f"📄 [CoderAgent] Step overrides target filename → {target_filename}")
                # Re-read existing code for the overridden filename
                existing_code = self._read_existing_file(target_filename, state)
                is_incremental = bool(existing_code and (tester_feedback or step_idx > 0))

            # === skip_llm: use template directly, no LLM call ===
            if current_step.get("skip_llm") and current_step.get("template"):
                # If architect already handled all steps (step_idx >= total),
                # the file is complete — pass it through without re-splicing.
                if step_idx >= total and existing_code:
                    print(f"📋 [CoderAgent] skip_llm: all steps already applied by architect, passing through ({len(existing_code)}B)")
                    return self._write_and_return(state, target_filename, existing_code, current_model)
                from src.runtime.knowledge import apply_template_step, splice_step_output
                template_content = apply_template_step(current_step)
                if existing_code:
                    diff_hint = current_step.get("diff_hint")
                    content = splice_step_output(existing_code, template_content, target_filename, diff_hint=diff_hint)
                else:
                    content = template_content
                print(f"📋 [CoderAgent] skip_llm: applied template directly ({len(template_content)}B template → {len(content)}B total)")
                return self._write_and_return(state, target_filename, content, current_model)

        # === MODE 3a: Tool mode — surgical SEARCH/REPLACE for bug fixes ===
        # Diff mode is additive-only (splice_step_output only inserts),
        # so when the tester flags a buggy existing line, diff mode
        # generates another snippet that leaves the bug in place → loop.
        # Tool mode asks the LLM for minimal old→new edits and applies
        # them to the in-memory file, then passes the result through
        # the normal versioned write path.
        #
        # Fix-directive sources (either kicks in):
        #   - tester_feedback: the inner coder↔tester loop flagged a bug.
        #   - iterative-refinement + user_request: the user's own
        #     change directive on a conversational fix turn. Previously
        #     the gate required tester_feedback, so the FIRST coder
        #     pass of a conversational fix always fell through to full
        #     rewrite and dropped prior edits (equation-editor E2E
        #     T5/T8/T10, 2026-04-19).
        has_fix_directive = bool(tester_feedback) or (
            is_iterative_refinement and bool(user_request)
        )
        # Fix-turn mode (P1: docs/design/per_concept_sub_projects.md §6.5).
        # When there's an existing file AND a fix directive, the coder's
        # only mutation affordance is surgical edit_file. Previously we
        # allowed the heuristic `_should_use_tool_mode` to veto tool mode
        # (e.g. for very small local models) and silently fell through to
        # a full-file rewrite — which is the exact pathology conv2/3/4
        # documented: adjacent code gets dropped, theme/textarea/wiring
        # regressions appear. In fix-turn mode we now ALWAYS route through
        # tool mode, and if it exhausts we preserve the existing file
        # rather than regenerating from scratch. Multi-step builds (with
        # `current_step`) keep their additive/template flow — the
        # pathology the doc describes is specific to no-step fix turns.
        is_fix_turn = (
            is_incremental and has_fix_directive and bool(existing_code)
            and not current_step
        )
        use_tool = is_fix_turn or (
            is_incremental and has_fix_directive and bool(existing_code)
            and (
                coding_mode == "tool"
                or self._should_use_tool_mode(
                    current_model, len(existing_code or ""),
                    is_iterative=is_iterative_refinement,
                )
            )
        )
        if use_tool:
            tool_cfg = self.config.get("tool_mode", {})
            max_edits = int(tool_cfg.get("max_edits", 10))
            max_tool_attempts = int(tool_cfg.get("max_attempts", 2))
            trigger = "tester_feedback" if tester_feedback else "user_directive"
            print(
                f"🛠️ [CoderAgent] TOOL MODE: surgical edits for {target_filename} "
                f"(model={current_model}, file={len(existing_code)}B, "
                f"trigger={trigger}{', fix-turn contract' if is_fix_turn else ''})"
            )
            if tester_feedback:
                instruction = (
                    f"Apply the minimum edits needed to satisfy this tester feedback:\n"
                    f"{tester_feedback}\n\n"
                    f"Original task: {user_request}"
                )
            else:
                # Conversational-fix path: the user's own directive IS
                # the instruction. Keep the user_request verbatim — it
                # typically contains the exact fix description
                # ("change to typesetPromise", "restore dark theme").
                instruction = (
                    f"Apply the minimum edits needed to satisfy this user request:\n"
                    f"{user_request}"
                )

            # Activate Read-before-Edit gate for fix turns. The coder
            # already holds the file contents in `existing_code`; we
            # record that as the "explicit read" so the gate in
            # `_apply_edits_in_memory` is satisfied.
            fix_turn_skill = None
            gate_path = target_filename
            if is_fix_turn:
                from src.skills.editing_skill import get_editing_skill
                fix_turn_skill = get_editing_skill()
                fix_turn_skill.begin_turn(require_read=True)
                try:
                    from pathlib import Path as _P
                    resolved = self._resolve_existing_path(target_filename, state)
                    gate_path = str(resolved) if resolved else target_filename
                except Exception:
                    gate_path = target_filename
                fix_turn_skill.mark_read(gate_path)

            prior_tool_err: str | None = None
            tool_succeeded = False
            try:
                for tool_attempt in range(max_tool_attempts):
                    edited, applied, tool_err = self._apply_edits_in_memory(
                        existing_code, target_filename, instruction,
                        llm_for_generation, max_edits=max_edits,
                        prior_error=prior_tool_err,
                        editing_skill=fix_turn_skill,
                        read_path=gate_path,
                    )
                    if edited and applied:
                        is_valid, validation_fb = _validate_content(
                            edited, target_filename, self.config)
                        if is_valid:
                            print(
                                f"✅ [CoderAgent] Tool mode succeeded: "
                                f"{len(applied)} edit(s), "
                                f"{len(existing_code)}B → {len(edited)}B"
                                f"{' (after retry)' if tool_attempt > 0 else ''}"
                            )
                            tool_succeeded = True
                            return self._write_and_return(
                                state, target_filename, edited, current_model)
                        prior_tool_err = f"produced invalid output: {validation_fb}"
                        print(
                            f"⚠️ [CoderAgent] Tool mode attempt {tool_attempt + 1}/"
                            f"{max_tool_attempts} invalid: {validation_fb}"
                        )
                    elif tool_err:
                        prior_tool_err = tool_err
                        print(
                            f"⚠️ [CoderAgent] Tool mode attempt {tool_attempt + 1}/"
                            f"{max_tool_attempts} failed: {tool_err}"
                        )
            finally:
                if fix_turn_skill is not None:
                    fix_turn_skill.end_turn()

            if not tool_succeeded:
                if is_fix_turn:
                    # Fix-turn contract: no fall-through to full-file
                    # rewrite. Preserve the existing file and surface
                    # the last tool-mode error to the tester so the
                    # next turn has context to try a different angle.
                    err_detail = prior_tool_err or "tool mode exhausted"
                    print(
                        f"🔒 [CoderAgent] Fix-turn contract: tool mode "
                        f"exhausted {max_tool_attempts} attempts — "
                        f"preserving {target_filename} (no full rewrite). "
                        f"last_error={err_detail[:120]}"
                    )
                    summary = (
                        f"Handoff to tester: surgical edit failed for "
                        f"{target_filename} ({err_detail[:200]}). "
                        f"Existing file preserved; fix-turn contract "
                        f"blocks full-file rewrite."
                    )
                    return {
                        "messages": state.get("messages", []) + [
                            AIMessage(content=summary)],
                        "next": "tester",
                        "current_model": current_model,
                    }
                print(
                    f"⚠️ [CoderAgent] Tool mode exhausted {max_tool_attempts} "
                    f"attempts — falling through"
                )

        # === MODE 3: Diff-based generation (small local models or user-requested) ===
        use_diff = (is_incremental and current_step and
                    (coding_mode == "diff" or self._should_use_diff_mode(current_model, len(existing_code or ""))))

        if use_diff:
            print(f"🧩 [CoderAgent] DIFF MODE: snippet-only generation for {target_filename} "
                  f"(model={current_model}, file={len(existing_code)}B)")
            diff_prompt = self._build_diff_prompt(
                user_request, target_filename, len(existing_code),
                tester_feedback, current_step,
                research_context=_research_context
            )
            for diff_attempt in range(2):
                try:
                    diff_response = _safe_invoke(llm_for_generation, diff_prompt)
                    snippet = _extract_code(diff_response.content.strip())
                    if snippet and len(snippet.strip()) > 10:
                        diff_hint = current_step.get("diff_hint") if current_step else None
                        spliced = self._splice_snippet(existing_code, snippet, target_filename, diff_hint=diff_hint)
                        is_valid, feedback = _validate_content(spliced, target_filename, self.config)
                        if is_valid:
                            print(f"✅ [CoderAgent] Diff mode succeeded: +{len(snippet)}B snippet → {len(spliced)}B total")
                            return self._write_and_return(state, target_filename, spliced, current_model)
                        print(f"⚠️ [CoderAgent] Diff splice invalid: {feedback}")
                except Exception as e:
                    print(f"⚠️ [CoderAgent] Diff attempt {diff_attempt + 1} failed: {e}")
            print(f"⚠️ [CoderAgent] Diff mode failed, falling through to full-file mode")

        if is_incremental:
            print(f"🔧 [CoderAgent] INCREMENTAL BUILD: extending {target_filename} based on tester feedback")
            prompt = self._build_incremental_prompt(user_request, target_filename, existing_code, tester_feedback, current_step, research_context=_research_context, state=state, language=language)
        else:
            print(f"🔧 [CoderAgent] INITIAL BUILD for: {user_request[:60]}...")
            # Try the chain response first
            llm_response_text = getattr(response, "content", str(response))
            content = _extract_code(llm_response_text)
            if content:
                is_valid, feedback = _validate_content(content, target_filename, self.config)
                if is_valid:
                    return self._write_and_return(state, target_filename, content, current_model)
                print(f"⚠️ [CoderAgent] Initial response invalid: {feedback}")
            # Fall back to focused prompt
            prompt = self._build_initial_prompt(user_request, target_filename, current_step, research_context=_research_context, language=language)

        # Invoke LLM with the constructed prompt — retry with escalation on failure
        max_gen_attempts = 3
        best_content = None
        best_content_len = 0

        for attempt in range(max_gen_attempts):
            try:
                retry_response = _safe_invoke(llm_for_generation, prompt)
                raw = retry_response.content.strip()
                content = _extract_code(raw)
                if content:
                    is_valid, feedback = _validate_content(content, target_filename, self.config)
                    if is_valid:
                        return self._write_and_return(state, target_filename, content, current_model)
                    print(f"⚠️ [CoderAgent] Attempt {attempt + 1}/{max_gen_attempts} invalid: {feedback}")
                    # Keep the longest content we've seen (even if invalid)
                    if len(content) > best_content_len:
                        best_content = content
                        best_content_len = len(content)
                else:
                    print(f"⚠️ [CoderAgent] Attempt {attempt + 1}/{max_gen_attempts}: no code extracted")
            except Exception as e:
                print(f"⚠️ [CoderAgent] Attempt {attempt + 1}/{max_gen_attempts} failed: {e}")
                # 429 / weekly-quota: exclude this model from further
                # escalation in this session so we don't pick it again.
                if self.model_selector and _is_rate_limit_error(e):
                    print(f"🚫 [CoderAgent] {current_model} rate-limited (429) — excluding from escalation pool")
                    self.model_selector.mark_unavailable(current_model)

            # Escalate to a larger model for the next attempt
            if self.model_selector and attempt < max_gen_attempts - 1:
                next_model = self.model_selector.escalate(current_model)
                if next_model and next_model != current_model:
                    try:
                        llm_for_generation = self.model_selector.get_llm(next_model)
                        current_model = next_model
                        print(f"⬆️ [CoderAgent] Escalating to {next_model} for retry")
                    except Exception as e:
                        print(f"⚠️ [CoderAgent] Escalation failed: {e}")
                else:
                    # No alternative available — retrying the same dead
                    # model would just reproduce the failure.
                    print(f"🛑 [CoderAgent] No alternative model available; stopping retries")
                    break

        # All attempts exhausted — write best content if we have any (better than nothing)
        # But for Python files, don't overwrite valid code with syntax-broken code
        if best_content and len(best_content) > (len(existing_code or "") if is_incremental else 0):
            if target_filename.endswith(".py"):
                try:
                    import ast
                    ast.parse(best_content)
                except SyntaxError:
                    if is_incremental and existing_code:
                        print(f"⚠️ [CoderAgent] Best content has syntax errors — keeping existing valid file")
                        return {
                            "messages": state.get("messages", []) + [AIMessage(content=f"Handoff to tester: code generation produced syntax errors. Existing {target_filename} preserved.")],
                            "next": "tester",
                            "current_model": current_model,
                        }
            print(f"⚠️ [CoderAgent] Writing best available content ({best_content_len} bytes) despite validation failure")
            return self._write_and_return(state, target_filename, best_content, current_model)

        if is_incremental and existing_code:
            print(f"⚠️ [CoderAgent] Keeping existing file (all attempts failed)")
            summary = f"Handoff to tester: attempted to fix {target_filename} but all generation attempts failed. Existing file preserved."
            return {
                "messages": state.get("messages", []) + [AIMessage(content=summary)],
                "next": "tester",
                "current_model": current_model,
            }

        summary = f"Handoff to tester: FAILED to generate valid code for {target_filename}."
        print(f"❌ [CoderAgent] No valid content generated for {target_filename}")
        if self.signal_bus:
            from src.types.signals import AgentSignal
            self.signal_bus.emit(AgentSignal(
                signal_type="systemic_gap",
                severity="medium",
                source_agent="coder",
                title=f"Code generation failed for {target_filename}",
                description=f"All {max_gen_attempts} generation attempts failed for '{user_request[:80]}'. Model: {current_model or 'default'}.",
                context={"filename": target_filename, "model": current_model, "user_request": user_request[:200]},
                suggested_fix="Check model availability and escalation chain in config/model_selector.yaml",
                task_id=state.get("task_id", ""),
            ))
        return {
            "messages": state.get("messages", []) + [AIMessage(content=summary)],
            "next": "tester",
            "current_model": current_model,
        }

    def _try_execute_script(self, script_path: str, working_dir: str) -> dict:
        """Execute a generated Python script to produce output artifacts (PDF, images, etc.).
        Returns dict with 'artifacts' (list of paths) and 'error' (str or None).
        Respects proactivity level."""
        import subprocess, os

        # Check proactivity — level 0 skips execution
        proactivity = 2  # default: auto-execute
        try:
            proactivity = int(self.memory.get("proactivity", 2))
        except Exception:
            pass
        if proactivity < 1:
            print(f"⏭️ [CoderAgent] Skipping execution (proactivity={proactivity})")
            return {"artifacts": [], "error": None}

        # Snapshot files before execution
        work_dir = Path(working_dir)
        before = set(f.name for f in work_dir.iterdir() if f.is_file()) if work_dir.exists() else set()

        print(f"▶️ [CoderAgent] Executing {script_path}...")
        exec_error = None
        try:
            import sys
            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True, text=True,
                timeout=60,
                cwd=str(work_dir),
            )
            if proc.returncode == 0:
                print(f"  ✅ Script executed successfully")
                if proc.stdout.strip():
                    print(f"  stdout: {proc.stdout.strip()[:200]}")
            else:
                exec_error = proc.stderr.strip()[:500] or f"Script exited with code {proc.returncode}"
                print(f"  ⚠️ Script exited with code {proc.returncode}")
                if proc.stderr.strip():
                    print(f"  stderr: {proc.stderr.strip()[:300]}")
        except subprocess.TimeoutExpired:
            exec_error = "Script timed out after 60s"
            print(f"  ⚠️ {exec_error}")
        except Exception as e:
            exec_error = str(e)
            print(f"  ⚠️ Execution error: {e}")

        # Diff files after execution to find produced artifacts
        after = set(f.name for f in work_dir.iterdir() if f.is_file()) if work_dir.exists() else set()
        new_files = after - before
        artifacts = []
        for name in sorted(new_files):
            full_path = str(work_dir / name)
            size = os.path.getsize(full_path)
            print(f"  📄 Produced: {name} ({size} bytes)")
            artifacts.append(full_path)

        if not artifacts:
            # Check if the script wrote to the current working directory instead
            for ext in (".pdf", ".png", ".jpg", ".svg", ".csv", ".xlsx", ".html"):
                for f in Path(".").glob(f"*{ext}"):
                    if f.is_file() and f.stat().st_mtime > (os.path.getmtime(script_path) - 1):
                        # Move artifact to working_dir
                        dest = work_dir / f.name
                        f.rename(dest)
                        print(f"  📄 Produced (moved from cwd): {f.name} ({dest.stat().st_size} bytes)")
                        artifacts.append(str(dest))

        return {"artifacts": artifacts, "error": exec_error}

    def _try_compile_latex(self, tex_path: str, working_dir: str) -> dict:
        """Compile a .tex file to PDF using pdflatex.
        Runs pdflatex twice (for cross-references). Returns dict with 'artifacts' and 'error'."""
        import subprocess, os, shutil

        pdflatex = shutil.which("pdflatex")
        if not pdflatex:
            # Check common macOS TeX Live locations
            for candidate in ("/Library/TeX/texbin/pdflatex", "/usr/local/texlive/2026/bin/universal-darwin/pdflatex"):
                if os.path.isfile(candidate):
                    pdflatex = candidate
                    break
            else:
                msg = "pdflatex not found. Install basictex: brew install --cask basictex"
                print(f"  ⚠️ {msg}")
                return {"artifacts": [], "error": msg}

        work_dir = Path(working_dir)
        tex_file = Path(tex_path)
        pdf_name = tex_file.stem + ".pdf"

        print(f"▶️ [CoderAgent] Compiling {tex_file.name} with pdflatex...")
        compile_error = None
        # Run pdflatex twice for cross-references and TOC
        for pass_num in (1, 2):
            try:
                proc = subprocess.run(
                    [pdflatex, "-interaction=nonstopmode", tex_file.name],
                    capture_output=True, text=True,
                    timeout=60,
                    cwd=str(work_dir),
                )
                if proc.returncode != 0:
                    # Extract the actual error from pdflatex output
                    err_lines = [l for l in proc.stdout.split("\n") if l.startswith("!")]
                    compile_error = "\n".join(err_lines[:5]) if err_lines else proc.stdout[-500:]
                    print(f"  ⚠️ pdflatex pass {pass_num} failed (exit {proc.returncode})")
                    break
                else:
                    if pass_num == 2:
                        print(f"  ✅ pdflatex compiled successfully (2 passes)")
            except subprocess.TimeoutExpired:
                compile_error = "pdflatex timed out after 60s"
                print(f"  ⚠️ {compile_error}")
                break
            except Exception as e:
                compile_error = str(e)
                print(f"  ⚠️ Compilation error: {e}")
                break

        # Check for produced PDF
        artifacts = []
        pdf_path = work_dir / pdf_name
        if pdf_path.is_file():
            print(f"  📄 Produced: {pdf_name} ({pdf_path.stat().st_size} bytes)")
            artifacts.append(str(pdf_path))

        # Clean up auxiliary files
        for ext in (".aux", ".log", ".out", ".toc", ".nav", ".snm", ".vrb"):
            aux = work_dir / (tex_file.stem + ext)
            if aux.is_file():
                aux.unlink()

        return {"artifacts": artifacts, "error": compile_error}

    def _write_and_return(self, state: AgentState, target_filename: str, content: str, current_model: str = "") -> dict:
        """Write content to versioned subfolder, commit, and return success.

        If state["target_mode"] == "in_place", the write is redirected
        to an absolute repo-relative path instead of out/{slug}/v{N}/,
        and the sandbox-specific steps (symlink refresh, dependency
        auto-install, script auto-execution) are skipped. The commit
        in that case is deferred to the pipeline orchestrator, which
        uses SelfModifySession to gate on tester success.

        If state["workspace_root"] is set, the session is bound to a
        Workspace and the coder writes inside that workspace's
        isolated worktree. Same deferred-commit discipline as in_place
        but without the allowlist requirement — the coder is free to
        write any file, and each write is recorded in touched_files
        so the workspace session stages them at commit time.
        """
        if state.get("target_mode") == "in_place":
            return self._write_in_place_and_return(
                state, target_filename, content, current_model)
        if state.get("workspace_root"):
            return self._write_workspace_and_return(
                state, target_filename, content, current_model)
        task_slug = state.get("task_slug", "")
        sub_project = state.get("sub_project") or None
        version = (state.get("output_version") or 0) + 1
        from src.skills.slug_resolver import versioned_dir as _versioned_dir, project_dir as _project_dir
        try:
            if task_slug:
                version_dir = _versioned_dir(task_slug, sub_project, version)
            else:
                version_dir = "out"
            output_path = self.file_skill.write_file(filename=target_filename, content=content, directory=version_dir)
            # Auto-install missing dependencies for Python files
            dep_result = {"installed": [], "failed": []}
            if target_filename.endswith(".py"):
                from src.skills.dependency_skill import get_dependency_skill
                dep_result = get_dependency_skill().resolve_and_install(content)
                if dep_result["installed"]:
                    print(f"📦 [CoderAgent] Installed: {dep_result['installed']}")
                if dep_result["failed"]:
                    print(f"⚠️ [CoderAgent] Failed to install: {dep_result['failed']}")
                    if self.signal_bus:
                        from src.types.signals import AgentSignal
                        self.signal_bus.emit(AgentSignal(
                            signal_type="missing_dependency",
                            severity="high",
                            source_agent="coder",
                            title=f"Failed to install: {', '.join(dep_result['failed'])}",
                            description=f"CoderAgent generated code requiring {dep_result['failed']} but pip install failed.",
                            context={"filename": target_filename, "failed_packages": dep_result["failed"]},
                            suggested_fix=f"Manually install: pip install {' '.join(dep_result['failed'])}",
                            task_id=state.get("task_id", ""),
                        ))
            # Auto-execute Python scripts to produce artifacts (PDF, images, etc.)
            # Gated by proactivity: level 2 = auto, level 1 = run + report, level 0 = skip
            # Skip execution for intermediate build steps (script is incomplete until final step)
            exec_result = {"artifacts": [], "error": None}
            _has_dep_failures = target_filename.endswith(".py") and dep_result.get("failed", [])
            build_steps = state.get("build_steps") or []
            step_idx = state.get("current_step_index") or 0
            is_final_step = not build_steps or step_idx >= len(build_steps) - 1
            if target_filename.endswith(".py") and not _has_dep_failures and is_final_step:
                exec_result = self._try_execute_script(output_path, version_dir)
            elif target_filename.endswith(".tex") and is_final_step:
                user_query = state.get("user_query", "").lower()
                if "pdf" in user_query or "output a pdf" in user_query or "produce a pdf" in user_query:
                    print(f"📄 [CoderAgent] LaTeX source ready — compiling to PDF (user requested PDF output)")
                    exec_result = self._try_compile_latex(output_path, version_dir)
                else:
                    print(f"📄 [CoderAgent] LaTeX source ready — skipping pdflatex (UI viewer handles .tex directly)")
            elif not is_final_step:
                print(f"⏭️ [CoderAgent] Skipping execution (build step {step_idx + 1}/{len(build_steps)}, not final)")
            exec_artifacts = exec_result["artifacts"]

            # Update root symlink: out/{slug}/{sub?}/{file} → v{N}/{file}
            # With sub_project set, the symlink and version dir both
            # live under out/<slug>/<sub>/, so the relative target
            # below (`v{N}/{file}`) still resolves correctly.
            if task_slug:
                project_root = Path(_project_dir(task_slug, sub_project))
                root_link = project_root / target_filename
                relative_target = Path(f"v{version}/{target_filename}")
                if root_link.is_symlink() or root_link.exists():
                    root_link.unlink()
                root_link.symlink_to(relative_target)
                print(f"🔗 [CoderAgent] {root_link} → {relative_target}")
                # Also symlink any produced artifacts
                for artifact in exec_artifacts:
                    art_name = Path(artifact).name
                    art_link = project_root / art_name
                    art_target = Path(f"v{version}/{art_name}")
                    if art_link.is_symlink() or art_link.exists():
                        art_link.unlink()
                    art_link.symlink_to(art_target)
            if task_slug:
                git_commit(
                    f"{self.config['commit_message_prefix']} {target_filename}",
                    paths=[f"{_project_dir(task_slug, sub_project)}/"],
                )
            else:
                print(f"⚠️ [CoderAgent] Sandbox write has no task_slug — skipping commit to avoid sweeping unrelated edits")
            artifact_names = [Path(a).name for a in exec_artifacts]
            artifacts_msg = f" → produced: {', '.join(artifact_names)}" if artifact_names else ""
            exec_error_msg = ""
            if exec_result["error"]:
                exec_error_msg = f"\nSCRIPT EXECUTION ERROR: {exec_result['error']}"
            print(f"✅ [CoderAgent] Wrote v{version}/{target_filename} → {output_path} ({len(content)} chars){artifacts_msg}")
            summary = f"Handoff to tester: wrote {target_filename} v{version} ({len(content)} chars).{artifacts_msg}{exec_error_msg}"
        except Exception as e:
            print(f"❌ [CoderAgent] Write failed: {e}")
            summary = f"Handoff to tester: FAILED to write {target_filename}: {e}"
            artifact_names = []
        self.memory.add_message(AIMessage(content=summary))
        result = {
            "messages": state.get("messages", []) + [AIMessage(content=summary)],
            "next": "tester",
            "output_version": version,
            "produced_artifacts": artifact_names,
            "source_code": content if not target_filename.endswith((".html", ".htm")) else None,
        }
        if current_model:
            result["current_model"] = current_model
        return result

    def _write_in_place_and_return(self, state: AgentState,
                                     target_filename: str, content: str,
                                     current_model: str = "") -> dict:
        """In-place write path for self-modify pipeline mode.

        Writes directly to `<repo_root>/<target_filename>`, enforcing
        the target_files allowlist. Skips all sandbox-specific
        post-write steps (symlink updates, dependency install,
        auto-execution, LaTeX compile). The git commit is deferred —
        the pipeline orchestrator handles it via SelfModifySession
        after the tester node reports success.
        """
        from pathlib import Path as _P
        allowlist = state.get("target_files") or []

        # Normalize the target to a repo-relative path. The
        # target_filename for in_place runs SHOULD be a repo-relative
        # path like "src/transformers/dsl.py". Reject anything that
        # tries to escape the allowlist.
        if not allowlist:
            msg = (
                "in_place write rejected: target_files allowlist is "
                "empty (self-modify runs must declare their allowlist "
                "via the FILES: prompt suffix)")
            print(f"🔓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        if target_filename not in allowlist:
            msg = (
                f"in_place write rejected: {target_filename!r} is not "
                f"in the target_files allowlist {allowlist}")
            print(f"🔓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        worktree = state.get("self_modify_worktree")
        if worktree:
            root = _P(worktree)
        else:
            # Fallback path is unsafe (modifies main working tree).
            # Emit a clear warning so the caller notices.
            root = _P(__file__).resolve().parent.parent.parent
            print(
                f"⚠️ [CoderAgent] in_place write has no worktree — "
                f"falling back to project root (UNSAFE, main repo)")
        abs_path = root / target_filename
        if not abs_path.parent.exists():
            # Don't auto-create directories — the allowlist should
            # point at existing files in the project.
            msg = (
                f"in_place write rejected: parent dir does not exist "
                f"for {target_filename}")
            print(f"🔓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        try:
            abs_path.write_text(content, encoding="utf-8")
        except Exception as e:
            msg = f"in_place write failed for {target_filename}: {e}"
            print(f"🔓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        print(
            f"🔓 [CoderAgent] in_place wrote {target_filename} "
            f"({len(content)} chars) → {abs_path}")

        summary = (
            f"Handoff to tester: in_place write to {target_filename} "
            f"({len(content)} chars). Allowlist: {allowlist}")
        self.memory.add_message(AIMessage(content=summary))
        result = {
            "messages": state.get("messages", []) + [
                AIMessage(content=summary)],
            "next": "tester",
            "output_version": state.get("output_version") or 0,
            "produced_artifacts": [],
            "source_code": content,
            # Forward the self-modify fields explicitly so LangGraph
            # doesn't drop them on the coder-to-tester hop.
            "target_mode": "in_place",
            "target_files": allowlist,
            "self_modify_worktree": state.get("self_modify_worktree"),
        }
        if current_model:
            result["current_model"] = current_model
        return result


    def _write_workspace_and_return(self, state: AgentState,
                                      target_filename: str, content: str,
                                      current_model: str = "") -> dict:
        """Workspace-mode write path.

        Writes directly to `<workspace_root>/<target_filename>` where
        workspace_root is the absolute path to the task's dedicated
        worktree (created by the runtime wrapper via WorkspaceSession).
        Unlike in_place mode, there is no allowlist — the coder is
        trusted to pick paths; every write is recorded in
        state["touched_files"] so the runtime can stage them at commit.

        Parent directories are created on demand because workspace
        tasks routinely add new files, unlike self_modify which edits
        only a pre-declared set.
        """
        from pathlib import Path as _P
        from langchain_core.messages import AIMessage

        worktree = state.get("workspace_root")
        if not worktree:
            # Caller error — the dispatcher should have set this.
            msg = (
                "workspace write rejected: state['workspace_root'] is "
                "empty. The runtime dispatch path must open a "
                "WorkspaceSession before invoking the coder.")
            print(f"🪓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        # Normalize target path. Reject absolute paths and any
        # traversal attempt that would escape the worktree.
        rel = target_filename.lstrip("/")
        abs_path = (_P(worktree) / rel).resolve()
        try:
            abs_path.relative_to(_P(worktree).resolve())
        except ValueError:
            msg = (
                f"workspace write rejected: {target_filename!r} "
                f"resolves outside the worktree root {worktree}")
            print(f"🪓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        # Workspace mode DOES allow creating new files, so auto-create
        # parent directories.
        try:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_text(content, encoding="utf-8")
        except Exception as e:
            msg = f"workspace write failed for {target_filename}: {e}"
            print(f"🪓 [CoderAgent] {msg}")
            return {
                "messages": state.get("messages", []) + [
                    AIMessage(content=f"Handoff to tester: FAILED — {msg}")],
                "next": "tester",
                "output_version": state.get("output_version") or 0,
                "produced_artifacts": [],
                "source_code": None,
            }

        print(
            f"🪓 [CoderAgent] workspace wrote {target_filename} "
            f"({len(content)} chars) → {abs_path}")

        # Record the touched file so the runtime's commit stage can
        # stage it. touched_files is propagated back through node
        # results via _carry_preferences.
        touched = list(state.get("touched_files") or [])
        if rel not in touched:
            touched.append(rel)

        summary = (
            f"Handoff to tester: workspace write to {target_filename} "
            f"({len(content)} chars). Worktree: {worktree}")
        self.memory.add_message(AIMessage(content=summary))
        result = {
            "messages": state.get("messages", []) + [
                AIMessage(content=summary)],
            "next": "tester",
            "output_version": (state.get("output_version") or 0) + 1,
            "produced_artifacts": [],
            "source_code": content,
            "workspace_id": state.get("workspace_id"),
            "workspace_root": worktree,
            "touched_files": touched,
        }
        if current_model:
            result["current_model"] = current_model
        return result


# Project-specific imports (kept for fallback)
try:
    from src.llm_provider import get_llm
    from src.tools import ALL_TOOLS
except ImportError:
    ALL_TOOLS = []
    def get_llm():
        raise RuntimeError("get_llm not available")
