# src/utils/llm_utils.py
"""Shared LLM utilities — safe invocation with timeout, complexity classification, token estimation."""
import concurrent.futures
import contextvars


def extract_token_usage(response) -> dict:
    """Pull token usage from a provider response object (focus_019 inc.1).

    Walks the three shapes Foci's provider fleet returns:

      - Anthropic LangChain wrappers expose `.usage_metadata` =
        {input_tokens, output_tokens, total_tokens}.
      - OpenAI / Groq / Cerebras wrappers expose `response_metadata.
        token_usage` = {prompt_tokens, completion_tokens, total_tokens}.
      - Some providers (Ollama, mock) expose neither; fall back to
        zeros rather than raising.

    Returns {prompt, completion, total}. Never raises — an unknown
    shape degrades to zeros so the accumulator path can't break the
    pipeline.
    """
    if response is None:
        return {"prompt": 0, "completion": 0, "total": 0}
    # 1) LangChain AIMessage.usage_metadata
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        p = int(usage.get("input_tokens") or 0)
        c = int(usage.get("output_tokens") or 0)
        t = int(usage.get("total_tokens") or (p + c))
        return {"prompt": p, "completion": c, "total": t}
    # 2) response_metadata.token_usage (OpenAI-style wrappers)
    meta = getattr(response, "response_metadata", None)
    if isinstance(meta, dict):
        tu = meta.get("token_usage") or meta.get("usage") or {}
        if isinstance(tu, dict) and tu:
            p = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            c = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            t = int(tu.get("total_tokens") or (p + c))
            return {"prompt": p, "completion": c, "total": t}
    # 3) Direct usage dict on dict-typed responses
    if isinstance(response, dict):
        tu = response.get("usage") or response.get("token_usage") or {}
        if isinstance(tu, dict) and tu:
            p = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            c = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            t = int(tu.get("total_tokens") or (p + c))
            return {"prompt": p, "completion": c, "total": t}
    return {"prompt": 0, "completion": 0, "total": 0}


# Known context windows by provider/model family (focus_019 inc.3 budget
# meter). Unknown → no percent-fill shown; raw token count only.
KNOWN_CONTEXT_WINDOWS = {
    # Anthropic Claude
    "claude-sonnet-4": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-haiku": 200_000,
    # Groq
    "llama-3.3-70b-versatile": 128_000,
    "llama-3.1-70b": 128_000,
    # Cerebras
    "llama3.3-70b": 128_000,
    # Google
    "gemini-1.5-pro": 1_000_000,
    "gemini-1.5-flash": 1_000_000,
    "gemini-2.0-flash": 1_000_000,
    # OpenRouter passes through — pick a sensible default
    "deepseek": 64_000,
    "qwen3": 32_000,
    # Ollama (local) — effectively the model default; varies widely
}


def accumulate_token_usage(response, model_name: str = "") -> dict:
    """Extract + accumulate token counts from `response` into SimpleMemory.

    Returns the usage dict for the caller's telemetry / events. Never
    raises. If SimpleMemory is unreachable the call is a no-op — the
    caller's pipeline must not depend on this working.
    """
    usage = extract_token_usage(response)
    if not usage.get("total"):
        return usage
    try:
        from src.memory.simple_memory import get_memory
        mem = get_memory()
        current = mem.get("llm_stats", {}) or {}
        prev_total = int(current.get("total_tokens") or 0)
        new_stats = {
            "calls": int(current.get("calls") or 0) + 1,
            "model": model_name or current.get("model", ""),
            "total_tokens": prev_total + int(usage["total"]),
            "last_prompt_tokens": int(usage.get("prompt") or 0),
            "last_completion_tokens": int(usage.get("completion") or 0),
        }
        mem.set("llm_stats", new_stats)
    except Exception:
        pass
    return usage


def accumulate_planner_timing(
    total_ms: float,
    llm_ms: float,
    voice: str = "none",
    streamed: bool = False,
    prompt_tokens_approx: int = 0,
) -> dict:
    """Accumulate a single Loki-planner call's wall-clock timing into
    SimpleMemory under the ``planner_timing`` key.

    Mirrors ``accumulate_token_usage`` — the StatusLine / analyst agent
    can read the rolling totals to answer voice-mechanism tradeoff
    questions (does persona injection or a post-hoc critic add
    noticeable latency?) without grepping logs. Never raises; a missing
    SimpleMemory is a silent no-op.
    """
    try:
        from src.memory.simple_memory import get_memory
        mem = get_memory()
        current = mem.get("planner_timing", {}) or {}
        calls = int(current.get("calls") or 0) + 1
        total_sum = float(current.get("total_ms_sum") or 0.0) + float(total_ms)
        llm_sum = float(current.get("llm_ms_sum") or 0.0) + float(llm_ms)
        new_stats = {
            "calls": calls,
            "total_ms_sum": total_sum,
            "llm_ms_sum": llm_sum,
            "avg_total_ms": total_sum / calls,
            "avg_llm_ms": llm_sum / calls,
            "last_total_ms": float(total_ms),
            "last_llm_ms": float(llm_ms),
            "last_voice": voice,
            "last_streamed": bool(streamed),
            "last_prompt_tokens_approx": int(prompt_tokens_approx),
        }
        mem.set("planner_timing", new_stats)
        return new_stats
    except Exception:
        return {}


def context_window_for(model_name: str) -> int:
    """Return the known context window for a model, or 0 when unknown.

    Matches on substring to tolerate versioned names like
    'claude-sonnet-4-20250514'.
    """
    if not model_name:
        return 0
    name = model_name.lower()
    for key, window in KNOWN_CONTEXT_WINDOWS.items():
        if key in name:
            return window
    return 0


def estimate_tokens(messages) -> int:
    """Rough token estimate: ~4 chars per token for English text.
    Works with LangChain message lists, plain strings, or any iterable."""
    if not messages:
        return 100
    if isinstance(messages, str):
        return max(len(messages) // 4, 100)
    total_chars = sum(len(getattr(m, 'content', str(m)) or '') for m in messages)
    return max(total_chars // 4, 100)


def safe_invoke(invocable, input_arg, timeout_seconds: int = 60):
    """Invoke an LLM or chain with a hard timeout.

    Works with any object that has an .invoke() method:
    - llm.invoke(messages)
    - chain.invoke({})

    Each call creates its own ThreadPoolExecutor (thread-safe for concurrent pipelines).
    Returns the response or raises TimeoutError.

    focus_024 inc.1 — every successful invocation is threaded through
    accumulate_token_usage so cumulative token totals reflect ALL agent
    LLM calls, not just loki_planner. Extraction failures are silent
    no-ops (proven safe in focus_019 tests).
    """
    # ThreadPoolExecutor workers start with an empty contextvars frame,
    # so call_context(caller=…) set by the submitting thread would be
    # lost and provider_call events emitted from inside invocable.invoke
    # would carry caller=None. Copy the parent context per submit — same
    # pattern as _race_providers in llm_provider.py.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        worker_ctx = contextvars.copy_context()
        future = pool.submit(worker_ctx.run, invocable.invoke, input_arg)
        try:
            response = future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"LLM invoke timed out after {timeout_seconds}s")
    try:
        # For chains, .invoke() returns a dict whose keys depend on the
        # chain's output shape — scan for a plausible response object.
        candidate = response
        if isinstance(candidate, dict):
            for key in ("response", "output", "result", "text", "message"):
                v = candidate.get(key)
                if v is not None and (
                    hasattr(v, "usage_metadata")
                    or hasattr(v, "response_metadata")
                ):
                    candidate = v
                    break
        model_name = (
            getattr(invocable, "model_name", "")
            or getattr(invocable, "model", "")
            or getattr(getattr(invocable, "llm", None), "model_name", "")
            or ""
        )
        accumulate_token_usage(candidate, model_name=str(model_name))
    except Exception:
        pass
    return response


_EXTENSION_PROMPT = """What SOURCE CODE file extension should be used for this programming task?
Reply with ONLY the extension including the dot (e.g. .py, .html, .rs, .lisp, .asm).
IMPORTANT: Always reply with a SOURCE CODE extension, never a data/media format
like .wav, .mp3, .png, .jpg, .csv, .json, .pdf, .xml, .zip, .bin, etc.
If the task is about building something that handles audio/images/data, the
output is still source code — reply with the language extension (.py, .html, etc.).
If no specific language is mentioned, reply with .py

Task: {query}"""

# Extensions that are valid source code / markup — anything outside this set
# returned by the LLM fallback is rejected. Keeps data/media formats
# (.wav, .mp3, .png, .jpg, .csv, .json, .pdf, .xml, .zip, etc.) from
# poisoning the output filename.
_SOURCE_CODE_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".htm", ".css",
    ".rb", ".rs", ".go", ".java", ".kt", ".scala", ".c", ".cpp",
    ".h", ".cs", ".swift", ".m", ".r", ".jl", ".lua", ".pl",
    ".php", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".sql", ".tex", ".md", ".svelte", ".vue", ".asm", ".s",
    ".zig", ".nim", ".ex", ".exs", ".erl", ".hs", ".ml", ".ocaml",
    ".lisp", ".clj", ".cljs", ".elm", ".dart", ".v", ".vhdl",
    ".toml", ".yaml", ".yml",
})


def is_source_extension(ext: str) -> bool:
    """Return True if ext is a known source-code / markup extension."""
    return ext.lower() in _SOURCE_CODE_EXTENSIONS


def infer_extension(
    llm,
    query: str,
    timeout_seconds: int = 10,
    existing_extension: str | None = None,
) -> str | None:
    """Fast LLM-based file extension inference. Returns extension (e.g. '.rs')
    or None on timeout/error. Rejects non-source-code extensions.

    When ``existing_extension`` is provided and is a known source-code
    extension, it is returned immediately without invoking the LLM. This
    is the authoritative signal for an extend/update task: the pipeline
    has already committed to a language/extension on disk, and keyword
    heuristics on the follow-up prompt must not override it. (Regression:
    a "Update X.html to add a counter and break timer" prompt previously
    got re-inferred as Go because the inferrer never saw the prior file.)
    """
    if existing_extension:
        ext = existing_extension.lower()
        if is_source_extension(ext):
            return ext
        print(f"⚠️ [infer_extension] existing_extension '{existing_extension}' "
              f"is not a known source extension — ignoring override")
    try:
        # 800-char window (was 200) — long prompts can bury the explicit
        # output-format instruction ("single self-contained HTML file",
        # "save to .html") past the 200-char cliff while the first chunk is
        # dense with rendering-library names like "LaTeX" / "MathJax" that
        # bias the LLM toward the wrong extension.
        prompt = _EXTENSION_PROMPT.format(query=query[:800])
        response = safe_invoke(llm, prompt, timeout_seconds=timeout_seconds)
        raw = response.content.strip().lower().strip('"\'`')
        # Extract the first token that looks like an extension
        import re
        match = re.search(r'(\.\w{1,10})', raw)
        if match:
            ext = match.group(1)
            if is_source_extension(ext):
                return ext
            print(f"⚠️ [infer_extension] LLM returned non-source extension "
                  f"'{ext}' for query — rejecting, will default to .py")
            return None
    except Exception:
        pass
    return None


_COMPLEXITY_PROMPT = """Classify this coding task as "simple" or "complex".
Simple = single-file, <50 lines, standard library only, well-known pattern, no external APIs.
Complex = multi-file, needs research, external APIs, advanced algorithms, or unfamiliar domains.
Reply with ONLY one word: simple or complex

Task: {query}"""


def classify_complexity(llm, query: str, timeout_seconds: int = 10) -> bool:
    """Fast LLM-based complexity assessment. Returns True if complex, False if simple.

    On timeout or any error, defaults to False (simple) so the pipeline takes
    the fast path rather than hanging.
    """
    try:
        prompt = _COMPLEXITY_PROMPT.format(query=query[:200])
        response = safe_invoke(llm, prompt, timeout_seconds=timeout_seconds)
        answer = response.content.strip().lower().rstrip(".")
        is_complex = "complex" in answer
        return is_complex
    except Exception:
        return False
