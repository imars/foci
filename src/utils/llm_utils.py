# src/utils/llm_utils.py
"""Shared LLM utilities — safe invocation with timeout, complexity classification, token estimation."""
import concurrent.futures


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
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(invocable.invoke, input_arg)
        try:
            return future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"LLM invoke timed out after {timeout_seconds}s")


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


def infer_extension(llm, query: str, timeout_seconds: int = 10) -> str | None:
    """Fast LLM-based file extension inference. Returns extension (e.g. '.rs')
    or None on timeout/error. Rejects non-source-code extensions."""
    try:
        prompt = _EXTENSION_PROMPT.format(query=query[:200])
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
