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


_EXTENSION_PROMPT = """What file extension should be used for this programming task?
Reply with ONLY the extension including the dot (e.g. .py, .rs, .lisp, .asm).
If no specific language is mentioned, reply with .py

Task: {query}"""


def infer_extension(llm, query: str, timeout_seconds: int = 10) -> str | None:
    """Fast LLM-based file extension inference. Returns extension (e.g. '.rs')
    or None on timeout/error."""
    try:
        prompt = _EXTENSION_PROMPT.format(query=query[:200])
        response = safe_invoke(llm, prompt, timeout_seconds=timeout_seconds)
        raw = response.content.strip().lower().strip('"\'`')
        # Extract the first token that looks like an extension
        import re
        match = re.search(r'(\.\w{1,10})', raw)
        if match:
            return match.group(1)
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
