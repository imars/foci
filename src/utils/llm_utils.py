# src/utils/llm_utils.py
"""Shared LLM utilities — safe invocation with timeout, complexity classification."""
import concurrent.futures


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
