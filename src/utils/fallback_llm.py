"""FallbackLLM — LangChain-compatible wrapper that transparently
promotes to a secondary provider when the primary hits a rate limit
(HTTP 429 or provider-specific usage-limit errors).

Motivation: the existing LLMProvider singleton picks ONE provider at
init time (Groq → Anthropic → Cerebras → …). If that one hits a 429
mid-sweep, every subsequent call fails with parse_error because there
is no runtime failover. This wrapper fills that gap and plugs into
the rest of the sophisticated LLM management already in the pipeline:

  * Provider list comes from the pre-warmed pool in
    src/runtime/llm_provider.py:_get_provider_pool() — same source of
    truth as the rest of the system. Primary is the caller's LLM.
  * Circuit breaker integration: on success/failure, we notify
    ProviderHealthRegistry so decisions made elsewhere (load spread,
    "is this provider still available?") stay consistent.
  * Providers the registry flags as unavailable are SKIPPED without
    attempting a call.
  * Successful fallback promotes the winner to active so we don't
    re-probe a rate-limited primary on every request.

The surface is `.invoke(prompt)` and `.model` — same as any
LangChain chat model, so it drops into existing call sites (learner
iterative solver, store.llm_call's cache key derivation) unchanged.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


_RATE_LIMIT_PATTERNS = (
    re.compile(r"\b429\b"),
    re.compile(r"rate[ _-]?limit", re.IGNORECASE),
    re.compile(r"usage limit", re.IGNORECASE),
    re.compile(r"quota (exceeded|exhausted)", re.IGNORECASE),
    re.compile(r"too many requests", re.IGNORECASE),
)


def _is_rate_limit_error(exc: BaseException) -> bool:
    """True if the exception text matches a rate-limit signature."""
    msg = str(exc)
    return any(pat.search(msg) for pat in _RATE_LIMIT_PATTERNS)


# Header names we consider interesting when a 429 fires. Order matters
# for display — most-informative first.
_RATE_LIMIT_HEADERS = (
    "retry-after",
    "x-ratelimit-reset",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "x-ratelimit-remaining",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-limit",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-requests-remaining",
    "anthropic-ratelimit-tokens-reset",
    "anthropic-ratelimit-tokens-remaining",
)


def _headers_from(exc: BaseException) -> Optional[Dict[str, str]]:
    """Walk the common paths exceptions from LLM client libraries use to
    surface HTTP response headers, and return a case-insensitive dict.

    Returns None when no headers are discoverable — that's typical for
    Ollama's exceptions, which just wrap the response body as a string.
    """
    candidates = []

    # OpenAI-style / Anthropic-style: exc.response with .headers
    response = getattr(exc, "response", None)
    if response is not None:
        h = getattr(response, "headers", None)
        if h is not None:
            candidates.append(h)

    # Some libraries expose headers directly on the exception
    direct = getattr(exc, "headers", None)
    if direct is not None:
        candidates.append(direct)

    # httpx sometimes nests the response under `exc.response.response`
    if response is not None:
        inner = getattr(response, "response", None)
        if inner is not None:
            h = getattr(inner, "headers", None)
            if h is not None:
                candidates.append(h)

    for h in candidates:
        try:
            # dict-like objects (requests.structures.CaseInsensitiveDict,
            # httpx.Headers, plain dict) all support .items() or iteration.
            items = h.items() if hasattr(h, "items") else list(h)
            return {str(k).lower(): str(v) for k, v in items}
        except Exception:
            continue
    return None


def _extract_rate_limit_info(exc: BaseException
                               ) -> Optional[Dict[str, str]]:
    """Return a dict of rate-limit-ish headers from a 429 exception, or
    None when nothing is available. Keys are lowercased."""
    headers = _headers_from(exc)
    if not headers:
        return None
    found: Dict[str, str] = {}
    for name in _RATE_LIMIT_HEADERS:
        if name in headers:
            found[name] = headers[name]
    return found or None


def _format_reset_ts(ts: float) -> str:
    """'HH:MM:SS UTC (Mon)' for a unix epoch timestamp."""
    dt = datetime.fromtimestamp(ts, timezone.utc)
    return dt.strftime("%H:%M:%S UTC %a %Y-%m-%d")


def _format_rate_limit_info(info: Dict[str, str]) -> str:
    """Compact one-line display of rate-limit headers.

    Enriches timestamp-style fields (retry-after seconds, reset unix
    epoch) with a human-readable 'reset at HH:MM:SS UTC' hint when we
    can parse them.
    """
    parts: List[str] = []
    now = time.time()
    for key, raw in info.items():
        extra = ""
        try:
            val_float = float(raw)
            # retry-after: seconds from now (RFC 7231)
            if key == "retry-after" and val_float > 0:
                extra = " → reset at " + _format_reset_ts(now + val_float)
            # x-ratelimit-reset: may be unix epoch OR seconds-from-now
            # depending on provider. Treat 1e9+ as epoch, else seconds.
            elif "reset" in key and val_float > 0:
                ts = (val_float if val_float > 1_000_000_000
                      else now + val_float)
                extra = " → reset at " + _format_reset_ts(ts)
        except (ValueError, TypeError):
            pass
        parts.append(f"{key}={raw}{extra}")
    return "  ".join(parts)


def _provider_display(name: str, llm: Any) -> str:
    """'<registry_name> <model>' when both are known, else whichever exists."""
    model = (getattr(llm, "model", None)
             or getattr(llm, "model_name", None)
             or llm.__class__.__name__)
    if name and name != model:
        return f"{name} ({model})"
    return str(model)


class FallbackLLM:
    """Wraps an ordered list of (name, llm) pairs.

    The first pair is the primary; the rest are fallbacks tried in
    order on rate-limit errors. Once a fallback succeeds, it is
    promoted to active so subsequent calls hit it first.

    Args:
      providers: List of (provider_name, llm) tuples. `provider_name`
        is the identifier the health registry uses (e.g. "groq",
        "cerebras"); `llm` is a LangChain-compatible object with
        `.invoke()` and `.model` / `.model_name`.
      health_registry: Optional ProviderHealthRegistry instance. If
        provided, success/rate-limit events are recorded so the
        broader pipeline's circuit-breaker logic stays in sync. When
        a provider's `.is_available(name)` returns False, it is
        skipped without an invoke attempt.
    """

    def __init__(self,
                  providers: List[Tuple[str, Any]],
                  health_registry: Any = None) -> None:
        if not providers:
            raise ValueError("FallbackLLM: at least one provider required")
        self._providers: List[Tuple[str, Any]] = list(providers)
        self._active_idx = 0
        self._health = health_registry
        # Most recent rate-limit observation. Populated on every 429 we
        # catch — useful for answering "when does the quota reset?"
        # programmatically.
        self._last_rate_limit_info: Optional[Dict[str, Any]] = None

    # --- LangChain-compatible surface --------------------------------

    @property
    def model(self) -> str:
        """Return the currently-active provider's model identifier so
        cache keys reflect which provider served the response."""
        _, llm = self._providers[self._active_idx]
        return (getattr(llm, "model", None)
                or getattr(llm, "model_name", None)
                or llm.__class__.__name__)

    def invoke(self, prompt: Any, **kwargs: Any) -> Any:
        """Try active provider, then each remaining on rate-limit.

        Skips providers the health registry marks unavailable.
        """
        last_err: BaseException | None = None
        start = self._active_idx
        order = (list(range(start, len(self._providers)))
                 + list(range(0, start)))

        for idx in order:
            name, provider = self._providers[idx]
            if self._health is not None:
                try:
                    if not self._health.is_available(name):
                        # Circuit breaker open — skip without calling
                        continue
                except Exception:
                    pass  # registry API mismatch → don't block call

            t0 = time.time()
            try:
                result = provider.invoke(prompt, **kwargs)
            except Exception as exc:
                latency_ms = (time.time() - t0) * 1000
                if _is_rate_limit_error(exc):
                    last_err = exc
                    info = _extract_rate_limit_info(exc)
                    self._record_failure(name, "rate_limit")
                    # Stash the most recent rate-limit info so callers
                    # can introspect "when does the quota reset?"
                    self._last_rate_limit_info = {
                        "provider": name,
                        "info": info,
                        "at": time.time(),
                    }
                    if idx == self._active_idx:
                        display = _provider_display(name, provider)
                        print(f"⚠️ [FallbackLLM] {display} "
                              f"rate-limited — trying fallback")
                        if info:
                            print(f"   {_format_rate_limit_info(info)}")
                    continue
                # Non-rate-limit error: record as generic failure and
                # propagate (don't silently swap models).
                self._record_failure(name, "error")
                raise

            # Success.
            latency_ms = (time.time() - t0) * 1000
            self._record_success(name, latency_ms)
            if idx != self._active_idx:
                old_name, old_llm = self._providers[self._active_idx]
                new_name, new_llm = self._providers[idx]
                print(f"✅ [FallbackLLM] promoted "
                      f"{_provider_display(old_name, old_llm)} → "
                      f"{_provider_display(new_name, new_llm)}")
                self._active_idx = idx
            return result

        # Every provider either rate-limited or was unavailable.
        if last_err is not None:
            raise last_err
        raise RuntimeError(
            "FallbackLLM: all providers marked unavailable by "
            "health registry; none attempted")

    # --- Introspection helpers --------------------------------------

    def active_provider(self) -> Any:
        return self._providers[self._active_idx][1]

    def active_name(self) -> str:
        return self._providers[self._active_idx][0]

    def providers(self) -> List[Tuple[str, Any]]:
        return list(self._providers)

    def last_rate_limit_info(self) -> Optional[Dict[str, Any]]:
        """Return info about the most recently observed 429, or None.

        Shape: {"provider": str, "info": {header: value, ...} | None,
                 "at": float unix_ts}
        """
        return self._last_rate_limit_info

    # --- Health registry helpers ------------------------------------

    def _record_success(self, name: str, latency_ms: float) -> None:
        if self._health is None:
            return
        try:
            self._health.record_success(name, latency_ms)
        except Exception:
            pass

    def _record_failure(self, name: str, error_type: str) -> None:
        if self._health is None:
            return
        try:
            self._health.record_failure(name, error_type)
        except Exception:
            pass
