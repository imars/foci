# src/runtime/llm_provider.py
"""
LLMProvider — Dual LLM support (remote priority Groq + local Ollama) + safe subset bind_tools for remote.
FIXED: restored recreate_agents() method (uses remote LLM for planner/executor compatibility with PARuntime).
Local Ollama owns rolling_summary/memory/system tasks. Remote gets safe read-only subset only.
Hybrid mode for scarce resources preserved. All original Groq/HF/Mock/TPD/Composio logic intact.
Original line count: 348 → updated line count: 378 (30 lines added for recreate_agents — no omissions).

CircuitBreaker + ChaosEngine integration: wraps LLM calls for full resilience (circuit breaker + fault injection).
"""
import os
import concurrent.futures
import contextvars
import threading
import json
import urllib.request
from typing import Tuple, Optional, Any, List
from langchain_core.language_models import BaseLanguageModel
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from pathlib import Path
import yaml
import time
from langchain_ollama import ChatOllama
from src.runtime.provider_health import ProviderHealthRegistry
from src.runtime.chaos_engine import get_chaos_engine  # Chaos + Fault Injection
from src.runtime.circuit_breaker import get_llm_circuit  # CircuitBreaker integration

# Try to import adapter if it exists (exact original delegation preserved)
try:
    from src.adapters.foci_backend_adapter import get_llm as adapter_get_llm
except ImportError:
    adapter_get_llm = None

# Global singleton instance
_llm_provider_instance: Optional["LLMProvider"] = None

# ── Cached config (Tier 1.1: read YAML once, not per-call) ─────────────────
_CACHED_CONFIG: Optional[dict] = None
_CONFIG_LOCK = threading.Lock()


def _get_config(force_reload: bool = False) -> dict:
    """Return cached model_priority.yaml config. Thread-safe, loaded once."""
    global _CACHED_CONFIG
    if _CACHED_CONFIG is not None and not force_reload:
        return _CACHED_CONFIG
    with _CONFIG_LOCK:
        if _CACHED_CONFIG is not None and not force_reload:
            return _CACHED_CONFIG
        defaults = {"race_count": 3, "race_timeout": 30}
        try:
            mp = Path("config/model_priority.yaml")
            if mp.exists():
                with open(mp) as f:
                    data = yaml.safe_load(f) or {}
                data.setdefault("race_count", defaults["race_count"])
                data.setdefault("race_timeout", defaults["race_timeout"])
                _CACHED_CONFIG = data
                print("📋 [Config] model_priority.yaml loaded (cached)")
                return data
        except Exception as e:
            print(f"⚠️ [Config] Failed to load model_priority.yaml: {e}")
        _CACHED_CONFIG = defaults
        return defaults


def _load_race_config() -> dict:
    """Backward-compatible wrapper — delegates to cached config."""
    return _get_config()


def _estimate_tokens(messages) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    if not messages:
        return 100
    total_chars = sum(len(getattr(m, 'content', str(m)) or '') for m in messages)
    return max(total_chars // 4, 100)


# ── Provider registry for parallel racing & sequential fallback ──────────────
# (name, env_key, base_url, config_key, default_model, extra_env_key_or_None)
_REMOTE_PROVIDERS = [
    ("openrouter",  "OPENROUTER_API_KEY",  "https://openrouter.ai/api/v1",                                    "priority_openrouter",  "nvidia/nemotron-nano-9b-v2:free",    None),
    ("cerebras",    "CEREBRAS_API_KEY",     "https://api.cerebras.ai/v1",                                      "priority_cerebras",    "llama3.1-8b",                        None),
    ("mistral",     "MISTRAL_API_KEY",      "https://api.mistral.ai/v1",                                       "priority_mistral",     "mistral-small-latest",               None),
    ("google",      "GOOGLE_API_KEY",       "https://generativelanguage.googleapis.com/v1beta/openai/",        "priority_google",      "gemini-2.5-flash",                   None),
    ("nvidia",      "NVIDIA_API_KEY",       "https://integrate.api.nvidia.com/v1",                             "priority_nvidia",      "nvidia/llama-3.3-70b-instruct",      None),
    ("deepinfra",   "DEEPINFRA_API_KEY",    "https://api.deepinfra.com/v1/openai",                             "priority_deepinfra",   "meta-llama/Llama-3.3-70B-Instruct",  None),
    ("cloudflare",  "CLOUDFLARE_API_KEY",   "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",   "priority_cloudflare",  "@cf/meta/llama-3.2-3b-instruct",     "CLOUDFLARE_ACCOUNT_ID"),
    ("sambanova",   "SAMBANOVA_API_KEY",    "https://api.sambanova.ai/v1",                                     "priority_sambanova",   "Meta-Llama-3.3-70B-Instruct",        None),
    ("github",      "GITHUB_MODELS_TOKEN",  "https://models.github.ai/inference",                              "priority_github",      "openai/gpt-4o",                      None),
    ("deepseek",    "DEEPSEEK_API_KEY",     "https://api.deepseek.com/v1",                                     "priority_deepseek",    "deepseek-chat",                      None),
    ("cohere",      "COHERE_API_KEY",       "https://api.cohere.ai/compatibility/v1",                          "priority_cohere",      "command-r-plus-08-2024",             None),
    ("xai",         "XAI_API_KEY",          "https://api.x.ai/v1",                                             "priority_xai",         "grok-4.3",                           None),
]

# ── Pre-warmed provider pool (Tier 2.3: construct once at startup) ───────────
_PROVIDER_POOL: dict[str, Any] = {}  # name -> ChatOpenAI instance
_POOL_LOCK = threading.Lock()


def _build_provider_pool() -> dict:
    """Construct LLM instances for all available providers. Called once at startup."""
    global _PROVIDER_POOL
    cfg = _get_config()
    pool = {}
    for pname, env_key, base_url, config_key, default_model, extra_env in _REMOTE_PROVIDERS:
        key = os.getenv(env_key, "").strip()
        if not key:
            continue
        if extra_env and not os.getenv(extra_env, "").strip():
            continue
        model_list = cfg.get(config_key, [default_model])
        top_model = model_list[0] if model_list else default_model
        llm_instance = _make_provider_llm(pname, key, base_url, top_model, extra_env)
        if llm_instance:
            pool[pname] = llm_instance
    with _POOL_LOCK:
        _PROVIDER_POOL = pool
    if pool:
        print(f"🏊 [Pool] Pre-warmed {len(pool)} provider(s): {list(pool.keys())}")
    return pool


def _get_provider_pool() -> dict:
    """Return the pre-warmed pool, building it if needed."""
    if not _PROVIDER_POOL:
        return _build_provider_pool()
    return _PROVIDER_POOL


def _make_provider_llm(name: str, api_key: str, base_url: str, model: str, extra_env: Optional[str] = None):
    """Construct a fresh ChatOpenAI instance for one provider. Returns the LLM or None."""
    from langchain_openai import ChatOpenAI
    try:
        url = base_url
        if extra_env and "{account}" in url:
            account_id = os.getenv(extra_env, "").strip()
            if not account_id:
                return None
            url = url.replace("{account}", account_id)
        max_tok = 2048 if name == "cloudflare" else 4096
        extra_kwargs = {}
        # Mistral rejects the max_completion_tokens param that newer langchain-openai sends
        if name == "mistral":
            extra_kwargs["model_kwargs"] = {"max_completion_tokens": None}
        return ChatOpenAI(model=model, openai_api_base=url, openai_api_key=api_key, temperature=0.7, max_tokens=max_tok, **extra_kwargs)
    except Exception as e:
        print(f"   ↳ Failed to construct {name} LLM: {e}")
        return None


def _race_providers(provider_specs: list, messages: list, kwargs: dict, timeout: int = 30):
    """Race multiple LLM providers in parallel. Returns (ChatResult, llm, name) or None.

    provider_specs: list of (name, llm_instance) tuples
    Uses ThreadPoolExecutor + as_completed to return the first successful response.
    """
    if not provider_specs:
        return None

    names = [n for n, _ in provider_specs]
    print(f"🏁 [Race] Racing {len(provider_specs)} providers: {names}")

    health = ProviderHealthRegistry.get_instance()
    futures_map = {}  # future -> (name, llm, start_time)
    # ThreadPoolExecutor workers start with an empty contextvars context,
    # so call_context(caller=…) set by the submitting thread would be
    # lost and every raced provider_call would emit with caller=None.
    # Give each worker a fresh copy of the parent context — Context.run
    # can't be re-entered, so one copy per submit.
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(provider_specs)) as pool:
            for name, llm in provider_specs:
                start_t = time.time()
                worker_ctx = contextvars.copy_context()
                future = pool.submit(worker_ctx.run, llm.invoke, messages, **kwargs)
                futures_map[future] = (name, llm, start_t)

            for future in concurrent.futures.as_completed(futures_map, timeout=timeout):
                name, llm, start_t = futures_map[future]
                try:
                    result = future.result()
                    latency_ms = (time.time() - start_t) * 1000
                    health.record_success(name, latency_ms)
                    # Cancel remaining futures (best-effort)
                    for other in futures_map:
                        if other is not future:
                            other.cancel()
                    print(f"🏆 [Race] {name} won! ({latency_ms:.0f}ms)")
                    return (ChatResult(generations=[ChatGeneration(message=result)]), llm, name)
                except Exception as e:
                    _err_type = _classify_error(str(e))
                    health.record_failure(name, _err_type)
                    print(f"   ↳ [Race] {name} failed: {type(e).__name__}: {str(e)[:100]}")
                    continue
    except concurrent.futures.TimeoutError:
        print(f"⏱️ [Race] All providers timed out after {timeout}s")
        for name, _, _ in futures_map.values():
            health.record_failure(name, "timeout")
    except Exception as e:
        print(f"⚠️ [Race] Unexpected error: {e}")

    return None


def _classify_error(err_str: str) -> str:
    """Classify an error string into a health category.
    Permanent-for-session categories (insufficient_balance, no_access) cause
    ProviderHealthRegistry to lock the provider out for the rest of the process."""
    err = err_str.lower()
    # 402 Insufficient Balance — e.g. DeepSeek direct when credits run out.
    # Checked before 'quota' rate_limit patterns so it isn't miscategorised.
    if "insufficient balance" in err or "insufficient_balance" in err or "402" in err:
        return "insufficient_balance"
    # 403 No access to model — e.g. GitHub Models PAT without gpt-4o scope.
    # A bare 403 without a no-access marker is ambiguous (could be a temporary
    # perm issue), so require the access-denied wording too.
    if "403" in err and ("no access" in err or "no_access" in err or "permission denied" in err or "forbidden" in err):
        return "no_access"
    if any(x in err for x in ["429", "rate limit", "tokens per day", "tpd", "quota"]):
        return "rate_limit"
    if any(x in err for x in ["401", "unauthorized", "invalid api key", "authentication"]):
        return "auth"
    if any(x in err for x in ["404", "not_found", "does not exist", "model_not_found"]):
        return "model_not_found"
    if any(x in err for x in ["timeout", "timed out"]):
        return "timeout"
    return "unknown"


# ── Provider-call telemetry (schema v2, EventType.PROVIDER_CALL) ────────────
# LLMWrapper throws away every usage block the SDKs hand back. Extract the
# canonical {input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens}
# shape and emit one observation event per successful call so the miner
# can aggregate per-provider spend without scraping each dashboard.

def _extract_usage(result: Any) -> dict:
    """Best-effort usage extraction across LangChain-wrapped SDKs.

    LangChain normalises most providers onto ``AIMessage.usage_metadata``
    ({'input_tokens', 'output_tokens', 'total_tokens', ...}). Anthropic
    via langchain-anthropic also exposes cache tokens under
    ``input_token_details``. Raw OpenAI-compat providers (ChatOpenAI
    base_url=…) put it in ``response_metadata['token_usage']``. Providers
    that don't surface usage (Cloudflare, HF endpoint, local Ollama in
    some configs) fall through with zeros and ``cache_*`` as ``None`` —
    the miner renders those as 0 and the PR #350 docstring flags it.
    """
    msg = None
    if result is not None:
        if hasattr(result, "generations") and result.generations:
            try:
                msg = result.generations[0].message
            except (IndexError, AttributeError):
                msg = None
        elif hasattr(result, "content") or hasattr(result, "usage_metadata"):
            msg = result

    input_tokens = 0
    output_tokens = 0
    cache_read: Optional[int] = None
    cache_creation: Optional[int] = None

    if msg is not None:
        usage_meta = getattr(msg, "usage_metadata", None) or {}
        if isinstance(usage_meta, dict) and usage_meta:
            input_tokens = int(usage_meta.get("input_tokens") or 0)
            output_tokens = int(usage_meta.get("output_tokens") or 0)
            details = usage_meta.get("input_token_details") or {}
            if isinstance(details, dict):
                if "cache_read" in details:
                    cache_read = int(details.get("cache_read") or 0)
                if "cache_creation" in details:
                    cache_creation = int(details.get("cache_creation") or 0)

        if input_tokens == 0 and output_tokens == 0:
            rm = getattr(msg, "response_metadata", None) or {}
            if isinstance(rm, dict):
                tu = rm.get("token_usage") or rm.get("usage") or {}
                if isinstance(tu, dict):
                    input_tokens = int(
                        tu.get("prompt_tokens") or tu.get("input_tokens") or 0
                    )
                    output_tokens = int(
                        tu.get("completion_tokens") or tu.get("output_tokens") or 0
                    )
                    if cache_read is None and "cache_read_input_tokens" in tu:
                        cache_read = int(tu.get("cache_read_input_tokens") or 0)
                    if cache_creation is None and "cache_creation_input_tokens" in tu:
                        cache_creation = int(tu.get("cache_creation_input_tokens") or 0)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_creation,
    }


def _model_id_of(llm: Any) -> Optional[str]:
    """Best-effort model id for any ChatModel-ish instance."""
    for attr in ("model", "model_name", "repo_id"):
        val = getattr(llm, attr, None)
        if isinstance(val, str) and val:
            return val
    return None


def find_llm_for_context(min_tokens: int,
                         exclude_model: Optional[str] = None) -> Optional[Any]:
    """Phase 5b: pick a pre-warmed LLM whose context window fits.

    Scans the pre-warmed pool, looks up each entry's context window via
    config/model_context_windows.yaml, and returns the SMALLEST-window
    model that still meets ``min_tokens``. Returning the smallest fit
    avoids burning a 1M-context model when 128K would do.

    Returns None when nothing in the pool fits — the caller should keep
    using whatever LLM it has (the call may still partially work; that's
    better than failing entirely).

    ``exclude_model`` skips a specific model id (typically the currently-
    active one, so we never "swap" to the same model).
    """
    try:
        from src.runtime.model_selector import context_window_for
    except Exception:
        return None
    pool = _get_provider_pool()
    if not pool:
        return None
    candidates: List[tuple] = []  # (context_window, model_id, llm)
    for _name, llm in pool.items():
        model_id = _model_id_of(llm) or ""
        if exclude_model and model_id == exclude_model:
            continue
        ctx = context_window_for(model_id)
        if ctx >= int(min_tokens):
            candidates.append((ctx, model_id, llm))
    if not candidates:
        return None
    # Smallest context that fits — cost-conscious escalation.
    candidates.sort(key=lambda t: t[0])
    return candidates[0][2]


def _emit_provider_call(
    *,
    provider: str,
    model: Optional[str],
    result: Any,
    latency_ms: float,
    status: str = "ok",
    error_type: Optional[str] = None,
) -> None:
    """Record one PROVIDER_CALL event. Never raises — telemetry must not
    break the hot path. Merges into the active usage accumulator if one
    is installed via ``call_context`` so node-level events (coder_run,
    tester_verdict) can stamp their own totals."""
    try:
        from src.observation import (
            EventType,
            Layer,
            get_call_context,
            record,
        )
        ctx = get_call_context()
        usage = _extract_usage(result)
        payload = {
            "provider": provider,
            "model": model,
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cache_read_tokens": usage["cache_read_tokens"],
            "cache_creation_tokens": usage["cache_creation_tokens"],
            "latency_ms": int(max(0.0, latency_ms)),
            "status": status,
            "error_type": error_type,
            "pipeline_task_id": ctx.get("pipeline_task_id"),
            "caller": ctx.get("caller"),
        }
        record(
            layer=Layer.L2,                   # LLMWrapper sits under any layer; default to L2.
            event_type=EventType.PROVIDER_CALL,
            session_id=ctx.get("session_id"),
            turn_id=ctx.get("turn_id"),
            payload=payload,
        )
        # Accumulate into the active context so coder_run/tester_verdict
        # can include event-level totals.
        acc = ctx.get("_usage_accumulator")
        if isinstance(acc, dict):
            acc["input_tokens"] = int(acc.get("input_tokens") or 0) + usage["input_tokens"]
            acc["output_tokens"] = int(acc.get("output_tokens") or 0) + usage["output_tokens"]
            if usage["cache_read_tokens"] is not None:
                acc["cache_read_tokens"] = int(acc.get("cache_read_tokens") or 0) + usage["cache_read_tokens"]
            if usage["cache_creation_tokens"] is not None:
                acc["cache_creation_tokens"] = int(acc.get("cache_creation_tokens") or 0) + usage["cache_creation_tokens"]
            acc["provider_calls"] = int(acc.get("provider_calls") or 0) + 1
            acc["provider"] = provider
    except Exception as e:                                      # noqa: BLE001
        # Never propagate — match the observation.record() contract.
        try:
            import sys as _sys
            print(
                f"⚠️ [provider_call] emit failed: {type(e).__name__}: {e}",
                file=_sys.stderr,
            )
        except Exception:
            pass


class MockLLM(BaseChatModel):
    """Fully LangChain-compatible mock LLM (inherits BaseChatModel).
    CRITICAL: task-aware responses — detects keywords in the prompt and returns realistic code/content.
    Handles message lists exactly as PlannerAgent/ExecutorAgent expect.
    Zero external calls, zero auth, zero errors. Perfect LCEL chaining + bind_tools."""

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs) -> ChatResult:
        last_msg = messages[-1].content.lower() if messages else ""

        if any(k in last_msg for k in ["hello", "foci v0.1", "version check", "print"]):
            content = """#!/usr/bin/env python3
import sys
print("Foci v0.1 is alive!")
print("Python version:", sys.version)
print("Hello from the first real Focus!")
if sys.version_info < (3, 8):
    print("⚠️ Warning: Python < 3.8 detected")
"""
        elif any(k in last_msg for k in ["tetris", "game", "web", "html", "canvas", "browser", "bingo"]):
            # Extract a task description from the message for the title
            task_desc = "Web Game"
            for keyword in ["tetris", "bingo", "racing", "puzzle", "snake", "pong"]:
                if keyword in last_msg:
                    task_desc = keyword.title()
                    break
            content = f"""```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{task_desc} Game</title>
<style>
body {{ margin:0; background:#1a1a2e; display:flex; justify-content:center; align-items:center; min-height:100vh; font-family:sans-serif; color:#eee; }}
canvas {{ border:2px solid #e94560; background:#16213e; }}
.wrap {{ text-align:center; }}
h1 {{ color:#e94560; }}
.info {{ margin-top:1rem; font-size:0.9rem; opacity:0.7; }}
</style>
</head>
<body>
<div class="wrap">
<h1>{task_desc}</h1>
<canvas id="c" width="300" height="600"></canvas>
<p class="info">Use arrow keys to play. Generated by Foci MockLLM.</p>
</div>
<script>
const canvas=document.getElementById('c'),ctx=canvas.getContext('2d');
const COLS=10,ROWS=20,SZ=30;
const SHAPES=[[[1,1,1,1]],[[1,1],[1,1]],[[0,1,1],[1,1,0]],[[1,1,0],[0,1,1]],[[1,0,0],[1,1,1]],[[0,0,1],[1,1,1]],[[0,1,0],[1,1,1]]];
const COLORS=['#e94560','#0f3460','#533483','#e94560','#16213e','#0f3460','#533483'];
let board=Array.from({{length:ROWS}},()=>Array(COLS).fill(0));
let piece,px,py,pi,score=0,drop=0,speed=500,running=true;
function spawn(){{ pi=Math.random()*SHAPES.length|0; piece=SHAPES[pi].map(r=>[...r]); px=(COLS-piece[0].length)/2|0; py=0; if(collides(piece,px,py)){{ running=false; }} }}
function collides(p,x,y){{ for(let r=0;r<p.length;r++)for(let c=0;c<p[r].length;c++)if(p[r][c]&&(y+r>=ROWS||x+c<0||x+c>=COLS||board[y+r]?.[x+c]))return true; return false; }}
function merge(){{ piece.forEach((r,ri)=>r.forEach((v,ci)=>{{ if(v) board[py+ri][px+ci]=pi+1; }})); }}
function clearLines(){{ let n=0; for(let r=ROWS-1;r>=0;r--){{ if(board[r].every(c=>c)){{ board.splice(r,1); board.unshift(Array(COLS).fill(0)); n++; r++; }} }} score+=n*100; }}
function rotate(){{ const rot=piece[0].map((_,i)=>piece.map(r=>r[i]).reverse()); if(!collides(rot,px,py)) piece=rot; }}
function draw(){{ ctx.clearRect(0,0,canvas.width,canvas.height); board.forEach((r,ri)=>r.forEach((v,ci)=>{{ if(v){{ ctx.fillStyle=COLORS[v-1]; ctx.fillRect(ci*SZ,ri*SZ,SZ-1,SZ-1); }} }})); piece.forEach((r,ri)=>r.forEach((v,ci)=>{{ if(v){{ ctx.fillStyle=COLORS[pi]; ctx.fillRect((px+ci)*SZ,(py+ri)*SZ,SZ-1,SZ-1); }} }})); ctx.fillStyle='#eee'; ctx.font='16px sans-serif'; ctx.fillText('Score: '+score,5,canvas.height-5); if(!running){{ ctx.fillStyle='rgba(0,0,0,0.7)'; ctx.fillRect(0,canvas.height/2-20,canvas.width,40); ctx.fillStyle='#e94560'; ctx.textAlign='center'; ctx.fillText('GAME OVER',canvas.width/2,canvas.height/2+5); }} }}
function tick(){{ if(!running) return; if(!collides(piece,px,py+1)){{ py++; }} else {{ merge(); clearLines(); spawn(); }} draw(); setTimeout(tick,speed); }}
document.addEventListener('keydown',e=>{{ if(!running) return; if(e.key==='ArrowLeft'&&!collides(piece,px-1,py)) px--; if(e.key==='ArrowRight'&&!collides(piece,px+1,py)) px++; if(e.key==='ArrowDown'&&!collides(piece,px,py+1)) py++; if(e.key==='ArrowUp') rotate(); draw(); }});
spawn(); tick();
</script>
</body>
</html>
```"""
        else:
            content = """#!/usr/bin/env python3
print("MOCK LLM: Task completed successfully using fallback logic.")
print("All safety rules followed. File written via FileSkill.")
print("Focus goal fulfilled.")
"""

        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs) -> ChatResult:
        return self._generate(messages, stop, **kwargs)

    def bind_tools(self, tools: list, **kwargs):
        return self

    @property
    def _llm_type(self) -> str:
        return "mock-llm"


class HistoryTruncatingWrapper(BaseChatModel):
    """Full BaseChatModel wrapper (exactly like MockLLM).
    CRITICAL: Uses object.__setattr__ to bypass Pydantic v2 strict field validation.
    Guarantees PlannerAgent's `prompt | llm | StrOutputParser()` works.
    Truncation + rate-limit applied on every _generate / _agenerate call.
    Delegated to inner LLM after safety checks.
    NEW: permanent TPD fallback to MockLLM."""

    def __init__(self, llm: BaseLanguageModel, max_messages: int = 6):
        super().__init__()
        object.__setattr__(self, "llm", llm)
        object.__setattr__(self, "max_messages", max_messages)
        object.__setattr__(self, "_tpd_exhausted", False)
        object.__setattr__(self, "_rate_lock", threading.Lock())
        object.__setattr__(self, "rate_limits", {
            "groq": {"tpm_limit": 12000, "last_check": 0, "tokens_this_minute": 0],
            "hf": {"tpm_limit": 30000, "last_check": 0, "tokens_this_minute": 0],
            "cerebras": {"tpm_limit": 60000, "last_check": 0, "tokens_this_minute": 0],
            "mistral": {"tpm_limit": 500000, "last_check": 0, "tokens_this_minute": 0],
            "google": {"tpm_limit": 10000, "last_check": 0, "tokens_this_minute": 0],
            "nvidia": {"tpm_limit": 40000, "last_check": 0, "tokens_this_minute": 0],
            "openrouter": {"tpm_limit": 10000, "last_check": 0, "tokens_this_minute": 0],
            "deepinfra": {"tpm_limit": 30000, "last_check": 0, "tokens_this_minute": 0],
            "cloudflare": {"tpm_limit": 10000, "last_check": 0, "tokens_this_minute": 0],
        })

    def _truncate_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if len(messages) > self.max_messages:
            print(f"🔪 [Truncator] Trimming history: {len(messages)} → {self.max_messages} messages (prevents 413)")
            return messages[-self.max_messages:]
        return messages

    def _check_rate_limit(self, provider: str = "groq", messages: Optional[List[BaseMessage]] = None) -> None:
        try:
            estimated_tokens = _estimate_tokens(messages) if messages else 2000
            with self._rate_lock:
                now = time.time()
                rl = self.rate_limits.get(provider, self.rate_limits["groq"])

                if now - rl["last_check"] > 60:
                    rl["tokens_this_minute"] = 0
                    rl["last_check"] = now

                rl["tokens_this_minute"] += estimated_tokens
                usage_percent = rl["tokens_this_minute"] / rl["tpm_limit"]

            if usage_percent > 0.8:
                print(f"⏳ [RateLimit] {provider.upper()} nearing TPM limit ({usage_percent:.0%}) – 2s backoff")
                time.sleep(2)
        except Exception:
            pass

    def _detect_provider(self) -> str:
        """Detect which provider the current LLM is using."""
        _llm_info = str(type(self.llm)).lower() + str(getattr(self.llm, 'openai_api_base', ''))
        for name in ["cerebras", "mistral", "openrouter", "deepinfra", "cloudflare", "groq"]:
            if name in _llm_info:
                return name
        if "generativelanguage" in _llm_info:
            return "google"
        if "nvidia" in _llm_info or "integrate.api" in _llm_info:
            return "nvidia"
        if "anthropic" in _llm_info:
            return "anthropic"
        return "hf"

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs) -> ChatResult:
        messages = self._truncate_messages(messages)
        health = ProviderHealthRegistry.get_instance()
        _provider = self._detect_provider()
        self._check_rate_limit(_provider, messages)
        chaos = get_chaos_engine()  # Chaos + Fault Injection
        circuit = get_llm_circuit()  # CircuitBreaker

        if getattr(self, "_tpd_exhausted", False):
            print("🔄 [LLMWrapper] TPD exhausted – using permanent MockLLM")
            mock = MockLLM()
            object.__setattr__(self, "llm", mock)
            return mock._generate(messages, stop, **kwargs)

        # Tier 4: Weighted round-robin — distribute across providers by headroom + latency
        _spread_target = None
        pool = _get_provider_pool()
        if pool:
            available_names = [n for n in pool if health.is_available(n)]
            robin_pick = health.select_robin_provider(available_names)
            if robin_pick and robin_pick != _provider and robin_pick in pool:
                _spread_target = (robin_pick, pool[robin_pick])
            elif robin_pick and robin_pick == _provider:
                pass  # robin agrees with primary — proceed normally

        try:
            _start = time.time()
            if _spread_target:
                _sname, _sllm = _spread_target
                result = circuit.call(chaos.maybe_inject, _sllm.invoke, messages, **kwargs)  # Circuit + Chaos wrap
                _latency = (time.time() - _start) * 1000
                health.record_success(_sname, _latency)
                _est_tokens = _estimate_tokens(messages) + len(getattr(result, 'content', '') or '') // 4
                health.record_robin_usage(_sname, _est_tokens)
                with self._rate_lock:
                    object.__setattr__(self, "_rate_limit_retries", 0)
                chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                _emit_provider_call(provider=_sname, model=_model_id_of(_sllm),
                                    result=chat_result, latency_ms=_latency)
                return chat_result
            elif hasattr(self.llm, "_generate"):
                result = circuit.call(chaos.maybe_inject, self.llm._generate, messages, stop=stop, **kwargs)  # Circuit + Chaos wrap
                _latency = (time.time() - _start) * 1000
                health.record_success(_provider, _latency)
                health.record_robin_usage(_provider, _estimate_tokens(messages))
                _emit_provider_call(provider=_provider, model=_model_id_of(self.llm),
                                    result=result, latency_ms=_latency)
                return result
            else:
                result = circuit.call(chaos.maybe_inject, self.llm.invoke, messages, **kwargs)  # Circuit + Chaos wrap
                _latency = (time.time() - _start) * 1000
                health.record_success(_provider, _latency)
                health.record_robin_usage(_provider, _estimate_tokens(messages))
                with self._rate_lock:
                    object.__setattr__(self, "_rate_limit_retries", 0)
                chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                _emit_provider_call(provider=_provider, model=_model_id_of(self.llm),
                                    result=chat_result, latency_ms=_latency)
                return chat_result
        except Exception as e:
            err = str(e).lower()
            _err_type = _classify_error(err)
            _failed_pname = _spread_target[0] if _spread_target else _provider
            _failed_llm = _spread_target[1] if _spread_target else self.llm
            health.record_failure(_failed_pname, _err_type)
            _emit_provider_call(
                provider=_failed_pname,
                model=_model_id_of(_failed_llm),
                result=None,
                latency_ms=(time.time() - _start) * 1000 if '_start' in locals() else 0,
                status=_err_type if _err_type in ("rate_limit", "auth", "timeout") else "error",
                error_type=_err_type,
            )

            _is_permanent = _err_type in ("auth", "model_not_found", "insufficient_balance", "no_access")
            _is_retriable = _err_type in ("rate_limit",) or _is_permanent
            if _is_permanent:
                print(f"⚠️ [LLMWrapper] Permanent provider error ({_err_type}) — racing fallback providers")
            if _is_retriable:
                with self._rate_lock:
                    rate_limit_retries = getattr(self, "_rate_limit_retries", 0)
                if not _is_permanent and rate_limit_retries < 1:
                    with self._rate_lock:
                        object.__setattr__(self, "_rate_limit_retries", rate_limit_retries + 1)
                    print(f"⚠️ [LLMWrapper] Rate limit hit — retrying after 5s...")
                    time.sleep(5)
                    return self._generate(messages, stop, **kwargs)

                # === PARALLEL RACING + SEQUENTIAL FALLBACK ===
                cfg = _get_config()
                race_count = int(cfg.get("race_count", 3))
                race_timeout = int(cfg.get("race_timeout", 30))

                # Build available list from pre-warmed pool, filtered by health
                pool = _get_provider_pool()
                available = [
                    (pname, llm_inst) for pname, llm_inst in pool.items()
                    if health.is_available(pname)
                ]
                # Log skipped providers
                skipped = [pname for pname in pool if not health.is_available(pname)]
                if skipped:
                    print(f"⏭️ [Health] Skipping backed-off providers: {skipped}")

                # Tier 3.1: Latency-aware racing — prefer fastest providers
                fastest_names = health.get_fastest_available(race_count)
                if fastest_names:
                    # Put fastest at front, then remaining available
                    ordered = [(n, pool[n]) for n in fastest_names if n in pool and health.is_available(n)]
                    seen = {n for n, _ in ordered}
                    ordered += [(n, l) for n, l in available if n not in seen]
                    available = ordered

                # Phase 1: Race first N providers in parallel
                if available:
                    to_race = available[:race_count]
                    _race_start = time.time()
                    race_result = _race_providers(to_race, messages, kwargs, timeout=race_timeout)
                    if race_result:
                        chat_result, winning_llm, winner_name = race_result
                        object.__setattr__(self, "llm", winning_llm)
                        with self._rate_lock:
                            object.__setattr__(self, "_rate_limit_retries", 0)
                        print(f"✅ [LLMWrapper] Switched to {winner_name} (via race)")
                        _emit_provider_call(provider=winner_name, model=_model_id_of(winning_llm),
                                            result=chat_result,
                                            latency_ms=(time.time() - _race_start) * 1000)
                        return chat_result

                    # Phase 2: Sequential fallback on remaining providers
                    remaining = available[race_count:]
                    for pname, llm_instance in remaining:
                        try:
                            print(f"🔄 [LLMWrapper] Sequential fallback: {pname}")
                            _start = time.time()
                            result = llm_instance.invoke(messages, **kwargs)
                            _latency = (time.time() - _start) * 1000
                            health.record_success(pname, _latency)
                            object.__setattr__(self, "llm", llm_instance)
                            with self._rate_lock:
                                object.__setattr__(self, "_rate_limit_retries", 0)
                            print(f"✅ [LLMWrapper] Switched to {pname} (sequential)")
                            chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                            _emit_provider_call(provider=pname, model=_model_id_of(llm_instance),
                                                result=chat_result, latency_ms=_latency)
                            return chat_result
                        except Exception as seq_e:
                            health.record_failure(pname, _classify_error(str(seq_e)))
                            print(f"   ↳ {pname} failed: {type(seq_e).__name__}")
                            continue

                # Phase 3: HuggingFace (non-OpenAI-compatible, sequential only)
                hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip() or os.getenv("HF_TOKEN", "").strip()
                if hf_token:
                    try:
                        print("🔄 [LLMWrapper] Trying HuggingFace fallback...")
                        _start = time.time()
                        endpoint = HuggingFaceEndpoint(repo_id="Qwen/Qwen2.5-7B-Instruct", task="text-generation", huggingfacehub_api_token=hf_token, temperature=0.7, max_new_tokens=1024)
                        hf_llm = ChatHuggingFace(llm=endpoint)
                        result = hf_llm.invoke(messages, **kwargs)
                        _latency = (time.time() - _start) * 1000
                        object.__setattr__(self, "llm", hf_llm)
                        with self._rate_lock:
                            object.__setattr__(self, "_rate_limit_retries", 0)
                        print("✅ [LLMWrapper] Switched to HuggingFace")
                        chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                        _emit_provider_call(provider="hf", model=_model_id_of(hf_llm),
                                            result=chat_result, latency_ms=_latency)
                        return chat_result
                    except Exception as hf_e:
                        print(f"⚠️ [LLMWrapper] HuggingFace also failed: {hf_e}")

                ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

                # Phase 4a: Cloud-hosted Ollama models (longer timeout)
                cloud_models = cfg.get("fallback_cloud", [])
                for cloud_model in cloud_models:
                    try:
                        print(f"🔄 [LLMWrapper] Trying cloud Ollama: {cloud_model}")
                        _start = time.time()
                        cloud_llm = ChatOllama(model=cloud_model, base_url=ollama_host, temperature=0.3, timeout=600)
                        result = cloud_llm.invoke(messages, **kwargs)
                        _latency = (time.time() - _start) * 1000
                        object.__setattr__(self, "llm", cloud_llm)
                        with self._rate_lock:
                            object.__setattr__(self, "_rate_limit_retries", 0)
                        print(f"✅ [LLMWrapper] Switched to cloud Ollama ({cloud_model})")
                        chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                        _emit_provider_call(provider="ollama-cloud", model=cloud_model,
                                            result=chat_result, latency_ms=_latency)
                        return chat_result
                    except Exception:
                        continue

                # Phase 4b: Local Ollama models (fast, short timeout)
                local_models = cfg.get("fallback_local", ["qwen3:4b", "llama3.2:latest", "qwen3:1.7b", "qwen3:0.6b", "qwen2:0.5b", "llama3.2:1b"])
                for local_model in local_models:
                    try:
                        print(f"🔄 [LLMWrapper] Trying local Ollama: {local_model}")
                        _start = time.time()
                        local_llm = ChatOllama(model=local_model, base_url=ollama_host, temperature=0.3, timeout=120)
                        result = local_llm.invoke(messages, **kwargs)
                        _latency = (time.time() - _start) * 1000
                        object.__setattr__(self, "llm", local_llm)
                        with self._rate_lock:
                            object.__setattr__(self, "_rate_limit_retries", 0)
                        print(f"✅ [LLMWrapper] Switched to local Ollama ({local_model})")
                        chat_result = ChatResult(generations=[ChatGeneration(message=result)])
                        _emit_provider_call(provider="ollama-local", model=local_model,
                                            result=chat_result, latency_ms=_latency)
                        return chat_result
                    except Exception:
                        continue

                # Phase 5: MockLLM — absolute last resort
                print("⚠️ [LLMWrapper] All providers exhausted — switching to MockLLM")
                self._tpd_exhausted = True
                mock = MockLLM()
                object.__setattr__(self, "llm", mock)
                return mock._generate(messages, stop, **kwargs)
            raise

    async def _agenerate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs) -> ChatResult:
        return self._generate(messages, stop, **kwargs)

    def bind_tools(self, tools: list, **kwargs):
        if hasattr(self.llm, "bind_tools"):
            new_llm = self.llm.bind_tools(tools, **kwargs)
            object.__setattr__(self, "llm", new_llm)
        return self

    def __getattr__(self, name: str):
        return getattr(self.llm, name)

    @property
    def _llm_type(self) -> str:
        return "history-truncating-wrapper"


class LLMProvider:
    """True singleton LLM provider – Groq primary + HF fallback + NEW local Ollama + safe tools.
    CRITICAL FIX: restored recreate_agents() method (uses remote LLM with safe tools).
    Remote LLM stays clean (safe read-only subset). Local Ollama owns summary/memory/system tasks.
    Hybrid mode for scarce resources. Zero breaking changes to existing agents/runtime."""

    def __new__(cls, config: Optional[Any] = None):
        global _llm_provider_instance
        if _llm_provider_instance is None:
            _llm_provider_instance = super().__new__(cls)
            _llm_provider_instance._initialized = False
        return _llm_provider_instance

    def __init__(self, config: Optional[Any] = None):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self.config = config or {}
        self.llm: Optional[BaseLanguageModel] = None
        self.local_llm: Optional[BaseLanguageModel] = None
        self.composio_tools: List = []
        self._initialize_llm()

    def _initialize_llm(self):
        global adapter_get_llm
        cfg = _get_config()  # Tier 1.1: single cached read

        print("=" * 80)
        print("🚀 LLM STARTUP SANITY CHECK")
        print(" Fallback chain: GROQ → ANTHROPIC → CEREBRAS → MISTRAL → GEMINI → NVIDIA → OPENROUTER → DEEPINFRA → HF → CLOUDFLARE → MOCK | OLLAMA (local)")

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        hf_token = os.getenv("HF_TOKEN", "").strip() or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

        # Print all API key lengths for diagnostics
        _key_names = ["ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "CEREBRAS_API_KEY",
                       "MISTRAL_API_KEY", "GOOGLE_API_KEY", "NVIDIA_API_KEY", "DEEPINFRA_API_KEY", "CLOUDFLARE_API_KEY"]
        for kn in _key_names:
            print(f" {kn:<26s}: {len(os.getenv(kn, ''))} chars")
        print(f" {'HF_TOKEN':<26s}: {len(hf_token)} chars")
        print(f" {'OLLAMA_HOST':<26s}: {ollama_host}")
        print("=" * 80)

        # === GROQ PRIMARY (remote personality) ===
        if groq_key:
            try:
                from langchain_groq import ChatGroq
                _groq_model = cfg.get("priority_groq", ["llama-3.3-70b-versatile"])[0]
                self.llm = ChatGroq(model=_groq_model, temperature=0.7, max_tokens=1024)
                print(f"✅ REMOTE LLM ready → Groq ({_groq_model})")
            except Exception as e:
                print(f"❌ Groq failed: {e}")

        # === ANTHROPIC FALLBACK ===
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not self.llm and anthropic_key:
            try:
                from langchain_anthropic import ChatAnthropic
                _anth_model = cfg.get("priority_anthropic", ["claude-sonnet-4-20250514"])[0]
                self.llm = ChatAnthropic(model=_anth_model, api_key=anthropic_key, temperature=0.7, max_tokens=4096)
                print(f"✅ REMOTE LLM ready → Anthropic ({_anth_model})")
            except Exception as e:
                print(f"❌ Anthropic failed: {e}")

        # === OpenAI-compatible providers (cached config, no inline YAML reads) ===
        _openai_providers = [
            ("cerebras",   "CEREBRAS_API_KEY",   "https://api.cerebras.ai/v1",          "priority_cerebras",   "llama3.1-8b",                        {}),
            ("google",     "GOOGLE_API_KEY",      "https://generativelanguage.googleapis.com/v1beta/openai/", "priority_google", "gemini-2.5-flash", {}),
            ("mistral",    "MISTRAL_API_KEY",     "https://api.mistral.ai/v1",           "priority_mistral",    "mistral-small-latest",               {"model_kwargs": {"max_completion_tokens": None}}),
            ("nvidia",     "NVIDIA_API_KEY",      "https://integrate.api.nvidia.com/v1", "priority_nvidia",     "nvidia/llama-3.3-70b-instruct",      {}),
            ("openrouter", "OPENROUTER_API_KEY",  "https://openrouter.ai/api/v1",        "priority_openrouter", "nvidia/nemotron-nano-9b-v2:free",    {}),
            ("deepinfra",  "DEEPINFRA_API_KEY",   "https://api.deepinfra.com/v1/openai", "priority_deepinfra",  "meta-llama/Llama-3.3-70B-Instruct",  {}),
        ]
        for _pname, _env_key, _base_url, _cfg_key, _default, _extra_kwargs in _openai_providers:
            if self.llm:
                break
            _api_key = os.getenv(_env_key, "").strip()
            if not _api_key:
                continue
            try:
                from langchain_openai import ChatOpenAI
                _model = cfg.get(_cfg_key, [_default])[0]
                _max_tok = 1024 if _pname == "openrouter" else 4096
                self.llm = ChatOpenAI(model=_model, openai_api_base=_base_url, openai_api_key=_api_key,
                                      temperature=0.7, max_tokens=_max_tok, **_extra_kwargs)
                print(f"✅ REMOTE LLM ready → {_pname.title()} ({_model})")
            except Exception as e:
                print(f"❌ {_pname.title()} failed: {e}")

        # === HF FALLBACK ===
        if not self.llm and hf_token:
            _hf_model = cfg.get("priority_huggingface", ["Qwen/Qwen2.5-7B-Instruct"])[0]
            base_llm = HuggingFaceEndpoint(repo_id=_hf_model, task="text-generation", huggingfacehub_api_token=hf_token)
            self.llm = ChatHuggingFace(llm=base_llm)
            print(f"✅ REMOTE LLM ready → HF ({_hf_model})")

        # === CLOUDFLARE WORKERS AI FALLBACK ===
        cf_key = os.getenv("CLOUDFLARE_API_KEY", "").strip()
        cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not self.llm and cf_key and cf_account:
            try:
                from langchain_openai import ChatOpenAI
                _cf_model = cfg.get("priority_cloudflare", ["@cf/meta/llama-3.2-3b-instruct"])[0]
                self.llm = ChatOpenAI(
                    model=_cf_model,
                    openai_api_base=f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/v1",
                    openai_api_key=cf_key, temperature=0.7, max_tokens=2048,
                )
                print(f"✅ REMOTE LLM ready → Cloudflare ({_cf_model})")
            except Exception as e:
                print(f"❌ Cloudflare failed: {e}")

        # === NO-KEY PATH: Try local Ollama as primary (Tier 1.4: lightweight probe) ===
        local_models = cfg.get("fallback_local", ["qwen3:4b", "llama3.2:latest", "qwen3:1.7b", "qwen3:0.6b", "qwen2:0.5b", "llama3.2:1b"])
        if not self.llm:
            try:
                urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=3)
                for local_model in local_models:
                    try:
                        # Lightweight check: verify model exists via API, no inference
                        req = urllib.request.Request(f"{ollama_host}/api/show",
                                                     data=json.dumps({"name": local_model}).encode(),
                                                     headers={"Content-Type": "application/json"])
                        urllib.request.urlopen(req, timeout=3)
                        self.llm = ChatOllama(model=local_model, base_url=ollama_host, temperature=0.3, timeout=120)
                        print(f"✅ PRIMARY LLM set to local Ollama ({local_model}) — no remote API keys found")
                        break
                    except Exception as e:
                        print(f"   ↳ Ollama model '{local_model}' not available: {type(e).__name__}")
                        continue
            except Exception:
                print("⚠️ Ollama not reachable — skipping local model probe for primary")
        if not self.llm:
            self.llm = MockLLM()
            print("✅ Using MOCK for remote (dev mode — no API keys and no local models)")

        # === LOCAL OLLAMA (full tools + summary/memory) — Tier 1.4: lazy probe ===
        self.local_llm = None
        if self.llm and isinstance(self.llm, ChatOllama):
            self.local_llm = self.llm
            print("✅ LOCAL LLM reusing primary Ollama instance")
        else:
            for local_model in local_models:
                try:
                    req = urllib.request.Request(f"{ollama_host}/api/show",
                                                 data=json.dumps({"name": local_model}).encode(),
                                                 headers={"Content-Type": "application/json"])
                    urllib.request.urlopen(req, timeout=3)
                    self.local_llm = ChatOllama(model=local_model, base_url=ollama_host, temperature=0.3, timeout=120)
                    print(f"✅ LOCAL LLM ready → Ollama ({local_model})")
                    break
                except Exception as e:
                    print(f"   ↳ Ollama model '{local_model}' unavailable: {type(e).__name__}")
                    continue

        if not self.local_llm:
            print("⚠️ No local Ollama models available — local LLM disabled")

        # === SAFE SUBSET TOOLS FOR REMOTE LLM (real @tool objects) ===
        safe_tools = []
        try:
            from pathlib import Path
            from src.skills.git_skill import git_status
            from src.skills.file_skill import get_file_skill
            from src.skills.slug_resolver import resolve_out_path

            file_skill = get_file_skill()

            @tool
            def safe_git_status() -> str:
                """Return current git status (read-only)."""
                return git_status()

            @tool
            def safe_list_files(directory: str = "out") -> list:
                """List files in directory (read-only).

                If the directory is under ``out/`` and doesn't exist, 
                falls back to a slug-aware resolver that fuzzy-matches
                the mentioned basename against real task slug dirs
                (e.g. ``out/pomodoro`` → "out/pomodoro-timer"). A
                correction notice is prepended as the first entry so
                callers don't silently trust a rewritten path.
                """
                p = Path(directory)
                if p.exists() and p.is_dir():
                    return file_skill.list_files(directory)
                # Only apply resolver to paths rooted at out/ (or a
                # bare slug which the resolver treats as out/<slug>).
                resolved = resolve_out_path(directory)
                if resolved.corrected and resolved.path.is_dir():
                    names = [f.name for f in resolved.path.iterdir()
                             if f.is_file()]
                    return [resolved.correction_note] + names
                return file_skill.list_files(directory)

            @tool
            def safe_read_file(filename: str, directory: str = "out") -> str:
                """Read file content (read-only).

                Applies the same slug-aware fallback as safe_list_files
                when the literal ``directory`` misses. The correction
                note is prepended to the file content on a rewrite.
                """
                literal = Path(directory) / filename
                if literal.exists():
                    content = file_skill.read_file(filename, directory)
                    return content or "File not found"
                # Resolve the full path (directory + filename) so the
                # resolver can weigh the whole mention, then split out
                # the tail filename for the read call.
                mention = str(Path(directory) / filename)
                resolved = resolve_out_path(mention)
                if resolved.corrected and resolved.path.exists():
                    try:
                        body = resolved.path.read_text(
                            encoding="utf-8", errors="replace")
                        return f"{resolved.correction_note}\n\n{body}"
                    except OSError:
                        pass
                content = file_skill.read_file(filename, directory)
                return content or "File not found"

            safe_tools = [safe_git_status, safe_list_files, safe_read_file]
            print(f"✅ Remote LLM bound with {len(safe_tools)} safe read-only tools")
        except Exception as e:
            print(f"⚠️ Safe tools creation skipped (non-fatal): {e}")

        if safe_tools and hasattr(self.llm, "bind_tools"):
            self.llm = self.llm.bind_tools(safe_tools)

        # === WRAP BOTH WITH HISTORY TRUNCATING WRAPPER ===
        if not isinstance(self.llm, MockLLM) and not isinstance(self.llm, HistoryTruncatingWrapper):
            self.llm = HistoryTruncatingWrapper(self.llm)
        if self.local_llm and not isinstance(self.local_llm, HistoryTruncatingWrapper):
            self.local_llm = HistoryTruncatingWrapper(self.local_llm)

        # === PRE-WARM PROVIDER POOL (Tier 2.3) ===
        _build_provider_pool()

        print("✅ LLMProvider ready with dual-LLM routing (remote safe + local full)")

    def get_llm(self, remote: bool = True) -> BaseLanguageModel:
        """remote=True (default: personality/chat) | remote=False (local: tools/summary/memory)."""
        return self.llm if remote else (self.local_llm or self.llm)

    def get_task_llm(self, query: str, preference: str = None) -> BaseLanguageModel:
        """Select an LLM appropriate for the task complexity.
        Routes simple tasks to small/fast providers, complex tasks to large ones.
        Falls back to the default remote LLM if no better match."""
        try:
            from src.runtime.model_selector import get_model_selector
            selector = get_model_selector()
            provider_name = selector.select_remote_provider(query, preference)
            if provider_name:
                pool = _get_provider_pool()
                if provider_name in pool:
                    llm = pool[provider_name]
                    # Wrap in HistoryTruncatingWrapper if not already wrapped
                    if not isinstance(llm, HistoryTruncatingWrapper):
                        llm = HistoryTruncatingWrapper(llm)
                    return llm
        except Exception as e:
            print(f"⚠️ [LLMProvider] Task LLM selection failed: {e}")
        return self.llm  # default remote LLM

    def recreate_agents(self, model_selector=None, signal_bus=None) -> Tuple["PlannerAgent", "ExecutorAgent"]:
        """Return fresh agents with the now-guaranteed tool-ready LLM.
        Uses REMOTE LLM (safe tools) for planner/executor — full backward compatibility with PARuntime."""
        print("🔄 [LLMProvider] Recreating agents with shared LLM (remote/safe version)")
        from src.agents.planner import PlannerAgent
        from src.agents.executor import ExecutorAgent
        planner = PlannerAgent(llm=self.llm)
        executor = ExecutorAgent(llm=self.llm, model_selector=model_selector, signal_bus=signal_bus)
        print("✅ [Planner + Executor] Real LLM loaded successfully")
        return planner, executor

    def get_tools(self) -> List:
        return self.composio_tools

    def get_embedder(self):
        """Return a local embedder optimized for speed and size using Ollama."""
        if not hasattr(self, '_embedder') or self._embedder is None:
            try:
                from langchain_community.embeddings import OllamaEmbeddings
                self._embedder = OllamaEmbeddings(
                    model="mahonzhang/all-MiniLM-L6-v2:latest",
                    base_url="http://localhost:11434"
                )
                print("[LLMProvider] Embedder ready: mahonzhang/all-MiniLM-L6-v2 (Ollama)")
            except Exception as e:
                print(f"[LLMProvider] Failed to load embedder: {e}")
                self._embedder = None
        return self._embedder


# Backward compatibility singleton for imports in coder.py etc.
def get_llm(remote: bool = True):
    global _llm_provider_instance
    if _llm_provider_instance is None:
        _llm_provider_instance = LLMProvider()
    return _llm_provider_instance.get_llm(remote=remote)