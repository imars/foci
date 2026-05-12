#!/usr/bin/env python3
"""Path A vs Path B intent-classification benchmark — CLI runner.

Drives the architectural decision flagged in PR #494: should Foci's
runtime force-dispatch keep using regex (current), escalate to an LLM
on ambiguous turns (Path A), or be replaced by the planner LLM
entirely (Path B)?

Runs the corpus in ``src.api.intent_benchmark`` against a chosen LLM,
saves per-row results to ``out/intent_benchmark/<model>/<ts>.json``,
and prints a markdown summary.

Usage::

    # Default — uses whatever get_llm() resolves to (the foci provider chain):
    foci-venv/bin/python tools/intent_benchmark.py

    # Pick an Ollama model directly (local or cloud-suffixed):
    foci-venv/bin/python tools/intent_benchmark.py --ollama qwen2.5:14b
    foci-venv/bin/python tools/intent_benchmark.py --ollama deepseek-v3.1:671b-cloud

    # Pick an Anthropic model:
    foci-venv/bin/python tools/intent_benchmark.py --anthropic claude-sonnet-4-20250514

    # Save under a custom label / suppress JSON write:
    foci-venv/bin/python tools/intent_benchmark.py --label "deepseek-v31-trial-2"
    foci-venv/bin/python tools/intent_benchmark.py --no-save

Output:
    out/intent_benchmark/<label>/<timestamp>.json   per-row + summary
    out/intent_benchmark/<label>/<timestamp>.md     summary only
    stderr                                          per-row progress
    stdout                                          markdown summary

Exit codes:
    0  — run completed (regardless of regex vs LLM agreement)
    1  — LLM unreachable / construction failed
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Make `src` importable when run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.intent_benchmark import (    # noqa: E402
    BENCHMARK_CORPUS,
    PROMPT_VARIANTS,
    BenchmarkRow,
    run_benchmark,
)


class _NoThinkWrapper:
    """Prepend `/no_think` to every prompt for qwen3 reasoning models.

    qwen3 silently ignores ChatOllama(reasoning=False) — the `/no_think`
    prompt directive is the only reliable way to suppress the
    <think>...</think> block. Without it, qwen3:0.6b takes 15-20s/call;
    with it, ~1s.
    """
    def __init__(self, inner):
        self._inner = inner

    def invoke(self, prompt, *args, **kwargs):
        return self._inner.invoke("/no_think\n" + prompt, *args, **kwargs)


def _build_openai_compat(*, model: str, base_url: str, api_key_env: str,
                         label_prefix: str, args: argparse.Namespace):
    """Construct a ChatOpenAI client against any OpenAI-compatible
    endpoint (Cerebras, DeepSeek direct, etc.). Reads the API key
    from ``api_key_env``."""
    from langchain_openai import ChatOpenAI
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} not set in environment")
    llm = ChatOpenAI(
        model=model,
        openai_api_base=base_url,
        openai_api_key=api_key,
        temperature=0.0,
        max_tokens=512,
        timeout=60,
    )
    return llm, args.label or f"{label_prefix}-{model}"


def _build_llm(args: argparse.Namespace):
    """Construct an LLM matching the CLI flags. Returns (llm, label)."""
    if args.ollama:
        from langchain_ollama import ChatOllama
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        # Cloud-suffixed models need the longer timeout — 600s matches
        # the foci runtime's cloud-Ollama path.
        timeout = 600 if args.ollama.endswith(":cloud") else 120
        llm = ChatOllama(
            model=args.ollama, base_url=host,
            temperature=0.0, timeout=timeout,
        )
        # qwen3 ignores ChatOllama(reasoning=False) but honours the
        # `/no_think` prompt directive (1.2s vs 20s on qwen3:0.6b).
        # Wrap the LLM so every invoke prefixes the directive.
        if args.ollama.startswith("qwen3"):
            llm = _NoThinkWrapper(llm)
        return llm, args.label or args.ollama.replace("/", "_")
    if args.anthropic:
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=args.anthropic, temperature=0.0)
        return llm, args.label or args.anthropic
    if args.cerebras:
        return _build_openai_compat(
            model=args.cerebras,
            base_url="https://api.cerebras.ai/v1",
            api_key_env="CEREBRAS_API_KEY",
            label_prefix="cerebras",
            args=args,
        )
    if args.deepseek:
        return _build_openai_compat(
            model=args.deepseek,
            base_url="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            label_prefix="deepseek-direct",
            args=args,
        )
    if args.openai_compat:
        if not args.base_url or not args.api_key_env:
            raise RuntimeError(
                "--openai-compat requires --base-url and --api-key-env")
        return _build_openai_compat(
            model=args.openai_compat,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            label_prefix="openai-compat",
            args=args,
        )
    # Default: foci's resolved LLM.
    from src.runtime.llm_provider import get_llm
    llm = get_llm(remote=True)
    label = args.label or "foci-default"
    return llm, label


def _on_row(row: BenchmarkRow) -> None:
    """Stream per-row progress to stderr while the run proceeds."""
    if row.llm_verdict is None:
        marker = "??"
    elif row.regex_verdict == row.llm_verdict == row.truth:
        marker = "OK"
    elif row.regex_verdict == row.truth and row.llm_verdict != row.truth:
        marker = "L-"
    elif row.llm_verdict == row.truth and row.regex_verdict != row.truth:
        marker = "R-"
    elif row.regex_verdict == row.llm_verdict:    # both wrong, agree
        marker = "BB"
    else:
        marker = "**"
    sys.stderr.write(
        f"  [{marker}] {row.case_id:<22} "
        f"truth={row.truth!s:<5} regex={row.regex_verdict!s:<5} "
        f"llm={row.llm_verdict!s:<5} ({row.llm_ms:.0f}ms) "
        f"{row.prompt[:60]}\n"
    )
    sys.stderr.flush()


def _save_artefacts(report, label: str) -> tuple[Path, Path]:
    """Persist JSON + markdown under out/intent_benchmark/<label>/<ts>.*."""
    out_dir = PROJECT_ROOT / "out" / "intent_benchmark" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_safe = report.timestamp.replace(":", "-")
    json_path = out_dir / f"{ts_safe}.json"
    md_path = out_dir / f"{ts_safe}.md"
    json_path.write_text(report.as_json(), encoding="utf-8")
    md_path.write_text(report.summary_md(), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the L1 intent-classification benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--ollama", metavar="MODEL",
        help="Use ChatOllama with this model name (local or :cloud-suffixed).",
    )
    model_group.add_argument(
        "--anthropic", metavar="MODEL",
        help="Use ChatAnthropic with this model name.",
    )
    model_group.add_argument(
        "--cerebras", metavar="MODEL",
        help="Use Cerebras (OpenAI-compatible) with this model name. "
             "Reads CEREBRAS_API_KEY from environment.",
    )
    model_group.add_argument(
        "--deepseek", metavar="MODEL",
        help="Use DeepSeek direct API (OpenAI-compatible) with this model "
             "name. Reads DEEPSEEK_API_KEY from environment.",
    )
    model_group.add_argument(
        "--openai-compat", metavar="MODEL",
        help="Use any OpenAI-compatible endpoint. Requires --base-url and "
             "--api-key-env.",
    )
    parser.add_argument(
        "--base-url", metavar="URL",
        help="Base URL for --openai-compat (e.g. https://api.example.com/v1).",
    )
    parser.add_argument(
        "--api-key-env", metavar="ENV",
        help="Environment variable holding the API key for --openai-compat.",
    )
    parser.add_argument(
        "--label", metavar="NAME",
        help="Label for the output directory (defaults to model name).",
    )
    parser.add_argument(
        "--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="biased",
        help="Which LLM prompt to use. 'biased' (default) names the policy "
             "categories explicitly; 'neutral' describes the question without "
             "category hints. Run both and compare to measure how much of the "
             "LLM's score depends on being told the policy.",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Skip writing JSON/markdown artefacts under out/.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-row progress on stderr.",
    )
    args = parser.parse_args(argv)

    # Build the LLM. Construction errors are the only fatal exit (1).
    try:
        llm, label = _build_llm(args)
    except Exception as exc:    # noqa: BLE001
        print(f"⚠️  LLM construction failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    sys.stderr.write(
        f"Running {len(BENCHMARK_CORPUS)} cases against '{label}' "
        f"({args.prompt_variant} prompt)...\n"
        f"Marker key: OK both right · L- LLM wrong · R- regex wrong · "
        f"BB both wrong agree · ** disagree both wrong · ?? LLM parse fail\n\n"
    )
    t0 = time.perf_counter()
    report = run_benchmark(
        llm, model_label=label,
        prompt_variant=args.prompt_variant,
        on_row=None if args.quiet else _on_row,
    )
    elapsed = (time.perf_counter() - t0)
    sys.stderr.write(f"\nWall-clock: {elapsed:.1f}s\n")

    print(report.summary_md())
    if not args.no_save:
        json_path, md_path = _save_artefacts(report, label)
        sys.stderr.write(
            f"\nSaved:\n  {json_path}\n  {md_path}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
