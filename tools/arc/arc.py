#!/usr/bin/env python3
"""arc.py — Unified CLI for the Loki ARC-AGI solver.

A one-stop script for the full transformer pipeline:

  Screener fleet  →  Solver transformer  →  Per-puzzle detector  →  LLM reasoning
                                            ↑                        ↑
                            (pattern validator)           (DeepSeek V3.1 default)

COMMANDS:

  arc.py setup              Train screener fleet + solver transformer (once)
  arc.py solve <id|index>   Solve a puzzle by ID, numeric index, or 'last'
  arc.py solve-iter <id>    Iterative LLM↔transformer conversation loop
  arc.py random             Solve one randomly-picked puzzle
  arc.py batch              Solve N puzzles from the curated test set
  arc.py all                Solve all 400 training puzzles (long!)
  arc.py list               Browse cached puzzles with indices
  arc.py last               Show the last run details
  arc.py replay             Re-run the last command verbatim
  arc.py status             Show current results + fleet health
  arc.py tiers              List available transformer tiers
  arc.py concepts           Show DSL vocabulary + dataset stats
  arc.py train-concepts     Retrain ConceptTransformer on accumulated data
  arc.py bootstrap          Bootstrap seq2seq dataset via LLM (one-time)
  arc.py train-seq2seq      Train one ConceptSeq2Seq experiment
  arc.py sweep              Sweep multiple configs, log all results
  arc.py experiments        List + compare experiment results
  arc.py data               Inspect/manage the ArcDataStore cache
  arc.py help               This help

EXAMPLES:

  # First-time setup (trains screeners on 100 puzzles, ~2 minutes)
  ./tools/arc/arc.py setup

  # Solve a specific puzzle
  ./tools/arc/arc.py solve 99fa7670

  # Solve by numeric index from the cached list
  ./tools/arc/arc.py solve 42
  ./tools/arc/arc.py solve last           # re-solve last puzzle

  # Browse available puzzles
  ./tools/arc/arc.py list                 # show first 40
  ./tools/arc/arc.py list --start 100 --count 50

  # Pick a random puzzle and solve
  ./tools/arc/arc.py random

  # Solve 5 curated puzzles with 2 retry attempts
  ./tools/arc/arc.py batch --puzzles 5 --attempts 2

  # Re-run whatever you did last
  ./tools/arc/arc.py last                 # show details
  ./tools/arc/arc.py replay               # actually re-run

  # Use a smaller transformer tier
  ./tools/arc/arc.py solve 99fa7670 --tier micro

  # Parallel solving with local model pool
  ./tools/arc/arc.py batch --puzzles 10 --parallel

  # Check last run results and fleet health
  ./tools/arc/arc.py status

TIERS (transformer architecture sizes):

  micro   d16/h1/l1    ~98K params   fastest, smallest
  tiny    d32/h2/l1    ~195K params  default
  small   d64/h2/l1    ~397K params
  medium  d128/h4/l2   ~1.4M params
  large   d256/h8/l2   ~3.1M params

OUTPUTS:

  data/arc_solver_results.json       per-puzzle results
  data/transformer_activity.json     telemetry log
  config/knowledge/arc-solver.yaml   learner-grown strategies
  models/*.pth                       trained models

REQUIREMENTS:

  - Ollama running locally (http://localhost:11434)
  - deepseek-v3.1:671b-cloud available: `ollama pull deepseek-v3.1:671b-cloud`
  - Python deps: torch, numpy, langchain_ollama, pyyaml
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, List, Tuple

# arc.py used to live at the repo root; PR #277 relocated it to
# tools/arc/. ROOT must still point at the repo root so `import src...`
# resolves AND so data-file paths ("data/arc_*.json") stay at the
# project-root locations they had before the move.
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

USAGE = __doc__

LAST_RUN_FILE = ROOT / "data/arc_last_run.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_solver_llm(verbose: bool = True,
                        model_name: str = "deepseek-v3.1:671b-cloud"):
    """Build the LLM for the iterative solver.

    Returns a FallbackLLM whose primary is an Ollama client for
    `model_name` (default: deepseek-v3.1:671b-cloud) and whose
    fallbacks come from the pre-warmed provider pool
    (_get_provider_pool) plus Groq/Anthropic when their keys are
    present. If no fallback providers are available, returns the
    primary unwrapped (same .invoke() surface).

    Local (non-cloud) Ollama models are constrained to a smaller
    num_predict and shorter timeout since they generate at
    ~1-3 tok/s on CPU and would otherwise hang turns for hours.

    This exists so solve / solve-iter / solve-iter-batch all share a
    single LLM-construction recipe. Previously each had its own
    ChatOllama constructor with no runtime fallback — a rate-limit
    on the primary turned every puzzle into parse_error.
    """
    # Load .env so provider keys are visible when arc.py is invoked
    # without the shell env being pre-populated.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    is_local = "cloud" not in model_name
    num_predict = 1024 if is_local else 16384
    req_timeout = 300 if is_local else 600

    primary = None
    try:
        from langchain_ollama import ChatOllama
        primary = ChatOllama(
            model=model_name,
            base_url="http://localhost:11434",
            temperature=0.3, timeout=req_timeout, num_predict=num_predict,
        )
        if verbose:
            print(f"Using Ollama model: {model_name} "
                  f"(num_predict={num_predict})")
    except Exception as e:
        if verbose:
            print(f"Ollama fallback: {e}")
        from src.utils.llm_utils import get_llm
        return get_llm(remote=True)

    # Build fallback chain from the pre-warmed provider pool that the
    # rest of the pipeline uses (single source of truth — see
    # src/runtime/llm_provider.py::_get_provider_pool).
    providers: List[Tuple[str, Any]] = [
        ("ollama_deepseek_v3.1", primary),
    ]
    try:
        from src.runtime.llm_provider import _get_provider_pool
        pool = _get_provider_pool()

        # Groq and Anthropic aren't in the OpenAI-compatible
        # _REMOTE_PROVIDERS pool (they use their own langchain
        # packages). Construct them separately when keys exist —
        # Groq for fast 70B inference, Anthropic for strong reasoning.
        import yaml
        cfg: dict = {}
        mp = ROOT / "config/model_priority.yaml"
        if mp.exists():
            try:
                with open(mp) as f:
                    cfg = yaml.safe_load(f) or {}
            except Exception:
                pass

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            try:
                from langchain_groq import ChatGroq
                groq_model = (cfg.get("priority_groq") or
                                ["llama-3.3-70b-versatile"])[0]
                providers.append(("groq", ChatGroq(
                    model=groq_model, temperature=0.3, max_tokens=4096,
                )))
                if verbose:
                    print(f"Fallback ready: groq {groq_model}")
            except Exception as e:
                if verbose:
                    print(f"Fallback skipped (groq): {e}")

        anth_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if anth_key:
            try:
                from langchain_anthropic import ChatAnthropic
                anth_model = (cfg.get("priority_anthropic") or
                                ["claude-sonnet-4-20250514"])[0]
                providers.append(("anthropic", ChatAnthropic(
                    model=anth_model, api_key=anth_key,
                    temperature=0.3, max_tokens=4096,
                )))
                if verbose:
                    print(f"Fallback ready: anthropic {anth_model}")
            except Exception as e:
                if verbose:
                    print(f"Fallback skipped (anthropic): {e}")

        for pname, llm in pool.items():
            providers.append((pname, llm))
            if verbose:
                model = getattr(llm, "model", "?")
                print(f"Fallback ready: {pname} ({model})")
    except Exception as e:
        if verbose:
            print(f"Provider pool unavailable ({e}); primary only")

    if len(providers) == 1:
        if verbose:
            print("⚠️ No fallback providers configured (no API keys). "
                  "Primary 429s will surface as parse_error.")
        return primary

    # Wire in the shared health registry so rate-limit events feed
    # the circuit-breaker / load-spread logic used elsewhere.
    try:
        from src.runtime.provider_health import ProviderHealthRegistry
        registry = ProviderHealthRegistry.get_instance()
    except Exception:
        registry = None

    from src.utils.fallback_llm import FallbackLLM
    return FallbackLLM(providers, health_registry=registry)

def _load_all_ids():
    """Load the cached 400 ARC training puzzle IDs."""
    ids_file = ROOT / "data/arc_training_ids.json"
    if not ids_file.exists():
        return None
    with open(ids_file) as f:
        return json.load(f)


def _resolve_puzzle(token: str):
    """Resolve a token to a puzzle ID.

    Token can be:
      - 8-char hex puzzle ID (e.g. 99fa7670) — returned as-is
      - integer index into the cached training set
      - "last" — first puzzle from last run
    """
    token = token.strip()
    if token == "last":
        last = _load_last_run()
        if last and last.get("ids"):
            return last["ids"][0]
        return None

    # Numeric index
    if token.isdigit():
        idx = int(token)
        all_ids = _load_all_ids()
        if all_ids and 0 <= idx < len(all_ids):
            return all_ids[idx]
        return None

    # Treat as direct ID (8 hex chars typical, but don't enforce)
    return token


def _save_last_run(command: str, ids, **kwargs):
    """Persist the last run state for replay."""
    import time as _t
    state = {
        "command": command,
        "ids": list(ids) if ids else [],
        "timestamp": _t.time(),
        **kwargs,
    }
    LAST_RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LAST_RUN_FILE, "w") as f:
        json.dump(state, f, indent=2)


def _load_last_run():
    """Load the last run state, or None."""
    if not LAST_RUN_FILE.exists():
        return None
    try:
        with open(LAST_RUN_FILE) as f:
            return json.load(f)
    except Exception:
        return None


def cmd_help(args):
    print(USAGE)
    return 0


def cmd_tiers(args):
    from src.agents.arc_learner import ARCLearner
    print("Available transformer tiers:\n")
    print(f"  {'tier':<8} {'d_model':<8} {'heads':<6} {'layers':<7} "
          f"{'~params':<10}")
    print(f"  {'-'*8} {'-'*8} {'-'*6} {'-'*7} {'-'*10}")

    for name, (d, h, l) in ARCLearner.TRANSFORMER_TIERS.items():
        # Rough estimate using input_dim=1800
        from src.transformers.base import TransformerSpec, BaseTrainer
        spec = TransformerSpec(name='t', purpose='t', domain='arc',
                               input_dim=1800, d_model=d, nhead=h,
                               num_layers=l)
        trainer = BaseTrainer(spec)
        n_params = sum(p.numel() for p in trainer.model.parameters())
        default_mark = " (default)" if name == ARCLearner.DEFAULT_TIER else ""
        print(f"  {name:<8} d{d:<7} {h:<6} {l:<7} "
              f"{n_params:>9,}{default_mark}")
    return 0


def cmd_setup(args):
    """Train the screener fleet + solver transformer."""
    print("=== Setting up ARC solver ===\n")

    # Check Ollama is reachable
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags",
                                     timeout=3) as resp:
            tags = json.loads(resp.read().decode())
            has_deepseek = any("deepseek-v3.1:671b-cloud" in m.get("name", "")
                               for m in tags.get("models", []))
            if not has_deepseek:
                print("⚠️  deepseek-v3.1:671b-cloud not found in Ollama.")
                print("    Run: ollama pull deepseek-v3.1:671b-cloud")
    except Exception as e:
        print(f"⚠️  Cannot reach Ollama at localhost:11434: {e}")
        print("    Start Ollama with: ollama serve")
        return 1

    # Ensure puzzle IDs are cached
    ids_file = ROOT / "data/arc_training_ids.json"
    if not ids_file.exists():
        print("Fetching ARC-AGI-1 puzzle IDs from GitHub...")
        ids_file.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://api.github.com/repos/fchollet/ARC-AGI/"
               "contents/data/training")
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github.v3+json")
        req.add_header("User-Agent", "foci-arc-solver")
        with urllib.request.urlopen(req, timeout=30) as resp:
            contents = json.loads(resp.read().decode())
        ids = sorted([item["name"].replace(".json", "")
                      for item in contents if item["name"].endswith(".json")])
        with open(ids_file, "w") as f:
            json.dump(ids, f, indent=2)
        print(f"  Cached {len(ids)} puzzle IDs to {ids_file}")

    # Run the screener training
    import subprocess
    result = subprocess.run(
        [sys.executable, "-u", "tests/train_screeners.py",
         "--puzzles", str(args.puzzles)],
        cwd=str(ROOT),
    )
    return result.returncode


def cmd_solve(args):
    """Solve a single puzzle by ID, index, or 'last'."""
    pid = _resolve_puzzle(args.id)
    if pid is None:
        print(f"❌ Could not resolve puzzle: {args.id!r}")
        print("   Try an 8-char ID, a numeric index (0-399), or 'last'.")
        return 1
    print(f"🎯 Solving puzzle: {pid}\n")
    rc = _run_solver(ids=[pid], attempts=args.attempts,
                     tier=args.tier, parallel=False)
    _save_last_run("solve", [pid], attempts=args.attempts, tier=args.tier)
    return rc


def cmd_random(args):
    """Pick a random puzzle and solve."""
    all_ids = _load_all_ids()
    if all_ids is None:
        print("Run './tools/arc/arc.py setup' first to fetch puzzle IDs.")
        return 1
    random.seed(args.seed or None)
    pid = random.choice(all_ids)
    print(f"🎲 Random puzzle: {pid}\n")
    rc = _run_solver(ids=[pid], attempts=args.attempts,
                     tier=args.tier, parallel=False)
    _save_last_run("random", [pid], attempts=args.attempts, tier=args.tier)
    return rc


def cmd_batch(args):
    """Solve a batch of puzzles."""
    # Resolve batch puzzle IDs first so we can save them
    all_ids = _load_all_ids() or []
    test_file = ROOT / "data/arc_test_puzzles.json"
    if test_file.exists():
        with open(test_file) as f:
            base_ids = json.load(f)
    else:
        base_ids = all_ids
    batch_ids = base_ids[args.start:args.start + args.puzzles]
    rc = _run_solver(
        ids=batch_ids, attempts=args.attempts,
        tier=args.tier, parallel=args.parallel)
    _save_last_run("batch", batch_ids, start=args.start,
                   puzzles=args.puzzles, attempts=args.attempts,
                   tier=args.tier, parallel=args.parallel)
    return rc


def cmd_all(args):
    """Solve all 400 training puzzles."""
    all_ids = _load_all_ids() or []
    rc = _run_solver(
        ids=all_ids, attempts=args.attempts,
        tier=args.tier, parallel=args.parallel)
    _save_last_run("all", all_ids, attempts=args.attempts,
                   tier=args.tier, parallel=args.parallel)
    return rc


def cmd_list(args):
    """List puzzle IDs with their indices, paginated."""
    all_ids = _load_all_ids()
    if all_ids is None:
        print("Run './tools/arc/arc.py setup' first to fetch puzzle IDs.")
        return 1

    start = args.start
    count = args.count
    end = min(start + count, len(all_ids))

    print(f"=== ARC training puzzles ({start}-{end - 1} of "
          f"{len(all_ids)}) ===\n")

    # Pretty-print in 4 columns
    cols = 4
    for i in range(start, end, cols):
        row = []
        for j in range(cols):
            idx = i + j
            if idx >= end:
                break
            row.append(f"  [{idx:3d}] {all_ids[idx]}")
        print("".join(row))

    print(f"\nUse: ./tools/arc/arc.py solve <index>  or  ./tools/arc/arc.py solve <id>")
    print(f"Next page: ./tools/arc/arc.py list --start {end}")
    return 0


def cmd_last(args):
    """Show the last run."""
    last = _load_last_run()
    if not last:
        print("No previous run recorded.")
        return 1

    import time as _t
    age = _t.time() - last.get("timestamp", 0)
    age_str = _format_age(age)

    print(f"=== Last run ({age_str} ago) ===")
    print(f"  Command: {last.get('command', '?')}")
    print(f"  Puzzles: {len(last.get('ids', []))}")
    if last.get("ids"):
        ids = last["ids"]
        if len(ids) <= 10:
            print(f"  IDs:     {', '.join(ids)}")
        else:
            print(f"  IDs:     {', '.join(ids[:5])} ... "
                  f"({len(ids) - 5} more)")
    for k in ("tier", "attempts", "parallel", "start", "puzzles"):
        if k in last and last[k] is not None:
            print(f"  {k}: {last[k]}")
    print(f"\nReplay with: ./tools/arc/arc.py replay")
    return 0


def cmd_concepts(args):
    """Show DSL vocabulary and dataset stats."""
    from src.transformers.concept_transformer import (
        VOCAB, get_concept_dataset, get_concept_transformer,
    )

    dataset = get_concept_dataset()
    n_examples = dataset.count()

    ct = get_concept_transformer()
    loaded = ct.load() if not ct.is_loaded else True

    print("=== ConceptTransformer DSL ===\n")
    print(f"Vocabulary: {len(VOCAB)} tokens")
    print(f"Training examples: {n_examples}")
    print(f"Model loaded: {loaded}")

    # Group vocab by category for readability
    cats = [
        ("Operations (15)", VOCAB[:15]),
        ("Spatial properties (10)", VOCAB[15:25]),
        ("Object types (10)", VOCAB[25:35]),
        ("Colors (10)", VOCAB[35:45]),
        ("Size relations (5)", VOCAB[45:50]),
        ("Spatial relations (8)", VOCAB[50:58]),
        ("Quantity/structure (6)", VOCAB[58:64]),
    ]
    print("\nVocabulary by category:")
    for label, toks in cats:
        print(f"  {label}: {', '.join(toks)}")
    return 0


def cmd_train_concepts(args):
    """Retrain the ConceptTransformer on accumulated examples."""
    from src.transformers.concept_transformer import (
        get_concept_dataset, get_concept_transformer,
    )

    dataset = get_concept_dataset()
    n = dataset.count()
    if n < 5:
        print(f"Need at least 5 examples to train (have {n}).")
        print("Solve more puzzles successfully to accumulate training data.")
        return 1

    print(f"Loading {n} training examples...")
    examples = dataset.load_all()
    if not examples:
        print("Failed to load examples.")
        return 1

    ct = get_concept_transformer()
    metrics = ct.train(examples, epochs=args.epochs, verbose=True)

    print(f"\nDone. Model saved to models/concept_transformer.pth")
    print(f"  Final loss: {metrics.get('train_loss', 0):.4f}")
    print(f"  Examples:   {metrics.get('n_examples', 0)}")
    return 0


def cmd_bootstrap(args):
    """Bootstrap concept seq2seq training data via LLM translation."""
    import subprocess
    cmd = [sys.executable, "-u", "tests/bootstrap_concepts.py"]
    if args.ids:
        cmd += ["--ids", args.ids]
    elif args.all:
        cmd += ["--all"]
    else:
        cmd += ["--limit", str(args.limit), "--start", str(args.start)]
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def cmd_setup_corpus(args):
    """Fetch ARC puzzle IDs + populate the ArcDataStore (no Ollama).

    Subset of `setup` that skips the screener training + Ollama check
    — suitable for CI runners (GitHub Actions) or any environment
    without an LLM to hand.
    """
    import urllib.request
    import json as _json
    ids_file = ROOT / "data/arc_training_ids.json"
    if not ids_file.exists():
        print("Fetching ARC-AGI-1 puzzle IDs from GitHub...")
        ids_file.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://api.github.com/repos/fchollet/ARC-AGI/"
               "contents/data/training")
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github.v3+json")
        req.add_header("User-Agent", "foci-arc-solver")
        with urllib.request.urlopen(req, timeout=60) as resp:
            contents = _json.loads(resp.read().decode())
        ids = sorted([item["name"].replace(".json", "")
                      for item in contents if item["name"].endswith(".json")])
        with open(ids_file, "w") as f:
            _json.dump(ids, f, indent=2)
        print(f"  Cached {len(ids)} puzzle IDs → {ids_file}")
    with open(ids_file) as f:
        ids = _json.load(f)
    print(f"Populating ArcDataStore with {len(ids)} puzzles...")
    from src.runtime.arc_data_store import get_store
    store = get_store()
    fetched = 0
    for i, pid in enumerate(ids):
        puz = store.get_puzzle(pid)
        if puz is not None:
            fetched += 1
        if (i + 1) % 50 == 0:
            print(f"  fetched {i + 1}/{len(ids)}")
    print(f"  {fetched}/{len(ids)} puzzles in store")
    return 0


def cmd_bootstrap_symbolic(args):
    """Generate ConceptSeq2Seq training examples from symbolic solves.

    Unlike the LLM-based `bootstrap`, which produces noisy labels at
    ~$/puzzle, this scans the 400-puzzle ArcDataStore, runs every
    rule executor against each puzzle, and for every training-match
    generates a ground-truth (profile_vec, input_grid, concept_tokens)
    record via dsl_program_to_concept_tokens.

    Use after adding new DSL primitives to grow the training corpus
    with high-quality labels.
    """
    import sqlite3
    from src.runtime.arc_data_store import get_store
    from src.agents.arc_learner import ARCLearner
    from src.transformers.concept_seq2seq import (
        dsl_program_to_concept_tokens, append_training_example,
        training_data_count,
    )
    from src.transformers.screeners import (
        get_screener_fleet, encode_screener_profile,
    )

    # Build an uninitialized ARCLearner — bypass __init__ to skip its
    # side effects (LLM construction, signal-bus wiring, etc.) but still
    # get a real instance with the full method MRO. Survives any future
    # `self.<attr>` access in the executors. The previous hand-curated
    # Stub class only worked because the listed methods happened not to
    # touch instance state — fragile.
    stub = ARCLearner.__new__(ARCLearner)

    executors = [
        ARCLearner._solve_tiling_puzzle,
        ARCLearner._solve_geometric_puzzle,
        ARCLearner._solve_color_map_puzzle,
        ARCLearner._solve_crop_puzzle,
        ARCLearner._solve_gravity_puzzle,
        ARCLearner._solve_marker_crop_puzzle,
        ARCLearner._solve_split_merge_puzzle,
        ARCLearner._solve_periodic_fill_puzzle,
        ARCLearner._solve_object_level_puzzle,
    ]

    store = get_store()
    fleet = get_screener_fleet()
    if not (fleet.is_loaded or fleet.load_all()):
        print("⚠️ Screener fleet unavailable — profile_vec will be zero.")
    conn = sqlite3.connect(store.db_path)
    rows = conn.execute("SELECT puzzle_id FROM puzzles").fetchall()
    before = training_data_count()
    added = 0
    skipped_no_tokens = 0
    for (pid,) in rows:
        puz = store.get_puzzle(pid)
        if not puz:
            continue
        tr = puz.get("train", [])
        te = puz.get("test", [])
        if not tr or not te:
            continue
        # Try each executor; take first training-match
        matched = None
        for fn in executors:
            c = fn(stub, te[0]["input"], tr)
            if c and c.get("_training_match"):
                matched = c
                break
        if matched is None:
            continue
        program = matched.get("_program", [])
        tokens = dsl_program_to_concept_tokens(program)
        if not tokens:
            skipped_no_tokens += 1
            continue
        # Encode profile
        profile = fleet.screen(puz) if fleet.is_loaded else {}
        import numpy as np
        profile_vec = (encode_screener_profile(profile) if profile
                        else np.zeros(8, dtype=np.float32))
        append_training_example(
            profile_vec, te[0]["input"], tokens,
            source=f"symbolic:{matched.get('_source','?')}:{pid}",
        )
        added += 1
    after = training_data_count()
    print(f"symbolic bootstrap complete: "
          f"{added} new examples, {skipped_no_tokens} skipped "
          f"(no tokens from DSL mapping)")
    print(f"training data: {before} → {after} records "
          f"(+{after - before})")
    return 0


def cmd_train_remote(args):
    """Route a training job through the provider router (cache-aware)."""
    from src.training import TrainingJob, get_router
    from pathlib import Path

    if args.model != "seq2seq":
        print(f"unknown model: {args.model!r}. "
              "Supported: seq2seq (concept_seq2seq)")
        return 1

    # Build the TrainingJob for ConceptSeq2Seq
    from src.transformers.concept_seq2seq import (
        Seq2SeqConfig, TRAINING_DATA_PATH,
    )
    config = Seq2SeqConfig(
        d_model=args.d_model,
        nhead=args.nhead,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dim_ff=args.dim_ff or args.d_model * 2,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    ).to_dict()

    root = Path(__file__).resolve().parent
    job = TrainingJob(
        name="concept_seq2seq",
        code_paths=[root / "src/transformers/concept_seq2seq.py"],
        data_path=Path(TRAINING_DATA_PATH),
        config=config,
        output_path=root / "models" / "concept_seq2seq_latest.pth",
        needs_gpu=False,  # tiny model, CPU is fine
        estimated_hours=0.05,
    )

    router = get_router()
    print(f"→ [train-remote] {job.summary()}")
    try:
        artifact = router.run(
            job,
            force_rerun=args.force_rerun,
            prefer=args.provider if args.provider != "auto" else None,
        )
        print(f"→ [train-remote] artifact: {artifact}")
        return 0
    except Exception as e:
        print(f"✗ [train-remote] {e}")
        return 1


def cmd_train_consumption(args):
    """Report per-provider training hours used this month."""
    from src.training import ConsumptionTracker
    tracker = ConsumptionTracker()
    summary = tracker.summary()
    if not summary:
        print("(no training consumption recorded yet)")
        return 0
    print("training consumption (current month, hours):")
    for provider, hours in sorted(summary.items(),
                                    key=lambda kv: -kv[1]):
        print(f"  {provider:16s} {hours:.3f}h")
    print()
    print("recent jobs:")
    for row in tracker.recent(limit=10):
        print(f"  {row.provider:10s} {row.job_name:20s} "
              f"{row.elapsed_s:7.1f}s  cache={row.cache_key or '-'}")
    return 0


def cmd_train_cache(args):
    """Inspect or prune the training cache."""
    from src.training import TrainingCache
    cache = TrainingCache()
    entries = cache.list_entries()
    if args.prune is not None:
        removed = cache.prune(keep_last_n=args.prune)
        print(f"pruned {removed} cache entries (keeping last {args.prune})")
        return 0
    if not entries:
        print("(training cache is empty)")
        return 0
    print(f"training cache ({len(entries)} entries):")
    for e in entries:
        print(f"  {e.cache_key}  {e.job_name:20s} "
              f"provider={e.provider:10s}  "
              f"{e.elapsed_s:7.1f}s  "
              f"artifact={e.artifact_path.name}")
    return 0


def cmd_train_seq2seq(args):
    """Train one ConceptSeq2Seq experiment with the given config."""
    from src.transformers.concept_seq2seq import (
        Seq2SeqConfig, run_experiment, load_training_data,
        training_data_count,
    )

    n = training_data_count()
    if n < 5:
        print(f"Need at least 5 training examples (have {n}).")
        print("Run: ./tools/arc/arc.py bootstrap --limit 50")
        return 1

    print(f"Loading {n} training examples...")
    examples = load_training_data()
    if not examples:
        print("No examples loaded.")
        return 1

    config = Seq2SeqConfig(
        d_model=args.d_model,
        nhead=args.nhead,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dim_ff=args.dim_ff or args.d_model * 2,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        encoder_type=args.encoder_type,
    )

    # Reload examples with the right encoder shape — training_data_count()
    # above was encoder-agnostic, but the tensors must match the model.
    examples = load_training_data(encoder_type=config.encoder_type)
    print(f"\nConfig: {config.to_dict()}\n")
    record = run_experiment(config, examples, notes=args.notes or "")
    return 0


def cmd_extend_learner(args):
    """Run the LearnerExtender primitive proposer on a gap report."""
    from src.agents.learner_extender import LearnerExtender

    if not Path(args.gap_report).exists():
        print(f"❌ Gap report not found: {args.gap_report}")
        print("   Run scripts/mine_gaps.py first to produce one.")
        return 1

    model_name = args.llm_model or "deepseek-v3.1:671b-cloud"
    llm = _build_solver_llm(verbose=True, model_name=model_name)

    extender = LearnerExtender(llm)
    report = extender.run_over_gap_report(
        args.gap_report, limit=args.limit,
        max_retries=args.max_retries, verbose=True)

    Path(args.output).write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 60)
    print("EXTENDER SUMMARY")
    print("=" * 60)
    print(f"  attempted:        {report['n_attempted']}")
    print(f"  solved training:  {report['n_training_solved']}")
    print(f"  correct on test:  {report['n_test_correct']}")
    print(f"  status counts:    {report['status_counts']}")
    print(f"\nReport written to {args.output}")

    # Iteration 2: optionally auto-apply the first fully-solving proposal.
    if args.apply:
        from src.agents.learner_extender import (
            commit_proposal_to_branch, PrimitiveProposal,
        )
        # Find the first proposal that solves training AND (if a test
        # pair is available) passes the held-out test.
        chosen = None
        for p_dict in report.get("proposals", []):
            # Accept strictly solved training; prefer test_correct=True,
            # accept test_correct=None (no held-out available), skip False.
            if (p_dict.get("status") == "evaluated"
                    and p_dict.get("train_total", 0) > 0
                    and p_dict.get("train_matches") == p_dict.get(
                        "train_total")
                    and p_dict.get("test_input_correct") is not False):
                chosen = p_dict
                break
        if chosen is None:
            print("\n--apply: no proposal solved training fully; nothing "
                  "to apply.")
            return 0
        print(f"\n--apply: committing {chosen['name']!r} for "
              f"{chosen['puzzle_id']}")
        proposal = PrimitiveProposal(**{
            k: v for k, v in chosen.items()
            if k in PrimitiveProposal.__dataclass_fields__
        })
        result = commit_proposal_to_branch(
            proposal, branch_name=args.apply_branch, verbose=True)
        if result.get("applied"):
            print(f"  branch: {result['branch']}")
            print(f"  commit: {result['commit_sha']}")
            print("  push with: git push -u origin " + result["branch"])
        else:
            print(f"  ❌ apply failed: {result.get('error', '(unknown)')}")
            return 1
    return 0


def cmd_sweep(args):
    """Run a sweep of ConceptSeq2Seq configurations and log all results."""
    from src.transformers.concept_seq2seq import (
        Seq2SeqConfig, run_experiment, load_training_data,
        training_data_count,
    )

    n = training_data_count()
    if n < 5:
        print(f"Need at least 5 training examples (have {n}).")
        return 1

    examples = load_training_data()
    print(f"Loaded {len(examples)} examples\n")

    # Sweep grid: small to medium
    sweep_configs = [
        # (d_model, nhead, enc_layers, dec_layers, dim_ff)
        (16,  2, 1, 1, 32),    # smallest
        (24,  2, 1, 1, 48),
        (32,  2, 1, 1, 64),
        (32,  4, 1, 1, 64),
        (32,  2, 2, 1, 64),
        (32,  2, 1, 2, 64),
        (48,  4, 1, 1, 96),
        (64,  4, 2, 1, 128),
        (64,  4, 1, 2, 128),
        (64,  4, 2, 2, 128),
    ]

    if args.preset == "tiny":
        sweep_configs = sweep_configs[:4]
    elif args.preset == "full":
        pass  # all configs

    print(f"=== Running sweep of {len(sweep_configs)} configs "
          f"({args.epochs} epochs each) ===\n")

    for i, (d, h, el, dl, ff) in enumerate(sweep_configs):
        print(f"\n--- [{i+1}/{len(sweep_configs)}] d{d}/h{h}/enc{el}/dec{dl}/ff{ff} ---")
        cfg = Seq2SeqConfig(
            d_model=d, nhead=h, enc_layers=el, dec_layers=dl,
            dim_ff=ff, epochs=args.epochs,
            batch_size=args.batch_size, max_seq_len=16,
        )
        try:
            run_experiment(cfg, examples, notes=f"sweep:{args.preset}")
        except Exception as e:
            print(f"  ❌ Failed: {e}")

    print(f"\n=== Sweep complete. Run './tools/arc/arc.py experiments' to compare ===")
    return 0


def cmd_experiments(args):
    """List ConceptSeq2Seq experiment results."""
    from src.transformers.concept_seq2seq import ExperimentRegistry

    reg = ExperimentRegistry()
    records = reg.all()

    if not records:
        print("No experiments yet. Run: ./tools/arc/arc.py train-seq2seq")
        return 0

    # Sort by chosen metric
    sort_key = args.sort
    records.sort(key=lambda r: getattr(r, sort_key, 0),
                 reverse=(sort_key not in ("n_params", "train_time_s")))
    records = records[:args.limit]

    print(f"=== ConceptSeq2Seq Experiments ({len(records)} of "
          f"{len(reg.all())}) ===\n")
    print(f"{'id':<22} {'params':>8} {'tloss':>7} {'vloss':>7} "
          f"{'tok%':>6} {'em%':>6} {'time':>5} {'config':<25}")
    print("─" * 100)

    for r in records:
        cfg = r.config
        cfg_str = (f"d{cfg['d_model']}/h{cfg['nhead']}/"
                   f"e{cfg['enc_layers']}/d{cfg['dec_layers']}/"
                   f"f{cfg['dim_ff']}")
        print(f"{r.id:<22} {r.n_params:>8,} "
              f"{r.train_loss_final:>7.4f} {r.val_loss:>7.4f} "
              f"{r.token_accuracy:>5.1%} {r.exact_match:>5.1%} "
              f"{r.train_time_s:>4.0f}s {cfg_str:<25}")

    # Pareto frontier — the key view for finding limits
    pareto = reg.pareto()
    if pareto:
        print(f"\n{'='*100}")
        print("📈 PARETO FRONTIER  (smallest model that beats every prior accuracy tier)")
        print(f"{'='*100}")
        print(f"{'id':<22} {'params':>8} {'em%':>6} {'tok%':>6} {'config':<25}")
        print("─" * 70)
        for r in pareto:
            cfg = r.config
            cfg_str = (f"d{cfg['d_model']}/h{cfg['nhead']}/"
                       f"e{cfg['enc_layers']}/d{cfg['dec_layers']}")
            print(f"{r.id:<22} {r.n_params:>8,} "
                  f"{r.exact_match:>5.1%} {r.token_accuracy:>5.1%} "
                  f"{cfg_str:<25}")
        print("\nThis is the answer to 'what's the smallest model that works?'")

    return 0


def _puzzle_watchdog_worker(learner, pid, solve_kwargs, q):
    """Child entry-point for the per-puzzle wall-clock watchdog.

    Runs `learner.solve_arc_iterative(pid, **solve_kwargs)` and pushes the
    result dict — or the failure trace — onto the queue. Never raises:
    parent treats `(no message in queue, child died)` as a crash and
    converts it to an error result. Defined at module scope (rather than
    as a closure inside `cmd_solve_iter_batch`) so the spawn-context
    fallback can import it cleanly. The fork context (the default on
    POSIX) doesn't need this, but consistency is cheap.
    """
    try:
        r = learner.solve_arc_iterative(pid, **solve_kwargs)
        q.put(("ok", r))
    except BaseException as e:
        import traceback
        q.put(("err", repr(e), traceback.format_exc()))


def _solve_one_with_timeout(learner, pid, solve_kwargs, timeout_s):
    """Run one puzzle in a subprocess; kill if it exceeds `timeout_s`.

    Defense in depth on top of PR #459's per-pair SIGALRM watchdog. SIGALRM
    only covers `_evaluate_code`'s proposal exec — pathologies elsewhere in
    the iterative loop (composition-search blow-up, validator infinite
    loop, runaway iterative LLM call) can still wedge the parent. A
    process boundary bounds them at the OS level.

    Uses the `fork` context where available (cheap, ~50–200ms on macOS,
    ~10ms Linux, parent learner state visible via copy-on-write). Falls
    back to `spawn` on platforms without fork — `learner` has to be
    picklable in that case; if it isn't, the child will fail and the
    error is surfaced through the queue protocol.

    Returns:
        dict — same shape as `learner.solve_arc_iterative` on success;
        `{"status": "error", ...}` if the child timed out or crashed.
    """
    import multiprocessing
    import time as _time

    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:
        ctx = multiprocessing.get_context("spawn")

    q = ctx.Queue()
    started = _time.time()
    p = ctx.Process(
        target=_puzzle_watchdog_worker,
        args=(learner, pid, solve_kwargs, q),
    )
    p.start()
    p.join(timeout=timeout_s)

    if p.is_alive():
        # Timeout. Try graceful first, then SIGKILL.
        p.terminate()
        p.join(timeout=5)
        if p.is_alive():
            p.kill()
            p.join()
        return {
            "puzzle_id": pid,
            "status": "error",
            "error": f"exceeded puzzle timeout ({timeout_s}s)",
            "best_score": 0.0,
            "iterations": [],
            "elapsed_s": round(_time.time() - started, 2),
            "model_used": "?",
        }

    # Child finished. Drain the queue with a short read deadline so we
    # don't block forever if the child died before pushing anything.
    try:
        msg = q.get(timeout=2)
    except Exception:
        return {
            "puzzle_id": pid,
            "status": "error",
            "error": (f"child exit code={p.exitcode} but no result on "
                      f"queue"),
            "best_score": 0.0,
            "iterations": [],
            "elapsed_s": round(_time.time() - started, 2),
            "model_used": "?",
        }

    kind = msg[0]
    if kind == "ok":
        return msg[1]
    # err
    return {
        "puzzle_id": pid,
        "status": "error",
        "error": f"child crashed: {msg[1]}",
        "trace": msg[2] if len(msg) > 2 else "",
        "best_score": 0.0,
        "iterations": [],
        "elapsed_s": round(_time.time() - started, 2),
        "model_used": "?",
    }


def cmd_solve_iter_batch(args):
    """Run solve-iter on a batch of randomly-selected puzzles."""
    # Line-buffer stdout so per-puzzle progress shows up live in `tail -f`
    # instead of appearing in batches as the kernel decides to flush. The
    # 2026-05-01 wedge sat invisible for 4+ hours behind buffered output —
    # heartbeat showed the real state, but the log lagged 6 puzzles behind.
    sys.stdout.reconfigure(line_buffering=True)
    all_ids = _load_all_ids()
    if all_ids is None:
        print("Run './tools/arc/arc.py setup' first.")
        return 1

    random.seed(args.seed)
    if args.n >= len(all_ids):
        puzzle_ids = all_ids
    else:
        puzzle_ids = random.sample(all_ids, args.n)

    use_seq2seq = not getattr(args, "no_seq2seq_hint", False)
    eval_mode = not getattr(args, "no_eval_mode", False)
    tag = getattr(args, "tag", None)
    hint_label = "seq2seq=on" if use_seq2seq else "seq2seq=OFF"
    eval_label = "eval_mode=ON" if eval_mode else "eval_mode=off(learning)"
    print(f"=== solve-iter batch: {len(puzzle_ids)} random puzzles "
          f"(seed={args.seed}, {hint_label}, {eval_label}) ===\n")

    from src.runtime.llm_provider import LLMProvider, get_llm
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.arc_learner import ARCLearner
    from src.agents.analyst import AnalystAgent

    signal_bus = get_signal_bus()
    llm = _build_solver_llm(verbose=True)

    learner = ARCLearner(llm=llm, signal_bus=signal_bus)

    # Heartbeat so the process probe (./tools/arc/arc.py probe, Analyst, etc.)
    # can report progress, ETA, and current puzzle without shell-greps.
    from src.runtime.process_probe import (
        new_heartbeat, write_heartbeat, clear_heartbeat,
    )
    heartbeat = new_heartbeat(
        command="solve-iter-batch",
        items_total=len(puzzle_ids),
        tag=tag,
    )
    heartbeat.extras = {
        "seed": args.seed,
        "max_iterations": args.max_iterations,
        "use_seq2seq_hint": use_seq2seq,
        "eval_mode": eval_mode,
    }
    heartbeat.phase = "running"
    write_heartbeat(heartbeat)

    results = []
    try:
        for i, pid in enumerate(puzzle_ids):
            print(f"\n──── [{i+1}/{len(puzzle_ids)}] {pid} ────")
            heartbeat.current_item = pid
            heartbeat.updated_at = __import__("time").time()
            write_heartbeat(heartbeat)
            try:
                solve_kwargs = dict(
                    max_iterations=args.max_iterations,
                    parallel_candidates=args.parallel_candidates,
                    score_threshold=args.score_threshold,
                    diversity_window=args.diversity_window,
                    use_seq2seq_hint=use_seq2seq,
                    eval_mode=eval_mode,
                    extend_on_failure=getattr(
                        args, "extend_on_failure", False),
                    auto_apply_viable=getattr(
                        args, "auto_apply_viable", False),
                )
                puzzle_timeout = getattr(args, "puzzle_timeout", 0) or 0
                if puzzle_timeout > 0:
                    r = _solve_one_with_timeout(
                        learner, pid, solve_kwargs, puzzle_timeout)
                else:
                    r = learner.solve_arc_iterative(pid, **solve_kwargs)
                icon = {"correct": "✅", "wrong": "❌",
                        "parse_error": "⚠️", "error": "💥"
                        }.get(r["status"], "?")
                print(f"  {icon} {r['status']} "
                      f"(best={r['best_score']:.3f}, "
                      f"iters={len(r['iterations'])}, "
                      f"{r['elapsed_s']}s)")
                results.append(r)
                heartbeat.recent_events.append({
                    "puzzle_id": pid,
                    "status": r["status"],
                    "best_score": round(r.get("best_score", 0), 3),
                    "model_used": r.get("model_used", "?"),
                    "elapsed_s": r.get("elapsed_s", 0),
                })
            except Exception as e:
                print(f"  💥 exception: {e}")
                results.append({"puzzle_id": pid, "status": "error",
                                "error": str(e)})
                heartbeat.recent_events.append({
                    "puzzle_id": pid, "status": "error", "error": str(e),
                })
            # Keep only the last N events to cap heartbeat file size
            if len(heartbeat.recent_events) > 10:
                heartbeat.recent_events = heartbeat.recent_events[-10:]
            heartbeat.items_done = len(results)
            heartbeat.updated_at = __import__("time").time()
            write_heartbeat(heartbeat)
        heartbeat.phase = "finishing"
        write_heartbeat(heartbeat)
    finally:
        # Always drop the heartbeat on exit (clean or exception) —
        # stale files on disk are still detectable via list_stale_heartbeats
        # but we prefer the cleanup path to fire.
        clear_heartbeat(heartbeat.pid)

    # Summary
    total = len(results)
    correct = sum(1 for r in results if r.get("status") == "correct")
    wrong = sum(1 for r in results if r.get("status") == "wrong")
    errors = sum(1 for r in results
                 if r.get("status") in ("error", "parse_error"))
    avg_t = (sum(r.get("elapsed_s", 0) for r in results) / total
             if total else 0)
    print(f"\n{'='*60}")
    print(f"BATCH RESULTS")
    print(f"{'='*60}")
    print(f"  correct: {correct}/{total} ({correct / max(total, 1) * 100:.0f}%)")
    print(f"  wrong:   {wrong}")
    print(f"  errors:  {errors}")
    print(f"  avg time: {avg_t:.0f}s/puzzle")

    # Per-puzzle
    print("\nPer-puzzle:")
    for r in results:
        icon = {"correct": "✅", "wrong": "❌",
                "parse_error": "⚠️", "error": "💥"
                }.get(r.get("status"), "?")
        print(f"  {icon} {r.get('puzzle_id', '?')}: "
              f"best={r.get('best_score', 0):.3f}")

    # Save results — tag keeps ablation runs in separate files
    if tag:
        out_path = ROOT / "data" / f"solve_iter_batch_results_{tag}.json"
    else:
        out_path = ROOT / "data" / "solve_iter_batch_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "timestamp": __import__("time").time(),
            "seed": args.seed,
            "n_puzzles": total,
            "correct": correct,
            "use_seq2seq_hint": use_seq2seq,
            "eval_mode": eval_mode,
            "tag": tag,
            "results": [{k: v for k, v in r.items() if k != "iterations"}
                        for r in results],
        }, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")

    _save_last_run("solve-iter-batch",
                    [r.get("puzzle_id", "?") for r in results],
                    seed=args.seed,
                    max_iterations=args.max_iterations,
                    parallel_candidates=args.parallel_candidates)
    return 0 if correct > 0 else 1


def _build_remote_llm(provider: str, model: str):
    """Construct a LangChain chat model for a remote provider.

    Called by cmd_solve_iter_remote (GitHub Actions entrypoint).
    Keeps the provider fan-out in one place so new providers are a
    one-line addition. Reads the relevant API key from the environment.
    """
    import os
    provider = provider.lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            api_key=os.environ["ANTHROPIC_API_KEY"],
            temperature=0.3, timeout=300, max_tokens=8192,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=os.environ["OPENAI_API_KEY"],
            temperature=0.3, timeout=300, max_tokens=8192,
        )
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            temperature=0.3, timeout=300, max_tokens=8192,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model,
            api_key=os.environ["GROQ_API_KEY"],
            temperature=0.3, timeout=300, max_tokens=8192,
        )
    raise ValueError(
        f"Unknown provider {provider!r}; expected one of "
        "anthropic, openai, openrouter, groq")


def cmd_solve_iter_remote(args):
    """Run the iterative solver against a remote LLM on a list of puzzles.

    This is the GitHub Actions entrypoint (see solve-remote.yml). It
    expects a plain-text file with one puzzle ID per line and a
    provider/model choice, and writes results to
    data/solve_iter_batch_results_<tag>.json.
    """
    from pathlib import Path
    import time as _t

    puzzle_list_path = Path(args.puzzle_list)
    if not puzzle_list_path.exists():
        print(f"❌ puzzle list not found: {puzzle_list_path}")
        return 1
    puzzle_ids = [
        line.strip() for line in puzzle_list_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not puzzle_ids:
        print("❌ puzzle list is empty")
        return 1

    print(f"=== solve-iter-remote: {len(puzzle_ids)} puzzles via "
          f"{args.llm_provider} / {args.llm_model} ===\n")

    from src.runtime.signal_bus import get_signal_bus
    from src.agents.arc_learner import ARCLearner

    try:
        llm = _build_remote_llm(args.llm_provider, args.llm_model)
    except KeyError as e:
        print(f"❌ missing API key env var: {e}")
        return 2
    except Exception as e:
        print(f"❌ could not build LLM: {e}")
        return 2

    learner = ARCLearner(llm=llm, signal_bus=get_signal_bus())

    results = []
    for i, pid in enumerate(puzzle_ids):
        print(f"\n──── [{i+1}/{len(puzzle_ids)}] {pid} ────")
        t0 = _t.time()
        try:
            r = learner.solve_arc_iterative(
                pid,
                max_iterations=args.max_iterations,
                test_tool_budget=args.test_tool_budget,
                eval_mode=True,  # GHA runs are reproducible; no feedback writes
                extend_on_failure=getattr(
                    args, "extend_on_failure", False),
            )
            icon = {"correct": "✅", "wrong": "❌",
                    "parse_error": "⚠️", "error": "💥"
                    }.get(r["status"], "?")
            print(f"  {icon} {r['status']} "
                  f"(best={r.get('best_score', 0):.3f}, "
                  f"iters={len(r.get('iterations', []))}, "
                  f"{r.get('elapsed_s', _t.time() - t0):.1f}s)")
            results.append(r)
        except Exception as e:
            print(f"  💥 exception: {e}")
            results.append({
                "puzzle_id": pid, "status": "error", "error": str(e),
                "elapsed_s": _t.time() - t0,
            })

    total = len(results)
    correct = sum(1 for r in results if r.get("status") == "correct")
    wrong = sum(1 for r in results if r.get("status") == "wrong")
    errors = sum(1 for r in results
                  if r.get("status") in ("error", "parse_error"))
    print(f"\n{'='*60}\nBATCH RESULTS\n{'='*60}")
    print(f"  correct: {correct}/{total} "
          f"({correct / max(total, 1) * 100:.0f}%)")
    print(f"  wrong:   {wrong}")
    print(f"  errors:  {errors}")

    tag = getattr(args, "tag", None) or "remote"
    out_path = ROOT / "data" / f"solve_iter_batch_results_{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "timestamp": _t.time(),
            "provider": args.llm_provider,
            "model": args.llm_model,
            "max_iterations": args.max_iterations,
            "test_tool_budget": args.test_tool_budget,
            "n_puzzles": total,
            "correct": correct,
            "tag": tag,
            "results": [
                {k: v for k, v in r.items() if k != "iterations"}
                for r in results
            ],
        }, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")
    return 0 if correct > 0 else 1


def cmd_solve_iter(args):
    """Solve a puzzle using the iterative LLM↔transformer conversation loop."""
    pid = _resolve_puzzle(args.id)
    if pid is None:
        print(f"❌ Could not resolve puzzle: {args.id!r}")
        return 1
    print(f"🎯 Iteratively solving puzzle: {pid}\n")

    from src.runtime.llm_provider import LLMProvider, get_llm
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.arc_learner import ARCLearner
    from src.agents.analyst import AnalystAgent

    signal_bus = get_signal_bus()
    model_name = (getattr(args, "llm_model", None)
                  or "deepseek-v3.1:671b-cloud")
    llm = _build_solver_llm(verbose=True, model_name=model_name)

    learner = ARCLearner(llm=llm, signal_bus=signal_bus)
    analyst = AnalystAgent(signal_bus=signal_bus, llm=llm)

    result = learner.solve_arc_iterative(
        pid,
        max_iterations=args.max_iterations,
        parallel_candidates=args.parallel_candidates,
        score_threshold=args.score_threshold,
        diversity_window=args.diversity_window,
        eval_mode=getattr(args, "eval_mode", False),
        extend_on_failure=getattr(args, "extend_on_failure", False),
    )

    # Summary
    icon = {"correct": "✅", "wrong": "❌", "parse_error": "⚠️",
            "error": "💥"}.get(result["status"], "?")
    print(f"\n{'='*60}")
    print(f"RESULT: {icon} {result['status']}")
    print(f"  best_iteration: {result['best_iteration']}")
    print(f"  best_score:     {result['best_score']:.3f}")
    print(f"  iterations:     {len(result['iterations'])}")
    print(f"  elapsed:        {result['elapsed_s']}s")
    print(f"  rule:           {result.get('rule_description', '')[:80]}")

    _save_last_run("solve-iter", [pid],
                   max_iterations=args.max_iterations,
                   parallel_candidates=args.parallel_candidates)
    return 0 if result["status"] == "correct" else 1


def cmd_probe(args):
    """Report the state of running ARC pipeline processes."""
    from src.runtime.process_probe import (
        probe_report, clean_stale_heartbeats,
    )
    if getattr(args, "clean_stale", False):
        removed = clean_stale_heartbeats()
        print(f"Removed {removed} stale heartbeat file(s).")
    print(probe_report(
        match_cmd=args.match,
        stale_threshold_s=args.stale_threshold,
    ))
    return 0


def cmd_state(args):
    """Snapshot / restore / list the learner's mutable state files."""
    from src.runtime.state_snapshot import (
        snapshot, restore, list_snapshots, delete_snapshot,
    )
    action = args.action
    if action == "snapshot":
        m = snapshot(args.label, note=args.note)
        n_present = sum(1 for e in m["entries"] if e.get("present"))
        n_total = len(m["entries"])
        print(f"✅ snapshot '{args.label}' — {n_present}/{n_total} state "
              f"files captured")
        for e in m["entries"]:
            if e.get("present"):
                print(f"   {e['source']} — {e['size_bytes']} bytes, "
                      f"sha256 {e['sha256'][:12]}…")
            else:
                print(f"   {e['source']} — (absent on disk)")
        return 0
    if action == "restore":
        result = restore(args.label)
        print(f"✅ restored snapshot '{args.label}' — "
              f"{len(result['restored'])} files")
        for p in result["restored"]:
            print(f"   {p}")
        if result["missing_in_snapshot"]:
            print("⚠ files absent in snapshot (live versions untouched):")
            for p in result["missing_in_snapshot"]:
                print(f"   {p}")
        return 0
    if action == "list":
        snaps = list_snapshots()
        if not snaps:
            print("(no snapshots)")
            return 0
        import datetime as _dt
        for s in snaps:
            ts = _dt.datetime.fromtimestamp(
                s["created_at"]).strftime("%Y-%m-%d %H:%M")
            note = f" — {s['note']}" if s["note"] else ""
            print(f"  {s['label']:<30} {ts}  "
                  f"{s['files']} files, "
                  f"{s['total_bytes']:,} bytes{note}")
        return 0
    if action == "delete":
        delete_snapshot(args.label)
        print(f"✅ deleted snapshot '{args.label}'")
        return 0
    print(f"unknown state action: {action}")
    return 2


def cmd_data(args):
    """Show ArcDataStore stats, vacuum, or prune."""
    from src.runtime.arc_data_store import get_store
    store = get_store()

    if args.action == "vacuum":
        print("Vacuuming database...")
        store.vacuum()
        print("Done.")
        return 0

    if args.action == "prune":
        deleted = store.prune_unused(min_hits=args.min_hits)
        print(f"Pruned LLM cache entries (≤{args.min_hits} hits): "
              f"{deleted['llm_deleted']}")
        return 0

    if args.action == "invalidate-screeners":
        n = store.invalidate_screener_cache()
        print(f"Cleared {n} screener cache entries.")
        return 0

    # Default: show stats
    stats = store.stats()
    print("=" * 60)
    print("ARC DATA STORE")
    print("=" * 60)
    print(f"\n  DB: {stats['db_path']}")
    print(f"  Size: {stats['db_size_kb']:.1f} KB\n")

    pz = stats["puzzles"]
    print(f"📦 Puzzle cache:")
    print(f"   {pz['count']} puzzles, {pz['bytes'] / 1024:.1f} KB, "
          f"{pz['hits']} hits")

    llm = stats["llm_cache"]
    print(f"\n🤖 LLM cache:")
    print(f"   {llm['count']} entries, {llm['bytes'] / 1024:.1f} KB, "
          f"{llm['hits']} hits")
    if llm.get("by_model"):
        print(f"   By model:")
        for m in llm["by_model"]:
            print(f"     {m['model']}: {m['n']} entries, {m['hits']} hits")

    scr = stats["screener_cache"]
    print(f"\n🔍 Screener cache:")
    print(f"   {scr['count']} entries, {scr['bytes'] / 1024:.1f} KB, "
          f"{scr['hits']} hits")

    print(f"\nCommands:")
    print(f"  ./tools/arc/arc.py data vacuum                reclaim disk space")
    print(f"  ./tools/arc/arc.py data prune [--min-hits N]  remove unused LLM cache entries")
    print(f"  ./tools/arc/arc.py data invalidate-screeners  clear screener cache after retraining")
    return 0


def cmd_replay(args):
    """Re-run the last command with the same arguments."""
    last = _load_last_run()
    if not last:
        print("No previous run to replay.")
        return 1

    ids = last.get("ids", [])
    if not ids:
        print("Last run has no puzzle IDs to replay.")
        return 1

    print(f"🔁 Replaying last run: {last.get('command')} "
          f"({len(ids)} puzzles)\n")

    return _run_solver(
        ids=ids,
        attempts=last.get("attempts", 1),
        tier=last.get("tier"),
        parallel=last.get("parallel", False),
    )


def _format_age(seconds: float) -> str:
    """Format a duration in human-readable form."""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds / 60)}m"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h"
    return f"{int(seconds / 86400)}d"


def cmd_status(args):
    """Show last run results + fleet health."""
    print("=" * 60)
    print("ARC SOLVER STATUS")
    print("=" * 60)

    # Last results
    results_file = ROOT / "data/arc_solver_results.json"
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        total = len(results)
        correct = sum(1 for r in results if r.get("status") == "correct")
        wrong = sum(1 for r in results if r.get("status") == "wrong")
        errors = sum(1 for r in results
                     if r.get("status") in ("error", "parse_error"))
        print(f"\n📊 Last run: {correct}/{total} "
              f"({correct / total * 100:.0f}%)" if total else "\nNo results yet")
        if total:
            print(f"   Wrong: {wrong}, Errors: {errors}")
            avg_t = sum(r.get("elapsed_s", 0) for r in results) / total
            print(f"   Avg time: {avg_t:.0f}s/puzzle")
    else:
        print("\n📊 No results yet. Run './tools/arc/arc.py solve <id>' first.")

    # Strategy rules count
    strategies = ROOT / "config/knowledge/arc-solver.yaml"
    if strategies.exists():
        import yaml
        with open(strategies) as f:
            data = yaml.safe_load(f)
        n_rules = len(data.get("coder_rules", []))
        print(f"\n📚 Strategy rules: {n_rules}")

    # Fleet health via Analyst
    try:
        from src.runtime.signal_bus import get_signal_bus
        from src.agents.analyst import AnalystAgent
        analyst = AnalystAgent(signal_bus=get_signal_bus())

        print()
        print(analyst.analyze(scope="screeners"))
        print()
        print(analyst.analyze(scope="transformer_activity"))
    except Exception as e:
        print(f"\n⚠️  Analyst unavailable: {e}")

    return 0


def _run_solver(ids=None, puzzles=5, start=0, attempts=1,
                tier=None, parallel=False, all_puzzles=False):
    """Shared solver invocation."""
    from src.runtime.llm_provider import LLMProvider, get_llm
    from src.runtime.signal_bus import get_signal_bus
    from src.agents.arc_learner import ARCLearner
    from src.agents.analyst import AnalystAgent

    # Resolve puzzle IDs
    if ids is None:
        ids_file = ROOT / "data/arc_training_ids.json"
        test_file = ROOT / "data/arc_test_puzzles.json"
        if all_puzzles and ids_file.exists():
            with open(ids_file) as f:
                puzzle_ids = json.load(f)
        elif test_file.exists():
            with open(test_file) as f:
                all_ids = json.load(f)
            puzzle_ids = all_ids[start:start + puzzles]
        else:
            print("Run './tools/arc/arc.py setup' first to cache puzzle IDs.")
            return 1
    else:
        puzzle_ids = ids

    if not puzzle_ids:
        print("No puzzles to solve.")
        return 1

    print(f"=== Solver: {len(puzzle_ids)} puzzles, "
          f"tier={tier or 'tiny'}, attempts={attempts}"
          f"{', parallel' if parallel else ''} ===\n")

    # Build LLM
    signal_bus = get_signal_bus()
    model_pool = None

    try:
        llm = _build_solver_llm(verbose=True)

        if parallel:
            from langchain_ollama import ChatOllama
            model_pool = [("deepseek-v3.1:671b-cloud", llm)]
            for name in ["qwen3:4b", "llama3.2:latest"]:
                try:
                    model_pool.append((name, ChatOllama(
                        model=name,
                        base_url="http://localhost:11434",
                        temperature=0.3, timeout=300, num_predict=8192,
                    )))
                except Exception:
                    pass
            print(f"Parallel pool: {len(model_pool)} workers")
    except Exception as e:
        print(f"Ollama fallback: {e}")
        llm = get_llm(remote=True)

    # Solve
    learner = ARCLearner(llm=llm, signal_bus=signal_bus)
    analyst = AnalystAgent(signal_bus=signal_bus, llm=llm)
    results = learner.solve_arc_batch(
        puzzle_ids, max_attempts=attempts,
        parallel=parallel, model_pool=model_pool, tier=tier)

    # Analyst report
    print("\n" + "=" * 60)
    print("ANALYST REPORT")
    print("=" * 60)
    print(analyst.analyze(scope="arc_results"))
    print()
    print(analyst.analyze(scope="transformer_activity"))

    correct = sum(1 for r in results if r["status"] == "correct")
    return 0 if correct > 0 else 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="arc.py",
        description="Loki ARC-AGI solver CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run './tools/arc/arc.py help' for detailed examples.",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    # setup
    p_setup = sub.add_parser("setup", help="Train screeners + solver transformer")
    p_setup.add_argument("--puzzles", type=int, default=100)
    p_setup.set_defaults(func=cmd_setup)

    # solve
    p_solve = sub.add_parser("solve", help="Solve a puzzle by ID")
    p_solve.add_argument("id", help="Puzzle ID (e.g. 99fa7670)")
    p_solve.add_argument("--attempts", type=int, default=1)
    p_solve.add_argument("--tier", choices=["micro", "tiny", "small",
                                             "medium", "large"], default=None)
    p_solve.set_defaults(func=cmd_solve)

    # random
    p_rand = sub.add_parser("random", help="Solve a random puzzle")
    p_rand.add_argument("--attempts", type=int, default=1)
    p_rand.add_argument("--seed", type=int, default=None)
    p_rand.add_argument("--tier", choices=["micro", "tiny", "small",
                                            "medium", "large"], default=None)
    p_rand.set_defaults(func=cmd_random)

    # batch
    p_batch = sub.add_parser("batch", help="Solve a batch of puzzles")
    p_batch.add_argument("--puzzles", type=int, default=5)
    p_batch.add_argument("--start", type=int, default=0)
    p_batch.add_argument("--attempts", type=int, default=2)
    p_batch.add_argument("--parallel", action="store_true")
    p_batch.add_argument("--tier", choices=["micro", "tiny", "small",
                                             "medium", "large"], default=None)
    p_batch.set_defaults(func=cmd_batch)

    # all
    p_all = sub.add_parser("all", help="Solve all 400 training puzzles")
    p_all.add_argument("--attempts", type=int, default=2)
    p_all.add_argument("--parallel", action="store_true")
    p_all.add_argument("--tier", choices=["micro", "tiny", "small",
                                           "medium", "large"], default=None)
    p_all.set_defaults(func=cmd_all)

    # status
    p_status = sub.add_parser("status", help="Show results + fleet health")
    p_status.set_defaults(func=cmd_status)

    # list
    p_list = sub.add_parser("list", help="List puzzles with indices")
    p_list.add_argument("--start", type=int, default=0)
    p_list.add_argument("--count", type=int, default=40)
    p_list.set_defaults(func=cmd_list)

    # last
    p_last = sub.add_parser("last", help="Show the last run")
    p_last.set_defaults(func=cmd_last)

    # replay
    p_replay = sub.add_parser("replay", help="Re-run the last command")
    p_replay.set_defaults(func=cmd_replay)

    # tiers
    p_tiers = sub.add_parser("tiers", help="List transformer tiers")
    p_tiers.set_defaults(func=cmd_tiers)

    # concepts
    p_concepts = sub.add_parser("concepts",
                                 help="Show DSL vocabulary + dataset stats")
    p_concepts.set_defaults(func=cmd_concepts)

    # train-concepts
    p_train = sub.add_parser("train-concepts",
                              help="Retrain ConceptTransformer on accumulated data")
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.set_defaults(func=cmd_train_concepts)

    # bootstrap (LLM → seq2seq training data)
    p_bs = sub.add_parser("bootstrap",
                           help="Bootstrap concept seq2seq dataset via LLM")
    p_bs.add_argument("--limit", type=int, default=50)
    p_bs.add_argument("--start", type=int, default=0)
    p_bs.add_argument("--all", action="store_true")
    p_bs.add_argument("--ids", type=str, default=None)
    p_bs.set_defaults(func=cmd_bootstrap)

    # bootstrap-symbolic
    p_bss = sub.add_parser(
        "bootstrap-symbolic",
        help="Generate ConceptSeq2Seq training examples from symbolic-"
             "solver hits (deterministic ground truth, no LLM)")
    p_bss.set_defaults(func=cmd_bootstrap_symbolic)

    # setup-corpus
    p_sc = sub.add_parser(
        "setup-corpus",
        help="Fetch ARC puzzle IDs + populate ArcDataStore "
             "(CI-friendly: no Ollama, no LLM)")
    p_sc.set_defaults(func=cmd_setup_corpus)

    # train-remote (router-based, cache-aware)
    p_tr = sub.add_parser(
        "train-remote",
        help="Route a training job through the provider router "
             "(local + Lightning + Kaggle + GitHub Actions), "
             "cache results keyed on code+data+config")
    p_tr.add_argument("model", choices=["seq2seq"],
                       help="Which model to train")
    p_tr.add_argument("--provider", default="auto",
                       choices=["auto", "local", "lightning", "kaggle", "github"],
                       help="Preferred provider (falls back on budget exhaustion)")
    p_tr.add_argument("--force-rerun", dest="force_rerun",
                       action="store_true",
                       help="Skip cache lookup and retrain from scratch")
    # seq2seq hyperparameters (mirror train-seq2seq)
    p_tr.add_argument("--d-model", dest="d_model", type=int, default=32)
    p_tr.add_argument("--nhead", type=int, default=2)
    p_tr.add_argument("--enc-layers", dest="enc_layers", type=int, default=1)
    p_tr.add_argument("--dec-layers", dest="dec_layers", type=int, default=1)
    p_tr.add_argument("--dim-ff", dest="dim_ff", type=int, default=0)
    p_tr.add_argument("--dropout", type=float, default=0.1)
    p_tr.add_argument("--max-seq-len", dest="max_seq_len",
                       type=int, default=16)
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--batch-size", dest="batch_size",
                       type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.set_defaults(func=cmd_train_remote)

    # train-consumption
    p_tc = sub.add_parser(
        "train-consumption",
        help="Show per-provider training hours used this month")
    p_tc.set_defaults(func=cmd_train_consumption)

    # train-cache
    p_tcache = sub.add_parser(
        "train-cache", help="Inspect or prune the training artifact cache")
    p_tcache.add_argument("--prune", type=int, default=None,
                           help="Keep only the N most recent entries")
    p_tcache.set_defaults(func=cmd_train_cache)

    # train-seq2seq
    p_s2s = sub.add_parser("train-seq2seq",
                            help="Train one ConceptSeq2Seq experiment")
    p_s2s.add_argument("--d-model", dest="d_model", type=int, default=32)
    p_s2s.add_argument("--nhead", type=int, default=2)
    p_s2s.add_argument("--enc-layers", dest="enc_layers", type=int, default=1)
    p_s2s.add_argument("--dec-layers", dest="dec_layers", type=int, default=1)
    p_s2s.add_argument("--dim-ff", dest="dim_ff", type=int, default=0)
    p_s2s.add_argument("--dropout", type=float, default=0.1)
    p_s2s.add_argument("--max-seq-len", dest="max_seq_len", type=int, default=16)
    p_s2s.add_argument("--epochs", type=int, default=50)
    p_s2s.add_argument("--batch-size", dest="batch_size", type=int, default=16)
    p_s2s.add_argument("--lr", type=float, default=1e-3)
    p_s2s.add_argument("--encoder-type", dest="encoder_type",
                        choices=["row", "cell2d"], default="row",
                        help="Encoder architecture (row: legacy, "
                             "cell2d: per-cell tokens with 2D PE)")
    p_s2s.add_argument("--notes", type=str, default="")
    p_s2s.set_defaults(func=cmd_train_seq2seq)

    # sweep
    p_sweep = sub.add_parser("sweep",
                              help="Sweep configurations and log results")
    p_sweep.add_argument("--preset", choices=["tiny", "default", "full"],
                          default="default")
    p_sweep.add_argument("--epochs", type=int, default=50)
    p_sweep.add_argument("--batch-size", dest="batch_size", type=int, default=16)
    p_sweep.set_defaults(func=cmd_sweep)

    # solve-iter
    p_si = sub.add_parser("solve-iter",
                           help="Iterative LLM↔transformer solve loop")
    p_si.add_argument("id", help="Puzzle ID or index")
    p_si.add_argument("--max-iterations", dest="max_iterations",
                       type=int, default=8)
    p_si.add_argument("--parallel-candidates", dest="parallel_candidates",
                       type=int, default=3)
    p_si.add_argument("--score-threshold", dest="score_threshold",
                       type=float, default=0.95)
    p_si.add_argument("--diversity-window", dest="diversity_window",
                       type=int, default=2)
    p_si.add_argument("--eval-mode", dest="eval_mode",
                       action="store_true",
                       help="Disable in-place concept + validator feedback "
                            "writes so the run is reproducible (default: "
                            "learning enabled)")
    p_si.add_argument("--llm-model", dest="llm_model", type=str, default=None,
                       help="Ollama model to use (e.g. qwen3:4b). "
                            "Default: deepseek-v3.1:671b-cloud.")
    p_si.add_argument("--extend-on-failure", dest="extend_on_failure",
                       action="store_true",
                       help="On a Phase-1 miss (status wrong/parse_error), "
                            "invoke LearnerExtender.propose_primitive on the "
                            "puzzle. Proposes only — never writes to dsl.py. "
                            "Costs one extra LLM call per failed puzzle.")
    p_si.set_defaults(func=cmd_solve_iter)

    # solve-iter-batch
    p_sib = sub.add_parser("solve-iter-batch",
                            help="Iterative solver on N random puzzles")
    p_sib.add_argument("--n", type=int, default=20)
    p_sib.add_argument("--seed", type=int, default=42)
    p_sib.add_argument("--max-iterations", dest="max_iterations",
                        type=int, default=5)
    p_sib.add_argument("--parallel-candidates", dest="parallel_candidates",
                        type=int, default=3)
    p_sib.add_argument("--score-threshold", dest="score_threshold",
                        type=float, default=0.95)
    p_sib.add_argument("--diversity-window", dest="diversity_window",
                        type=int, default=2)
    p_sib.add_argument("--no-seq2seq-hint", dest="no_seq2seq_hint",
                        action="store_true",
                        help="Disable the ConceptSeq2Seq DSL hint in the "
                             "iterative prompt (for ablation runs)")
    p_sib.add_argument("--no-eval-mode", dest="no_eval_mode",
                        action="store_true",
                        help="Re-enable in-place feedback writes during the "
                             "batch (default: eval_mode ON, writes disabled "
                             "for reproducibility)")
    p_sib.add_argument("--tag", dest="tag", type=str, default=None,
                        help="Tag appended to the results JSON filename")
    p_sib.add_argument("--extend-on-failure", dest="extend_on_failure",
                        action="store_true",
                        help="On a Phase-1 miss, invoke "
                             "LearnerExtender.propose_primitive per puzzle. "
                             "Proposes only — never writes to dsl.py. "
                             "Costs one extra LLM call per failed puzzle.")
    p_sib.add_argument("--auto-apply-viable", dest="auto_apply_viable",
                        action="store_true",
                        help="When --extend-on-failure produces a viable "
                             "(full-match) proposal AND a small in-batch "
                             "sanity sweep is clean, auto-apply it to "
                             "dsl.py + arc_learner.py and flip this "
                             "puzzle's verdict to correct. Mutates source "
                             "files mid-batch — review the diff before "
                             "committing. Off by default.")
    p_sib.add_argument("--puzzle-timeout", dest="puzzle_timeout",
                        type=int, default=0,
                        help="Per-puzzle wall-clock ceiling in seconds. "
                             "When > 0, each puzzle's solve_arc_iterative "
                             "runs in a forked subprocess that's killed "
                             "after this many seconds and reported as an "
                             "error. Defense in depth on top of #459's "
                             "per-pair SIGALRM watchdog (which only "
                             "covers proposal exec). Default 0 (disabled) "
                             "to avoid the ~50–200ms fork overhead per "
                             "puzzle on macOS — set e.g. 600 to bound "
                             "worst-case at 10 min.")
    p_sib.set_defaults(func=cmd_solve_iter_batch)

    # solve-iter-remote — GitHub Actions entry point
    p_sir = sub.add_parser(
        "solve-iter-remote",
        help="Iterative solver against a remote LLM (Anthropic/OpenAI/"
             "OpenRouter/Groq). Used by .github/workflows/solve-remote.yml.")
    p_sir.add_argument("--puzzle-list", dest="puzzle_list", required=True,
                        help="Path to a text file, one puzzle ID per line.")
    p_sir.add_argument("--llm-provider", dest="llm_provider", required=True,
                        choices=["anthropic", "openai", "openrouter", "groq"])
    p_sir.add_argument("--llm-model", dest="llm_model", required=True,
                        help="Model name for the chosen provider.")
    p_sir.add_argument("--max-iterations", dest="max_iterations",
                        type=int, default=4)
    p_sir.add_argument("--test-tool-budget", dest="test_tool_budget",
                        type=int, default=6,
                        help="Max ```test blocks the LLM may execute per "
                             "iteration. 0 disables the TEST protocol.")
    p_sir.add_argument("--tag", dest="tag", type=str, default=None,
                        help="Tag appended to the results JSON filename")
    p_sir.add_argument("--extend-on-failure", dest="extend_on_failure",
                        action="store_true",
                        help="On a Phase-1 miss, invoke "
                             "LearnerExtender.propose_primitive per puzzle. "
                             "Proposes only — never writes to dsl.py.")
    p_sir.set_defaults(func=cmd_solve_iter_remote)

    # probe
    p_probe = sub.add_parser(
        "probe",
        help="Report the state of running ARC pipeline processes")
    p_probe.add_argument(
        "--match", default="arc.py",
        help="Substring to match in process command lines")
    p_probe.add_argument(
        "--stale-threshold", dest="stale_threshold", type=float,
        default=300.0,
        help="Heartbeat age (seconds) past which a process is "
             "flagged as possibly wedged")
    p_probe.add_argument(
        "--clean-stale", dest="clean_stale", action="store_true",
        help="Remove heartbeat files for dead or stuck processes")
    p_probe.set_defaults(func=cmd_probe)

    # data
    # state: snapshot/restore the learner's mutable state
    p_state = sub.add_parser(
        "state",
        help="Snapshot/restore learner state (concept dataset, "
             "validator weights). See `state -h` for actions.")
    p_state.add_argument(
        "action",
        choices=["snapshot", "restore", "list", "delete"])
    p_state.add_argument("label", nargs="?", default=None,
                          help="snapshot label (required for "
                               "snapshot/restore/delete)")
    p_state.add_argument("--note", default=None,
                          help="optional free-text note on snapshot")
    p_state.set_defaults(func=cmd_state)

    p_data = sub.add_parser("data",
                             help="Inspect/manage the ArcDataStore cache")
    p_data.add_argument("action", nargs="?", default="stats",
                         choices=["stats", "vacuum", "prune",
                                  "invalidate-screeners"])
    p_data.add_argument("--min-hits", dest="min_hits", type=int, default=0)
    p_data.set_defaults(func=cmd_data)

    # experiments
    p_exp = sub.add_parser("experiments",
                            help="List ConceptSeq2Seq experiment results")
    p_exp.add_argument("--limit", type=int, default=20)
    p_exp.add_argument("--sort", choices=["exact_match", "token_accuracy",
                                            "n_params", "val_loss",
                                            "train_loss_final", "train_time_s"],
                       default="exact_match")
    p_exp.set_defaults(func=cmd_experiments)

    # extend-learner — LLM primitive proposer for primitive_gap puzzles
    p_ext = sub.add_parser(
        "extend-learner",
        help="Propose new DSL primitives for primitive_gap puzzles "
             "(Iteration 1: proposer only, no codebase mutation)")
    p_ext.add_argument("--gap-report", type=str,
                        default="/tmp/gap_report_full.json",
                        help="Path to a gap report JSON produced by "
                             "scripts/mine_gaps.py")
    p_ext.add_argument("--limit", type=int, default=5,
                        help="Max number of primitive_gap puzzles to "
                             "propose for (default: 5)")
    p_ext.add_argument("--output", type=str,
                        default="/tmp/extender_report.json",
                        help="Where to write the structured proposal report")
    p_ext.add_argument("--llm-model", dest="llm_model", type=str,
                        default=None,
                        help="Override the Ollama primary model "
                             "(fallback chain still applies)")
    p_ext.add_argument("--max-retries", dest="max_retries", type=int,
                        default=2,
                        help="Max retry-with-feedback attempts per "
                             "puzzle after the first try (default: 2, "
                             "so up to 3 total LLM calls per puzzle)")
    p_ext.add_argument("--apply", action="store_true",
                        help="Apply the first proposal that fully "
                             "solves training (and passes held-out "
                             "test if provided) to src/transformers/"
                             "dsl.py + commit on a feature branch. "
                             "Never pushes.")
    p_ext.add_argument("--apply-branch", dest="apply_branch", type=str,
                        default=None,
                        help="Override the auto-generated branch "
                             "name (default: extender/<pid>-<op_name>)")
    p_ext.set_defaults(func=cmd_extend_learner)

    # help
    p_help = sub.add_parser("help", help="Show detailed help")
    p_help.set_defaults(func=cmd_help)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "func", None):
        print(USAGE)
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
