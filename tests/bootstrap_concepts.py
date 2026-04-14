#!/usr/bin/env python3
"""Bootstrap ConceptSeq2Seq training data via LLM translation.

For each ARC training puzzle, asks the LLM to produce a DSL token sequence
that describes its transformation rule. Saves (encoder_input, token_ids)
records to data/concept_seq2seq_training.jsonl for seq2seq training.

Usage:
    python tests/bootstrap_concepts.py [--limit 50] [--start 0]
    python tests/bootstrap_concepts.py --all
"""
import json
import sys
import time
import argparse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transformers.concept_seq2seq import (
    VOCAB, CONCEPT_TOKENS, ARG_TOKENS, parse_dsl_text,
    append_training_example, training_data_count,
)
from src.transformers.screeners import (
    get_screener_fleet, encode_screener_profile,
)

ARC_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"


PROMPT_SYSTEM = """You are translating ARC-AGI puzzle transformation rules into a fixed DSL token vocabulary.

Output ONLY a space-separated sequence of tokens from the vocabulary below. Do not write any prose, explanation, or punctuation. Stop when you've described the rule. Maximum 16 tokens.

Vocabulary (use only these tokens):
{vocab_concepts}

Argument tokens (numbers, rotation angles):
{vocab_args}

Examples of valid output:
  rotate 90
  swap blue red
  copy rectangle corner
  fill background black
  count unique
  extract dominant region

Format rules:
- Use lowercase only
- Tokens separated by single spaces
- No commas, parentheses, or other punctuation
- Operations first, then objects, then properties/colors
- Be concise (3-10 tokens typical)
"""


def fetch_puzzle(puzzle_id: str) -> dict:
    url = f"{ARC_BASE}/{puzzle_id}.json"
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode())


def format_puzzle_for_llm(puzzle: dict) -> str:
    """Compact puzzle representation for translation."""
    parts = []
    for i, ex in enumerate(puzzle["train"]):
        inp = ex["input"]
        out = ex["output"]
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])
        parts.append(f"Example {i+1}: {h_in}x{w_in} → {h_out}x{w_out}")
        parts.append("Input:")
        for row in inp:
            parts.append(" ".join(str(c) for c in row))
        parts.append("Output:")
        for row in out:
            parts.append(" ".join(str(c) for c in row))
        parts.append("")
    return "\n".join(parts)


def build_translation_prompt(puzzle: dict) -> str:
    vocab_concepts = ", ".join(CONCEPT_TOKENS)
    vocab_args = ", ".join(ARG_TOKENS)
    system = PROMPT_SYSTEM.format(
        vocab_concepts=vocab_concepts, vocab_args=vocab_args)
    user = ("Translate the transformation rule of this ARC puzzle into "
            "DSL tokens:\n\n" + format_puzzle_for_llm(puzzle) +
            "\n\nDSL tokens:")
    return system + "\n\n" + user


def main():
    parser = argparse.ArgumentParser(description="Bootstrap concept training data via LLM")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated puzzle IDs")
    args = parser.parse_args()

    # Load puzzle IDs
    if args.ids:
        puzzle_ids = [x.strip() for x in args.ids.split(",")]
    else:
        ids_file = Path("data/arc_training_ids.json")
        if not ids_file.exists():
            print("Run ./arc.py setup first to cache puzzle IDs.")
            return 1
        with open(ids_file) as f:
            all_ids = json.load(f)
        if args.all:
            puzzle_ids = all_ids
        else:
            puzzle_ids = all_ids[args.start:args.start + args.limit]

    print(f"=== Bootstrapping concept dataset on {len(puzzle_ids)} puzzles ===\n")
    print(f"  Existing examples: {training_data_count()}")

    # LLM
    from langchain_ollama import ChatOllama
    llm = ChatOllama(
        model="deepseek-v3.1:671b-cloud",
        base_url="http://localhost:11434",
        temperature=0.2, timeout=120, num_predict=128,
    )
    print(f"  LLM: deepseek-v3.1:671b-cloud\n")

    # Screener fleet
    fleet = get_screener_fleet()
    fleet.load_all()

    successful = 0
    failed = 0
    start_time = time.time()

    for i, pid in enumerate(puzzle_ids):
        try:
            puzzle = fetch_puzzle(pid)
        except Exception as e:
            print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: fetch failed ({e})")
            failed += 1
            continue

        # Get screener profile
        profile = fleet.screen(puzzle) if fleet.is_loaded else {}
        profile_vec = encode_screener_profile(profile)

        # LLM translation
        try:
            prompt = build_translation_prompt(puzzle)
            response = llm.invoke(prompt)
            text = response.content.strip()
        except Exception as e:
            print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: LLM failed ({e})")
            failed += 1
            continue

        # Parse tokens
        tokens = parse_dsl_text(text)
        if not tokens:
            print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: ⚠️  no valid tokens "
                  f"(raw: {text[:60]!r})")
            failed += 1
            continue

        # Save: use the first test input as the encoder grid
        # (puzzles often have one test, sometimes more)
        test_grid = puzzle["test"][0]["input"]
        append_training_example(profile_vec, test_grid, tokens,
                                  source=text)
        successful += 1

        elapsed = time.time() - start_time
        rate = (i + 1) / max(elapsed, 1)
        eta = (len(puzzle_ids) - i - 1) / max(rate, 0.01)
        print(f"  [{i+1}/{len(puzzle_ids)}] {pid}: ✅ "
              f"{' '.join(tokens[:8])}{'...' if len(tokens) > 8 else ''} "
              f"(rate={rate:.1f}/s, eta={int(eta)}s)")

    print(f"\n=== Bootstrap complete ===")
    print(f"  Successful: {successful}")
    print(f"  Failed:     {failed}")
    print(f"  Total examples in dataset: {training_data_count()}")
    print(f"  Elapsed: {int(time.time() - start_time)}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
