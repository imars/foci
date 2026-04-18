#!/usr/bin/env python3
"""Failure analysis: bucket wrong puzzles from a solve_iter batch by rule
family signal, both from the LLM's rule_description (keywords) and from
mechanical properties of train-pair transformations (shape change,
color addition, spatial pattern).

Goal: produce a ranked "missing primitives" list — what capability, if
added to the DSL, would most reduce the failure count?

Consumes: data/solve_iter_batch_results_<tag>.json
Emits:    stdout report + optional JSON dump of per-puzzle labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


# Keyword → bucket mapping. Ordered: first match wins (most specific first).
KEYWORD_BUCKETS = [
    ("fill",           [r"fill", r"flood", r"inpaint", r"complete the interior",
                         r"fill\s+(in|the|with|all)", r"filled\s+region"]),
    ("symmetry",       [r"symmetr", r"mirror", r"reflect(?! the)", r"axis of symmetry",
                         r"complete the pattern", r"make.*symmetric"]),
    ("gravity",        [r"gravit", r"fall", r"drop", r"slide", r"settle"]),
    ("tile_repeat",    [r"tile", r"repeat", r"replicat", r"periodic", r"tessellat"]),
    ("object_extract", [r"(extract|keep|isolate|select)(?:\s+the)?\s+(largest|smallest|unique|odd|one)",
                         r"remove\s+all\s+(but|except)", r"find\s+the\s+odd"]),
    ("object_count",   [r"count\s+the", r"number\s+of", r"how\s+many"]),
    ("color_map",      [r"recolor", r"color\s+map", r"replace.*color",
                         r"swap\s+colors", r"color\s+substitu"]),
    ("color_by_size",  [r"color.*by.*size", r"size.*determines.*color",
                         r"largest.*color", r"smallest.*color"]),
    ("connect",        [r"connect", r"line\s+between", r"draw\s+a\s+line",
                         r"join", r"bridge"]),
    ("crop_frame",     [r"crop", r"bounding\s+box", r"trim", r"frame"]),
    ("scale_resize",   [r"scale", r"resize", r"zoom", r"enlarge", r"shrink"]),
    ("rotate",         [r"rotat", r"turn\s+\d+"]),
    ("overlay",        [r"overlay", r"combine\s+(two|the)", r"xor", r"intersect",
                         r"union"]),
    ("path",           [r"path", r"route", r"trajectory", r"travel", r"move.*toward"]),
    ("counting_color", [r"(count|number).*color"]),
    ("diagonal",       [r"diagonal", r"anti-diagonal"]),
    ("spread_propagate",[r"spread", r"propagat", r"emanate", r"radiate",
                         r"ripple", r"grow\s+out", r"expand\s+from"]),
    ("alternating",    [r"alternat"]),
    ("frame_border",   [r"border", r"outline", r"frame\s+around", r"perimeter"]),
    ("center_shift",   [r"center", r"centroid", r"middle"]),
]


def bucket_description(desc: str) -> list[str]:
    """Return matched bucket names for a rule description (may be empty)."""
    import re
    if not desc:
        return []
    text = desc.lower()
    hits = []
    for name, pats in KEYWORD_BUCKETS:
        for p in pats:
            if re.search(p, text):
                hits.append(name)
                break
    return hits


def mechanical_features(train_pairs: list) -> dict:
    """Cheap structural features of train input/output pairs.

    Returns per-pair aggregates: shape_change, color_additions,
    color_removals, size_ratio, has_new_colors, etc.
    """
    import numpy as np
    out = {
        "any_shape_change": False,
        "all_same_shape": True,
        "avg_size_ratio": 1.0,
        "max_new_colors": 0,
        "max_removed_colors": 0,
        "output_denser": False,  # more non-zero cells in output
        "output_sparser": False,
    }
    ratios = []
    added_colors = []
    removed_colors = []
    densifies = 0
    sparsifies = 0
    for pair in train_pairs:
        inp = np.array(pair["input"], dtype=np.int64)
        out_ = np.array(pair["output"], dtype=np.int64)
        if inp.shape != out_.shape:
            out["any_shape_change"] = True
            out["all_same_shape"] = False
        ratio = (out_.size / max(inp.size, 1))
        ratios.append(ratio)
        in_colors = set(int(c) for c in np.unique(inp))
        out_colors = set(int(c) for c in np.unique(out_))
        added_colors.append(len(out_colors - in_colors))
        removed_colors.append(len(in_colors - out_colors))
        in_nz = int(np.count_nonzero(inp))
        out_nz = int(np.count_nonzero(out_))
        if out_nz > in_nz * 1.2:
            densifies += 1
        elif out_nz < in_nz * 0.8:
            sparsifies += 1
    if ratios:
        out["avg_size_ratio"] = round(sum(ratios) / len(ratios), 2)
    if added_colors:
        out["max_new_colors"] = max(added_colors)
    if removed_colors:
        out["max_removed_colors"] = max(removed_colors)
    out["output_denser"] = densifies > len(train_pairs) / 2
    out["output_sparser"] = sparsifies > len(train_pairs) / 2
    return out


def load_puzzle(puzzle_id: str, store_path: Path) -> dict | None:
    """Load a puzzle's train pairs from ArcDataStore (sqlite)."""
    import sqlite3
    try:
        conn = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True)
        cur = conn.execute(
            "SELECT data FROM puzzles WHERE puzzle_id = ?", (puzzle_id,))
        row = cur.fetchone()
        conn.close()
        if not row:
            return None
        return json.loads(row[0])
    except Exception as e:
        print(f"[warn] load_puzzle {puzzle_id}: {e}", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch",
                     default="/Users/ian/dev/projects/agents/foci/data/"
                              "solve_iter_batch_results_sweep100-seed42.json")
    ap.add_argument("--store",
                     default="/Users/ian/dev/projects/agents/foci/data/arc_store.db")
    ap.add_argument("--dump-labels",
                     help="Write per-puzzle bucket labels to this JSON file")
    ap.add_argument("--show-samples", type=int, default=2,
                     help="Show N sample rule_descriptions per top bucket")
    args = ap.parse_args()

    data = json.loads(Path(args.batch).read_text())
    results = data.get("results", [])
    wrong = [r for r in results if r.get("status") == "wrong"]
    errors = [r for r in results if r.get("status") == "error"]
    correct = [r for r in results if r.get("status") == "correct"]
    n = data.get("n_puzzles", len(results))

    print(f"=== Failure analysis: {args.batch.split('/')[-1]} ===")
    print(f"  n={n} correct={len(correct)} wrong={len(wrong)} "
          f"errors={len(errors)} solve_rate={len(correct)/max(n,1):.1%}\n")

    # ---------- Keyword bucketing on rule_description ----------
    desc_buckets: dict[str, list[str]] = defaultdict(list)
    unbucketed: list[tuple[str, str]] = []
    per_puzzle_labels = {}

    for r in wrong:
        pid = r["puzzle_id"]
        desc = r.get("rule_description") or ""
        hits = bucket_description(desc)
        per_puzzle_labels[pid] = {"keyword_buckets": hits,
                                    "desc_snippet": desc[:160]}
        if hits:
            for h in hits:
                desc_buckets[h].append(pid)
        else:
            unbucketed.append((pid, desc[:160]))

    print("--- Rule-description keyword buckets (multi-label) ---")
    print(f"{'bucket':<20} {'wrong':>6}  share")
    total_wrong = len(wrong) or 1
    sorted_buckets = sorted(
        desc_buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    for name, pids in sorted_buckets:
        share = len(pids) / total_wrong
        print(f"{name:<20} {len(pids):>6}  {share:>5.1%}")
    print(f"{'(unbucketed)':<20} {len(unbucketed):>6}  "
          f"{len(unbucketed)/total_wrong:>5.1%}\n")

    # ---------- Mechanical features ----------
    print("--- Mechanical features of wrong puzzles ---")
    shape_change = 0
    denser = 0
    sparser = 0
    new_colors = 0
    big_size_grow = 0   # output much larger
    big_size_shrink = 0 # output much smaller
    same_shape_color_only = 0
    mech_labels = {}
    loaded = 0

    for r in wrong:
        pid = r["puzzle_id"]
        puzzle = load_puzzle(pid, Path(args.store))
        if not puzzle or "train" not in puzzle:
            continue
        loaded += 1
        feats = mechanical_features(puzzle["train"])
        mech_labels[pid] = feats
        if feats["any_shape_change"]:
            shape_change += 1
            if feats["avg_size_ratio"] >= 2.0:
                big_size_grow += 1
            elif feats["avg_size_ratio"] <= 0.5:
                big_size_shrink += 1
        else:
            if feats["max_new_colors"] == 0 and feats["max_removed_colors"] == 0:
                same_shape_color_only += 1
        if feats["output_denser"]:
            denser += 1
        if feats["output_sparser"]:
            sparser += 1
        if feats["max_new_colors"] > 0:
            new_colors += 1

    def pct(x): return f"{x/max(loaded,1):.1%}"
    print(f"  loaded puzzles: {loaded}/{len(wrong)}")
    print(f"  shape change in any pair:     {shape_change:>4}  {pct(shape_change)}")
    print(f"    - output >=2× size:         {big_size_grow:>4}  {pct(big_size_grow)}")
    print(f"    - output <=0.5× size:       {big_size_shrink:>4}  {pct(big_size_shrink)}")
    print(f"  same shape, colors only:      {same_shape_color_only:>4}  {pct(same_shape_color_only)}")
    print(f"  output denser (≥20% more nz): {denser:>4}  {pct(denser)}")
    print(f"  output sparser:               {sparser:>4}  {pct(sparser)}")
    print(f"  introduces new colors:        {new_colors:>4}  {pct(new_colors)}\n")

    # ---------- Sample descriptions from top buckets ----------
    print("--- Sample rule_descriptions per top bucket ---")
    for name, pids in sorted_buckets[:5]:
        print(f"\n[{name}]  ({len(pids)} wrong)")
        shown = 0
        for pid in pids:
            if shown >= args.show_samples:
                break
            desc = per_puzzle_labels[pid]["desc_snippet"]
            print(f"  {pid}: {desc}")
            shown += 1

    if unbucketed:
        print("\n[unbucketed] samples:")
        for pid, desc in unbucketed[:args.show_samples * 2]:
            print(f"  {pid}: {desc}")

    # ---------- Optional dump ----------
    if args.dump_labels:
        dump = {}
        for pid in per_puzzle_labels:
            d = dict(per_puzzle_labels[pid])
            d["mechanical"] = mech_labels.get(pid, {})
            dump[pid] = d
        Path(args.dump_labels).write_text(json.dumps(dump, indent=2))
        print(f"\nDumped labels to {args.dump_labels}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
