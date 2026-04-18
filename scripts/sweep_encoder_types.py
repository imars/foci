#!/usr/bin/env python3
"""One-off sweep: compare encoder_type={row, cell2d} across two model sizes
on the bootstrap corpus (data/concept_seq2seq_training.jsonl).

Logs results to the standard experiment registry (data/concept_experiments.jsonl)
but passes save_latest=False so the production concept_seq2seq_latest.pth
checkpoint is not clobbered by a diagnostic run. Promote the winner
manually after reviewing metrics.

Run from the main repo root (so the relative data/ and models/ paths
resolve to the shared artifacts):

    cd /Users/ian/dev/projects/agents/foci
    PYTHONPATH=/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/brave-raman-178175 \\
        python scripts/sweep_encoder_types.py
"""
from __future__ import annotations

import sys
import time

# Worktree override — ensures we import the patched concept_seq2seq
WORKTREE = "/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/brave-raman-178175"
if WORKTREE not in sys.path:
    sys.path.insert(0, WORKTREE)

from src.transformers.concept_seq2seq import (  # noqa: E402
    Seq2SeqConfig,
    load_training_data,
    run_experiment,
)


SWEEP = [
    # (label, config kwargs)
    ("row-d32-L2",    dict(d_model=32, nhead=2, enc_layers=2, dec_layers=2,
                            dim_ff=64,  epochs=50, batch_size=16,
                            encoder_type="row")),
    ("row-d64-L2",    dict(d_model=64, nhead=4, enc_layers=2, dec_layers=2,
                            dim_ff=128, epochs=50, batch_size=16,
                            encoder_type="row")),
    ("cell2d-d32-L1", dict(d_model=32, nhead=2, enc_layers=1, dec_layers=1,
                            dim_ff=64,  epochs=25, batch_size=16,
                            encoder_type="cell2d")),
    ("cell2d-d64-L1", dict(d_model=64, nhead=4, enc_layers=1, dec_layers=1,
                            dim_ff=128, epochs=15, batch_size=8,
                            encoder_type="cell2d")),
]


def main() -> int:
    results = []
    overall_start = time.time()
    for label, kwargs in SWEEP:
        cfg = Seq2SeqConfig(**kwargs)
        examples = load_training_data(encoder_type=cfg.encoder_type)
        print(f"\n=== {label} "
              f"(encoder={cfg.encoder_type}, d={cfg.d_model}, "
              f"h={cfg.nhead}, L={cfg.enc_layers}/{cfg.dec_layers}, "
              f"ep={cfg.epochs}) ===")
        print(f"  corpus: {len(examples)} examples")
        t0 = time.time()
        rec = run_experiment(
            cfg, examples,
            notes=f"sweep/{label}",
            verbose=True,
            save_latest=False,
        )
        elapsed = time.time() - t0
        results.append((label, rec, elapsed))
        print(f"  → {label}: exact_match={rec.exact_match:.1%}, "
              f"token_acc={rec.token_accuracy:.1%}, "
              f"val_loss={rec.val_loss:.4f}, "
              f"wall={elapsed:.0f}s")

    total = time.time() - overall_start
    print("\n\n=========== SWEEP SUMMARY ===========")
    print(f"{'label':<18} {'params':>8} {'tok_acc':>8} "
          f"{'exact':>7} {'val_loss':>9} {'wall_s':>7}")
    for label, rec, elapsed in results:
        print(f"{label:<18} {rec.n_params:>8,} "
              f"{rec.token_accuracy:>7.1%} "
              f"{rec.exact_match:>6.1%} "
              f"{rec.val_loss:>9.4f} "
              f"{elapsed:>7.0f}")
    print(f"\nTotal wall: {total:.0f}s ({total/60:.1f} min)")

    # Highlight best run by exact_match
    best = max(results, key=lambda r: r[1].exact_match)
    print(f"\nBest by exact_match: {best[0]} ({best[1].exact_match:.1%}) "
          f"→ {best[1].model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
