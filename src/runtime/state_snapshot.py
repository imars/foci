"""Snapshot + restore the learner's mutable state.

The learner maintains three on-disk caches that evolve as puzzles
are solved:

  data/concept_training.jsonl        — concept-transformer examples
  data/concept_seq2seq_training.jsonl — seq2seq examples
  data/validator_weights.json        — per-puzzle-type validator weights

Together these constitute the "soul" of the learner — the accumulated
feedback that shapes every future prediction. Running the same
benchmark twice can produce different answers because each run
nudges these files.

`eval_mode` (see solve_arc_iterative) prevents writes during
benchmark runs. Snapshots are the companion: freeze a known-good
state, run experiments, restore on demand. Use cases:

  - Capture a "golden" state before risky training
  - A/B compare different feedback policies without polluting history
  - Un-rotate drift victims (puzzles that used to solve but no
    longer do after intervening side-batches) by rolling back

Snapshots live under data/state_snapshots/<label>/ with a
manifest.json recording the source files, sizes, and sha256 for
cheap-to-verify equivalence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional


# Files that make up the mutable learner state. Adding another file
# here is the only change required to include it in snapshots.
STATE_FILES: List[Path] = [
    Path("data/concept_training.jsonl"),
    Path("data/concept_seq2seq_training.jsonl"),
    Path("data/validator_weights.json"),
]

SNAPSHOT_ROOT = Path("data/state_snapshots")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(label: str,
             note: Optional[str] = None) -> Dict[str, object]:
    """Copy the current state files into a labeled snapshot directory.

    Returns the manifest dict written to disk.
    """
    if not label or any(c in label for c in "/\\ \t\n"):
        raise ValueError(
            f"snapshot label must be non-empty and path-safe: {label!r}")
    snap_dir = SNAPSHOT_ROOT / label
    snap_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for src in STATE_FILES:
        if not src.exists():
            entries.append({
                "source": str(src),
                "present": False,
            })
            continue
        dest = snap_dir / src.name
        shutil.copy2(src, dest)
        entries.append({
            "source": str(src),
            "present": True,
            "size_bytes": src.stat().st_size,
            "sha256": _sha256(src),
        })

    manifest = {
        "label": label,
        "created_at": time.time(),
        "note": note or "",
        "entries": entries,
    }
    (snap_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2))
    return manifest


def restore(label: str) -> Dict[str, object]:
    """Copy a snapshot's files back into the live state, atomically.

    Returns a summary dict with the files restored and any that were
    absent in the snapshot (those are left untouched in the live
    state so callers can notice the gap).
    """
    snap_dir = SNAPSHOT_ROOT / label
    manifest_path = snap_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"snapshot {label!r} not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    restored: List[str] = []
    missing: List[str] = []
    for entry in manifest["entries"]:
        src_path = Path(entry["source"])
        snap_file = snap_dir / src_path.name
        if not entry.get("present") or not snap_file.exists():
            missing.append(str(src_path))
            continue
        src_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: write to sidecar then rename.
        sidecar = src_path.with_suffix(src_path.suffix + ".restoring")
        shutil.copy2(snap_file, sidecar)
        sidecar.replace(src_path)
        restored.append(str(src_path))

    return {
        "label": label,
        "restored": restored,
        "missing_in_snapshot": missing,
    }


def list_snapshots() -> List[Dict[str, object]]:
    """Return manifest summaries for every snapshot on disk."""
    if not SNAPSHOT_ROOT.exists():
        return []
    out = []
    for p in sorted(SNAPSHOT_ROOT.iterdir()):
        manifest_path = p / "manifest.json"
        if not manifest_path.exists():
            continue
        m = json.loads(manifest_path.read_text())
        total_bytes = sum(
            e.get("size_bytes", 0) for e in m.get("entries", []))
        out.append({
            "label": m["label"],
            "created_at": m["created_at"],
            "note": m.get("note", ""),
            "files": sum(1 for e in m["entries"] if e.get("present")),
            "total_bytes": total_bytes,
        })
    return out


def delete_snapshot(label: str) -> None:
    """Remove a snapshot directory. Errors if it doesn't exist."""
    snap_dir = SNAPSHOT_ROOT / label
    if not snap_dir.exists():
        raise FileNotFoundError(f"snapshot {label!r} not found")
    shutil.rmtree(snap_dir)
