"""process_probe — runtime introspection for ARC pipeline processes.

Two layers:

  External probe
    Scans `ps` for running `./tools/arc/arc.py` processes and extracts pid, command
    line, wall time, CPU time, RSS memory. Works on any running process,
    no instrumentation required.

  Heartbeat protocol
    Long-running commands voluntarily write progress JSON to
    data/.process_heartbeat_<pid>.json after each unit of work. The
    probe reads these for rich progress info (items done, current
    item, ETA, recent events). Heartbeats are atomic
    (write-temp-then-rename) and cleaned up on normal exit.

Any caller — the `arc.py probe` CLI, the Analyst agent, a dashboard
skill — can use the same `probe_processes()` / `probe_report()` API.

Non-goals:
  - No external process control (no kill, no pause). This module only
    observes. Destructive actions are the caller's job and should go
    through explicit user approval.
  - No long-term history. The probe is a point-in-time snapshot. If
    you want history, poll repeatedly and aggregate externally.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Keep heartbeat state alongside the ArcDataStore so everything
# pipeline-adjacent lives in one place.
_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
_HEARTBEAT_PREFIX = ".process_heartbeat_"


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------

@dataclass
class HeartbeatInfo:
    """Progress snapshot written by long-running commands."""
    pid: int
    command: str                       # e.g. "solve-iter-batch"
    tag: Optional[str]                 # e.g. "seq2seq_off"
    phase: str                         # e.g. "running" | "starting" | "finishing"
    items_done: int
    items_total: int
    current_item: Optional[str]        # e.g. current puzzle_id
    started_at: float                  # epoch seconds
    updated_at: float                  # epoch seconds
    recent_events: List[Dict[str, Any]] = field(default_factory=list)
    extras: Dict[str, Any] = field(default_factory=dict)

    def elapsed_s(self) -> float:
        return max(0.0, self.updated_at - self.started_at)

    def eta_s(self) -> Optional[float]:
        """Linear extrapolation from items/elapsed."""
        if self.items_done <= 0 or self.items_total <= 0:
            return None
        per_item = self.elapsed_s() / self.items_done
        remaining = max(0, self.items_total - self.items_done)
        return per_item * remaining

    def age_s(self) -> float:
        """Seconds since the last heartbeat write. Large values
        suggest the process is wedged or making slow progress on a
        single item."""
        return max(0.0, time.time() - self.updated_at)


@dataclass
class ProcessInfo:
    """External ps snapshot + optional heartbeat for one process."""
    pid: int
    cmd: str                           # full command line
    started_at_s: float                # seconds since epoch
    elapsed_s: float                   # wall time
    cpu_s: float                       # cumulative CPU time
    rss_mb: float
    state: str                         # ps STAT code (R, S, Z, etc.)
    heartbeat: Optional[HeartbeatInfo] = None

    def looks_wedged(self, stale_threshold_s: float = 300.0) -> bool:
        """True if we have a heartbeat but it hasn't updated recently.
        Useful for the Analyst to flag a process that's running but
        not making progress."""
        if self.heartbeat is None:
            return False
        return self.heartbeat.age_s() > stale_threshold_s


# ---------------------------------------------------------------------------
# Heartbeat — writers (called from long-running commands)
# ---------------------------------------------------------------------------

def _heartbeat_path(pid: int) -> Path:
    return _DATA_DIR / f"{_HEARTBEAT_PREFIX}{pid}.json"


def write_heartbeat(info: HeartbeatInfo) -> None:
    """Atomic write of a heartbeat snapshot.

    Writes to a temp sibling then renames, so a reader never sees a
    half-written JSON. Failures are swallowed (best-effort): the
    probe must never break the pipeline even if the data dir is
    read-only or full.
    """
    try:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        dest = _heartbeat_path(info.pid)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        payload = asdict(info)
        with open(tmp, "w") as f:
            json.dump(payload, f, default=str)
        os.replace(tmp, dest)
    except Exception:
        pass


def clear_heartbeat(pid: int) -> None:
    """Remove the heartbeat file on clean exit. Swallows errors."""
    try:
        _heartbeat_path(pid).unlink(missing_ok=True)
    except Exception:
        pass


def new_heartbeat(command: str,
                   items_total: int,
                   tag: Optional[str] = None) -> HeartbeatInfo:
    """Initialize a fresh heartbeat for the current process."""
    now = time.time()
    return HeartbeatInfo(
        pid=os.getpid(),
        command=command,
        tag=tag,
        phase="starting",
        items_done=0,
        items_total=items_total,
        current_item=None,
        started_at=now,
        updated_at=now,
        recent_events=[],
        extras={},
    )


# ---------------------------------------------------------------------------
# Heartbeat — readers
# ---------------------------------------------------------------------------

def read_heartbeat(pid: int) -> Optional[HeartbeatInfo]:
    path = _heartbeat_path(pid)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return None
    try:
        return HeartbeatInfo(**data)
    except TypeError:
        # Older schema on disk — best-effort reconstruct from known keys.
        return HeartbeatInfo(
            pid=int(data.get("pid", pid)),
            command=str(data.get("command", "?")),
            tag=data.get("tag"),
            phase=str(data.get("phase", "?")),
            items_done=int(data.get("items_done", 0)),
            items_total=int(data.get("items_total", 0)),
            current_item=data.get("current_item"),
            started_at=float(data.get("started_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            recent_events=list(data.get("recent_events", [])),
            extras=dict(data.get("extras", {})),
        )


def list_stale_heartbeats(max_age_s: float = 3600.0) -> List[Path]:
    """Return heartbeat files whose owning pid is no longer alive or
    whose updated_at is older than max_age_s. Useful for cleanup."""
    stale: List[Path] = []
    if not _DATA_DIR.exists():
        return stale
    for path in _DATA_DIR.glob(f"{_HEARTBEAT_PREFIX}*.json"):
        try:
            pid = int(path.stem.replace(_HEARTBEAT_PREFIX, ""))
        except ValueError:
            continue
        if not _pid_alive(pid):
            stale.append(path)
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            if time.time() - float(data.get("updated_at", 0)) > max_age_s:
                stale.append(path)
        except Exception:
            stale.append(path)
    return stale


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


# ---------------------------------------------------------------------------
# External probe (ps-based)
# ---------------------------------------------------------------------------

def probe_processes(match_cmd: str = "arc.py") -> List[ProcessInfo]:
    """Scan `ps` for processes whose command line contains match_cmd.

    Returns a list of ProcessInfo sorted by descending wall-clock time
    (oldest first means most-likely-wedged first). Each entry has an
    optional heartbeat attached if the process wrote one.
    """
    ps_bin = shutil.which("ps")
    if ps_bin is None:
        return []

    try:
        # etime = elapsed wall time; time = cumulative CPU time; rss = KB
        out = subprocess.check_output(
            [ps_bin, "-axo", "pid,etime,time,rss,state,args"],
            text=True, timeout=5,
        )
    except Exception:
        return []

    now = time.time()
    results: List[ProcessInfo] = []
    own_pid = os.getpid()

    for line in out.splitlines()[1:]:  # skip header
        parts = line.strip().split(None, 5)
        if len(parts) < 6:
            continue
        pid_str, etime, cpu_time, rss, state, args = parts
        if match_cmd not in args:
            continue
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == own_pid:
            continue  # don't report ourselves
        # Skip the shell wrapper that spawned the python process
        if "/bin/zsh" in args or "/bin/bash" in args:
            continue
        elapsed_s = _parse_etime(etime)
        cpu_s = _parse_etime(cpu_time)
        try:
            rss_mb = int(rss) / 1024.0
        except ValueError:
            rss_mb = 0.0
        info = ProcessInfo(
            pid=pid,
            cmd=args,
            started_at_s=now - elapsed_s,
            elapsed_s=elapsed_s,
            cpu_s=cpu_s,
            rss_mb=rss_mb,
            state=state,
            heartbeat=read_heartbeat(pid),
        )
        results.append(info)

    results.sort(key=lambda p: p.elapsed_s, reverse=True)
    return results


def _parse_etime(s: str) -> float:
    """Parse `ps` elapsed/cumulative time format to seconds.

    Formats seen in practice:
      HH:MM:SS        02:30:15
      MM:SS           15:42
      D-HH:MM:SS      1-05:22:11
      MM:SS.HH        04:23.19 (CPU cumulative, subsecond fraction)
    """
    if not s:
        return 0.0
    days = 0.0
    if "-" in s:
        d, s = s.split("-", 1)
        try:
            days = float(d)
        except ValueError:
            days = 0.0
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return 0.0
    if len(nums) == 3:
        h, m, sec = nums
    elif len(nums) == 2:
        h = 0.0
        m, sec = nums
    elif len(nums) == 1:
        h = 0.0
        m = 0.0
        sec = nums[0]
    else:
        return 0.0
    return days * 86400 + h * 3600 + m * 60 + sec


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def probe_report(match_cmd: str = "arc.py",
                  stale_threshold_s: float = 300.0) -> str:
    """Render a human-readable snapshot of running ARC processes.

    The string is designed to be printed verbatim by the CLI and also
    consumed by an agent (Analyst) as observation text. Format is
    stable and line-oriented so agents can parse it if needed.
    """
    processes = probe_processes(match_cmd=match_cmd)
    lines: List[str] = []
    lines.append("=" * 64)
    lines.append(f"ARC process probe — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 64)

    if not processes:
        lines.append(f"(no processes matching {match_cmd!r})")
        lines.append("")
        _append_stale_heartbeat_note(lines)
        return "\n".join(lines)

    for p in processes:
        lines.append("")
        lines.append(f"PID {p.pid}  [{p.state}]  "
                      f"elapsed={_fmt_duration(p.elapsed_s)}  "
                      f"cpu={_fmt_duration(p.cpu_s)}  "
                      f"rss={p.rss_mb:.0f}MB")
        lines.append(f"  cmd: {_truncate(p.cmd, 140)}")
        hb = p.heartbeat
        if hb is None:
            lines.append("  heartbeat: (none — process has no "
                          "instrumented progress)")
            continue
        pct = (100.0 * hb.items_done / hb.items_total) if hb.items_total else 0
        eta = hb.eta_s()
        eta_str = _fmt_duration(eta) if eta is not None else "?"
        age_str = _fmt_duration(hb.age_s())
        wedge = " ⚠️  WEDGED?" if p.looks_wedged(stale_threshold_s) else ""
        lines.append(
            f"  heartbeat: {hb.command}"
            + (f" [{hb.tag}]" if hb.tag else "")
            + f" phase={hb.phase} "
              f"{hb.items_done}/{hb.items_total} ({pct:.0f}%) "
              f"eta={eta_str} last_update={age_str} ago{wedge}"
        )
        if hb.current_item:
            lines.append(f"  current: {hb.current_item}")
        if hb.recent_events:
            lines.append("  recent:")
            for ev in hb.recent_events[-5:]:
                lines.append(f"    - {ev}")

    lines.append("")
    _append_stale_heartbeat_note(lines)
    return "\n".join(lines)


def _append_stale_heartbeat_note(lines: List[str]) -> None:
    stale = list_stale_heartbeats()
    if stale:
        lines.append(
            f"note: {len(stale)} stale heartbeat file(s) — run "
            f"`./tools/arc/arc.py probe --clean-stale` to remove them.")


def clean_stale_heartbeats() -> int:
    """Remove heartbeat files whose owning pid is dead or that are
    older than 1h. Returns count removed."""
    removed = 0
    for path in list_stale_heartbeats():
        try:
            path.unlink()
            removed += 1
        except Exception:
            pass
    return removed


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_duration(sec: Optional[float]) -> str:
    if sec is None:
        return "?"
    sec = int(round(sec))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    h = sec // 3600
    m = (sec % 3600) // 60
    return f"{h}h{m:02d}m"


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: n - 1] + "…"
