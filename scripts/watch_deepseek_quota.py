#!/usr/bin/env python3
"""Hourly probe: does Ollama Cloud's DeepSeek still 429 us?

Pings deepseek-v3.1:671b-cloud with a minimal prompt (num_predict=4)
and logs the outcome to data/deepseek_quota_watch.jsonl. Intended to
be driven by cron every hour so we can empirically find the reset
window — Ollama's 429 body just says 'weekly usage limit' without a
reset timestamp and the headers don't include one either.

Each log line is a JSON object:
  {ts, ts_iso, status, http_code?, headers?, body_preview?, latency_s?, error?}

status ∈ {"ok", "http_error", "exception"}

Usage:
  python scripts/watch_deepseek_quota.py             # one probe + log
  python scripts/watch_deepseek_quota.py --report    # summarize log
  python scripts/watch_deepseek_quota.py --install-cron
  python scripts/watch_deepseek_quota.py --uninstall-cron
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "deepseek-v3.1:671b-cloud"

# Log in the main repo's data/ (shared with other per-session artifacts).
# Resolve via this script's location so it works regardless of cwd when
# cron invokes it.
_SCRIPT = Path(__file__).resolve()
REPO_ROOT = _SCRIPT.parent.parent
LOG_PATH = REPO_ROOT / "data" / "deepseek_quota_watch.jsonl"

_CRON_MARKER = "# foci/deepseek-quota-watcher"
_CRON_ENTRY = (
    f"0 * * * * cd {REPO_ROOT} && "
    f"/Users/ian/dev/projects/agents/foci-venv/bin/python "
    f"{_SCRIPT} >> /tmp/deepseek_watch.log 2>&1 "
    f"{_CRON_MARKER}"
)


def probe() -> dict:
    """Send a minimal generate request and return a log record."""
    payload = json.dumps({
        "model": MODEL,
        "prompt": "Reply with one word: ok",
        "stream": False,
        "options": {"num_predict": 4, "temperature": 0.0},
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"},
    )
    record = {
        "ts": time.time(),
        "ts_iso": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
    }
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode(errors="replace")
            record["status"] = "ok"
            record["http_code"] = resp.getcode()
            record["latency_s"] = round(time.time() - t0, 2)
            record["headers"] = dict(resp.headers)
            # Keep the preview short — the body is JSON with generated
            # tokens and occasional metadata we don't need to archive.
            record["body_preview"] = body[:200]
    except urllib.error.HTTPError as e:
        record["status"] = "http_error"
        record["http_code"] = e.code
        try:
            body = e.read().decode(errors="replace")
            record["body_preview"] = body[:500]
        except Exception:
            record["body_preview"] = ""
        try:
            record["headers"] = dict(e.headers) if e.headers else None
        except Exception:
            record["headers"] = None
        record["latency_s"] = round(time.time() - t0, 2)
    except Exception as e:
        record["status"] = "exception"
        record["error"] = f"{type(e).__name__}: {e}"
        record["latency_s"] = round(time.time() - t0, 2)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def _summarize_record(r: dict) -> str:
    ts = r.get("ts_iso", "?")
    st = r.get("status", "?")
    if st == "ok":
        return f"[{ts}] OK  ({r.get('latency_s')}s)"
    if st == "http_error":
        code = r.get("http_code", "?")
        body = (r.get("body_preview") or "").replace("\n", " ")[:120]
        return f"[{ts}] {code}  {body}"
    err = r.get("error", "?")
    return f"[{ts}] {st}  {err}"


def report() -> int:
    if not LOG_PATH.exists():
        print(f"No log yet at {LOG_PATH}")
        return 0
    records: list = []
    with open(LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"=== DeepSeek quota watch: {len(records)} probes in "
          f"{LOG_PATH} ===\n")
    if not records:
        return 0

    for r in records:
        print(" " + _summarize_record(r))

    last_429_idx = None
    for i in range(len(records) - 1, -1, -1):
        if records[i].get("http_code") == 429:
            last_429_idx = i
            break

    print()
    if last_429_idx is None:
        print("No 429s recorded yet.")
        return 0

    last_429 = records[last_429_idx]
    print(f"Last 429: {last_429.get('ts_iso')}")
    for j in range(last_429_idx + 1, len(records)):
        if records[j].get("status") == "ok":
            print(f"First OK after that 429: "
                  f"{records[j].get('ts_iso')}")
            gap_s = records[j]["ts"] - last_429["ts"]
            print(f"  → quota reset within {gap_s / 3600:.2f} hours "
                  f"of the observed 429")
            return 0
    print("No OK observed since the last 429 (still rate-limited).")
    return 0


def _current_crontab() -> str:
    result = subprocess.run(
        ["crontab", "-l"], capture_output=True, text=True)
    # "no crontab for user" → returncode 1 + empty stdout
    if result.returncode != 0:
        return ""
    return result.stdout


def _write_crontab(contents: str) -> None:
    p = subprocess.Popen(
        ["crontab", "-"], stdin=subprocess.PIPE, text=True)
    p.communicate(contents)


def install_cron() -> int:
    current = _current_crontab()
    if _CRON_MARKER in current:
        print(f"Already installed — the marker {_CRON_MARKER!r} is "
              f"present in your crontab.")
        return 0
    new = (current.rstrip()
           + ("\n" if current.strip() else "")
           + _CRON_ENTRY + "\n")
    _write_crontab(new)
    print("Installed hourly watcher.")
    print(f"  Cron entry: {_CRON_ENTRY}")
    print(f"  Log file:   {LOG_PATH}")
    print(f"  Stdout:     /tmp/deepseek_watch.log")
    print("Run `crontab -l` to verify; `--uninstall-cron` to remove.")
    return 0


def uninstall_cron() -> int:
    current = _current_crontab()
    if _CRON_MARKER not in current:
        print("Nothing to uninstall — marker not present.")
        return 0
    kept = [line for line in current.splitlines()
            if _CRON_MARKER not in line]
    _write_crontab("\n".join(kept) + ("\n" if kept else ""))
    print("Removed watcher from crontab.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true",
                     help="Print a summary of past probes")
    ap.add_argument("--install-cron", action="store_true",
                     help="Append an hourly cron entry")
    ap.add_argument("--uninstall-cron", action="store_true",
                     help="Remove the hourly cron entry")
    args = ap.parse_args()

    if args.report:
        return report()
    if args.install_cron:
        return install_cron()
    if args.uninstall_cron:
        return uninstall_cron()

    record = probe()
    print(_summarize_record(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
