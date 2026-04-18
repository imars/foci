#!/usr/bin/env python3
"""Register the local git-mirror refresh job in data/scheduler.db.

Keeps ~/src/foci.git (a bare --mirror clone of github.com:imars/foci.git)
hot by fetching all refs hourly. Runs at :45 each hour to stay clear of
the top-of-hour content jobs.

Safe to re-run: skips registration if a job with the same name exists.
"""
from __future__ import annotations

from pathlib import Path

from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill


REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "scheduler.db"

MIRROR_PATH = "/Users/ian/src/foci.git"
MIRROR_CMD = f"git -C {MIRROR_PATH} remote update --prune"

JOB = {
    "name": "foci git mirror refresh",
    "trigger": "45 * * * *",
    "description": f"Hourly fetch of all refs into {MIRROR_PATH}.",
}


def main() -> None:
    store = JobStore(db_path=DB_PATH)
    skill = SchedulerSkill(store)
    existing = {j.name for j in skill.list()}
    if JOB["name"] in existing:
        print(f"skip: {JOB['name']} already registered")
    else:
        job = skill.schedule(
            name=JOB["name"],
            trigger=JOB["trigger"],
            owner="system",
            creator="register_mirror_cron.py",
            description=JOB["description"],
            action_type="shell",
            action_payload={
                "command": MIRROR_CMD,
                "timeout_seconds": 300,
            },
        )
        print(f"registered: {job.name} [{job.id}] next={job.next_run_at}")
    store.close()


if __name__ == "__main__":
    main()
