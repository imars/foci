#!/usr/bin/env python3
"""Register the two standing deploy cron jobs in data/scheduler.db.

Runs deploy-site.sh 30 minutes after each content-generation job:
  - 08:30 daily — after the daily news job at 08:00
  - 10:30 Mondays — after the weekly op-ed job at 10:00

Safe to re-run: skips registration if a job with the same name already exists.

Both jobs do `npm run build` then deploy-site.sh, so the static CSS bundle
is always fresh even if the LLM-driven prompt skipped that step.
"""
from __future__ import annotations

from pathlib import Path

from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill


REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "scheduler.db"

DEPLOY_CMD = (
    "cd {root} && (cd loki-site && npm run build) "
    "&& loki-site/scripts/deploy-site.sh"
).format(root=REPO_ROOT)

JOBS = [
    {
        "name": "loki-site deploy (daily)",
        "trigger": "30 8 * * *",
        "description": "Unconditional deploy 30 min after daily news fires.",
    },
    {
        "name": "loki-site deploy (weekly op-ed)",
        "trigger": "30 10 * * 1",
        "description": "Unconditional deploy 30 min after weekly op-ed fires.",
    },
]


def main() -> None:
    store = JobStore(db_path=DB_PATH)
    skill = SchedulerSkill(store)
    existing = {j.name for j in skill.list()}
    for spec in JOBS:
        if spec["name"] in existing:
            print(f"skip: {spec['name']} already registered")
            continue
        job = skill.schedule(
            name=spec["name"],
            trigger=spec["trigger"],
            owner="loki-site",
            creator="register_deploy_crons.py",
            description=spec["description"],
            action_type="shell",
            action_payload={
                "command": DEPLOY_CMD,
                "cwd": str(REPO_ROOT),
                "timeout_seconds": 600,
            },
        )
        print(f"registered: {job.name} [{job.id}] next={job.next_run_at}")
    store.close()


if __name__ == "__main__":
    main()
