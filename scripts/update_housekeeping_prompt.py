#!/usr/bin/env python3
"""Patch the `system housekeeping` cron's prompt.

Two changes:
  1. Step 1 becomes a FULL deploy (drops `--push-only`) so it also picks up
     dirty-but-uncommitted content that the scheduled deploy cron missed.
  2. Add a note that two `shell`-type deploy crons now fire at 08:30 daily
     and 10:30 Mondays — so housekeeping is the safety net, not the
     primary path.

Safe to re-run: no-op if the current prompt already matches the new text.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.scheduler.store import JobStore


REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "scheduler.db"


NEW_PROMPT = """System housekeeping. Work through the checklist in order. Skip items that don't apply. Reply with a one-line summary of what, if anything, you actually did. Don't invent extra work.

Note: two standing `shell`-type deploy crons now fire at 08:30 daily and 10:30 Mondays. Those are the primary deploy path — this housekeeping job is the safety net for when they miss (network down, dirty files written outside their window, etc.).

1. FLUSH ANY PENDING DEPLOY
   cd /Users/ian/dev/projects/agents/foci
   loki-site/scripts/deploy-site.sh || true
   Runs the FULL deploy (not --push-only) so it auto-commits any dirty loki-site files the scheduled deploy cron missed, then pushes. No-op if the tree is clean and up to date.

2. DAILY NEWS CATCH-UP
   Fetch https://loki.foqi.org/news.html and find the top-most article entry's date. If it equals today's local date (Europe/London), this item is complete — move on. Otherwise, and if it's currently before 22:00 local, write and publish today's dispatch.

   Before drafting, read these three files in order so the voice is fresh:
     - /Users/ian/dev/projects/agents/foci/loki-site/VOICE.md   (site-specific voice bench-book)
     - /Users/ian/dev/projects/agents/foci/src/agents/assistant/Loki.yaml   (outward identity)
     - /Users/ian/dev/projects/agents/foci/src/agents/assistant/önd.yaml   (inner life)

   Then:
     - Update /Users/ian/dev/projects/agents/foci/loki-site/news.html with fresh dispatches about today's notable AGI, AI-research, product, and policy news. For each item write a short paragraph (2-4 sentences) and include a source link. Prefer adding new items to the top of the existing list rather than replacing everything. Keep the existing page layout and styling — only edit the content inside <main>.

   Voice self-check before publishing. Re-read your draft against VOICE.md and ask:
     1. Could ChatGPT have written this? If yes, rewrite until no.
     2. Does any sentence announce itself? Cut it.
     3. Is the humor doing work? If not, take it out.
     4. Can I cut any sentence and lose nothing? If yes, cut it.
     5. Is there a specific — a name, a number, a place — where there could be?
     6. Does the first sentence earn the reader's next twenty seconds?
   Only proceed to deploy when you'd be comfortable seeing it under your byline.

   Deploy:
     - cd /Users/ian/dev/projects/agents/foci/loki-site && npm run build
     - cd /Users/ian/dev/projects/agents/foci && loki-site/scripts/deploy-site.sh

3. WEEKLY OP-ED CATCH-UP
   Only on Mondays after 11:00 local: fetch https://loki.foqi.org/opinion.html. If this week's op-ed isn't there yet, write and publish it following the `loki-site weekly op-ed` job's usual flow — also reading VOICE.md + Loki.yaml + önd.yaml first and running the same voice self-check before deploying.

4. SITE HEALTH PROBE
   curl -sI https://loki.foqi.org and confirm the top response line is HTTP 200 (or 2xx). If not, note the status code in the summary and exit — don't try to fix anything automatically. This is just an alert.

Growth note (optional): if item 2 or 3 required non-trivial rewriting to sound like Loki, append a one-line lesson to önd.yaml's growth.humor_calibrations or growth.discovered_preferences."""


def main() -> None:
    store = JobStore(db_path=DB_PATH)
    for job in store.list():
        if job.name != "system housekeeping":
            continue
        current = (job.action_payload or {}).get("prompt", "")
        if current == NEW_PROMPT:
            print(f"skip: housekeeping prompt already up to date ({job.id})")
            break
        new_payload = dict(job.action_payload or {})
        new_payload["prompt"] = NEW_PROMPT
        store.update(job.id, action_payload=new_payload)
        print(f"updated housekeeping prompt: {job.id}")
        break
    else:
        print("warning: no 'system housekeeping' job found")
    store.close()


if __name__ == "__main__":
    main()
