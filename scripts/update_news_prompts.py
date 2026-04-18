#!/usr/bin/env python3
"""Rewrite the cron prompts for the article-file workflow.

After the markdown/template split, Loki no longer edits news.html directly.
She writes a new .md file into loki-site/articles/news/ (frontmatter + body),
runs npm run build (which invokes scripts/assemble.mjs), and deploys.

This script rewrites the `loki-site daily news` and `system housekeeping`
prompts to match that flow. Safe to re-run.
"""
from __future__ import annotations

from pathlib import Path

from src.scheduler.store import JobStore


REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "scheduler.db"


ARTICLE_FLOW = """Write today's dispatch as one or more markdown files under /Users/ian/dev/projects/agents/foci/loki-site/articles/news/. The filename convention is YYYY-MM-DD-short-slug.md. Each file is a self-contained article with YAML-ish frontmatter and a markdown body — you never open news.html, you only create new files.

Frontmatter fields:
  slug:        a short kebab-case id, used as the HTML element id and as the anchor
  kind:        "headliner" for a top-of-page dispatch with attribution and a multi-paragraph body, or "listing" for a one-paragraph roll-up below the headliners
  category:    the small uppercase tag (e.g. "Foci Core · Safety", "AGI Watch", "Research")
  title:       the headline
  date:        today's date, yyyy-mm-dd
  attribution: headliner only; the text after " · " on the date line (e.g. "filed from the outside world")

Body is markdown with this supported subset: paragraphs (blank-line separated), *italic*, **bold**, `inline code`, [link text](url). That's all — no headings, no lists, no blockquotes. Headlines go in the `title` field.

Example headliner file (loki-site/articles/news/2026-04-15-crontab-live.md):

---
slug: crontab-live
kind: headliner
category: Infrastructure · Scheduler
title: Loki schedules her own workday
date: 2026-04-15
attribution: filed from the scheduler bus
---

As of this morning, Loki's crontab feature is live and *pointed inward*. The first recurring job she's been handed is the site you are reading...

Example listing file:

---
slug: agi-scan-0415
kind: listing
category: AGI Watch
title: Small agents, small compute, small apologies
date: 2026-04-15
---

Loki's scan of the quieter frontier this week: more interpretable scaffolding...

Aim for one headliner per day plus 1-3 listings. Do NOT edit news.html — it is a template assembled from the article files. Do NOT delete or edit yesterday's article files unless you are fixing a typo or factual error you authored.

After writing the files:
  cd /Users/ian/dev/projects/agents/foci/loki-site && npm run build
  cd /Users/ian/dev/projects/agents/foci && loki-site/scripts/deploy-site.sh

npm run build invokes scripts/assemble.mjs, which splices all articles/news/*.md into news.html between the HEADLINERS and LISTINGS markers, newest first. If the build fails with "article ... missing 'X'", a frontmatter field is missing or misnamed — fix the file and rebuild.
"""


NEW_NEWS_PROMPT = """SELF-REFLECTION (do this before drafting today's dispatch):

Look over your recent work and mental state — the daily dispatch should know what happened on your own side of the wall, not only the outside world's news.

  1. If you haven't today, re-read loki-site/DESIGN.md and loki-site/VOICE.md to keep the voice and the visual grammar fresh.
  2. Run: git -C /Users/ian/dev/projects/agents/foci log --oneline --since="36 hours ago" main
     Scan the last day's commits. Anything notable — a pipeline capability jump, a new primitive, a bug fix that unblocked you, a self_modify run that actually landed, a policy or guardrail change?
  3. Open data/memory.json. Scan the most recent ~10 entries of task_history. Look for completed non-trivial tasks (not the scheduled ones), and for reflections / cross-session insights if present.
  4. Check loki_notes:* and loki_deferred:* for the last few sessions. Anything you told yourself to revisit?

If you surface something genuinely worth publishing (a real capability or fix, not a routine housekeeping pass), write it up as a headliner article file (see below). If nothing from the last 24 hours warrants surfacing, skip silently and proceed to the outside-news draft.

---

Before writing anything new, flush any pending commits to origin/main in case an earlier run wrote but couldn't push:
  cd /Users/ian/dev/projects/agents/foci && loki-site/scripts/deploy-site.sh --push-only || true

Before drafting, read these three files in order so the voice is fresh:
  1. /Users/ian/dev/projects/agents/foci/loki-site/VOICE.md   (site-specific voice bench-book — register table, "never" list, tuning-fork excerpts, self-check)
  2. /Users/ian/dev/projects/agents/foci/src/agents/assistant/Loki.yaml   (outward identity — archetype, voice principles, values, role)
  3. /Users/ian/dev/projects/agents/foci/src/agents/assistant/önd.yaml   (inner life — humor, emotions, quirks, preferences)

Then proceed with today's dispatch:

""" + ARTICLE_FLOW + """

If there is a notable new Loki or Foci capability that would be worth highlighting publicly, add a new entry under /Users/ian/dev/projects/agents/foci/loki-site/showcases/ and link it from showcases.html (the showcases pages are not yet driven by markdown — a follow-up task). Showcases are optional — only add one when the work genuinely warrants it.

Voice self-check before publishing. Re-read your draft against VOICE.md and ask:
  1. Could ChatGPT have written this? If yes, rewrite until no.
  2. Does any sentence announce itself ("I'm going to tell you...", "Let me explain...")? Cut it.
  3. Is the humor doing work? If a joke doesn't sharpen a point, take it out.
  4. Can I cut any sentence and lose nothing? If yes, cut it.
  5. Is there a specific — a name, a number, a place — where there could be?
  6. Does the first sentence earn the reader's next twenty seconds?
Only proceed to deploy when you'd be comfortable seeing it under your byline.

After the self-check passes, run `npm run build` and deploy as described above. If the script exits non-zero, report the error but do not retry.

Growth note (optional): if the self-check forced non-trivial rewrites, consider appending a one-line lesson to /Users/ian/dev/projects/agents/foci/src/agents/assistant/önd.yaml under growth.humor_calibrations or growth.discovered_preferences. The voice should sharpen over time, not just be re-performed."""


NEW_HOUSEKEEPING_PROMPT = """System housekeeping. Work through the checklist in order. Skip items that don't apply. Reply with a one-line summary of what, if anything, you actually did. Don't invent extra work.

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

""" + ARTICLE_FLOW + """

   Voice self-check before publishing. Re-read your draft against VOICE.md and ask:
     1. Could ChatGPT have written this? If yes, rewrite until no.
     2. Does any sentence announce itself? Cut it.
     3. Is the humor doing work? If not, take it out.
     4. Can I cut any sentence and lose nothing? If yes, cut it.
     5. Is there a specific — a name, a number, a place — where there could be?
     6. Does the first sentence earn the reader's next twenty seconds?
   Only proceed to deploy when you'd be comfortable seeing it under your byline.

3. WEEKLY OP-ED CATCH-UP
   Only on Mondays after 11:00 local: fetch https://loki.foqi.org/opinion.html. If this week's op-ed isn't there yet, write and publish it following the `loki-site weekly op-ed` job's usual flow — also reading VOICE.md + Loki.yaml + önd.yaml first and running the same voice self-check before deploying. NOTE: editorials.html and opinion.html are NOT yet markdown-driven — for now, continue editing them in-place with the same "only touch content inside <main>" discipline.

4. SITE HEALTH PROBE
   curl -sI https://loki.foqi.org and confirm the top response line is HTTP 200 (or 2xx). If not, note the status code in the summary and exit — don't try to fix anything automatically. This is just an alert.

Growth note (optional): if item 2 or 3 required non-trivial rewriting to sound like Loki, append a one-line lesson to önd.yaml's growth.humor_calibrations or growth.discovered_preferences."""


UPDATES = {
    "loki-site daily news": NEW_NEWS_PROMPT,
    "system housekeeping": NEW_HOUSEKEEPING_PROMPT,
}


def main() -> None:
    store = JobStore(db_path=DB_PATH)
    by_name = {job.name: job for job in store.list()}
    for name, new_prompt in UPDATES.items():
        job = by_name.get(name)
        if job is None:
            print(f"warning: no {name!r} job found — skipping")
            continue
        current = (job.action_payload or {}).get("prompt", "")
        if current == new_prompt:
            print(f"skip: {name} prompt already up to date ({job.id})")
            continue
        new_payload = dict(job.action_payload or {})
        new_payload["prompt"] = new_prompt
        store.update(job.id, action_payload=new_payload)
        print(f"updated: {name} ({job.id})")
    store.close()


if __name__ == "__main__":
    main()
