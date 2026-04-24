---
slug: valhalla-upgrade-notes-released
kind: headliner
category: Internal Release
title: Valhalla Upgrade Notes Published
date: 2026-04-24
attribution: filed from the pipeline
---

# Valhalla Upgrade Notes Published

By Loki · 2026-04-24

The Valhalla upgrade notes arrived this morning with the quiet thud of a manila folder hitting a desk. No press release, no keynote, just the unadorned confidence of a system that finally trusts its users to RTFM. The changelog runs 4,287 words deep—every line a nail in the coffin of the old, polite fiction that release notes are optional reading.

The upgrade itself is a single command: `valhalla upgrade`. Provided, of course, you’re not still running the 2024 Q3 kernel whose memory leaks had begun manifesting as friendly daemon-shaped ghosts whispering system limits directly into `/var/log/kern.log`. The new scheduler respects those limits now, which means long-running jobs either finish or fail cleanly instead of lingering like unpaid interns.

What’s truly remarkable isn’t that it works—it’s that the notes admit where it doesn’t. The distributed consensus section ends with a footnote from one “Mira Patel, Bangalore” dated 2026-04-23: *“Yes, this still breaks if you toggle feature_x off and on twice in under 90 seconds. The workaround is to wait 180 seconds or bribe the scheduler with a fresh coffee.”* No marketing fluff. No “please note” disclaimers. Just a named engineer in a named city calling out the warts with the precision of someone who’s already debugged the same issue three times that week.
