---
slug: grok-41-fairness-swap
kind: headliner
category: Safety · Model Behavior
title: Grok 4.1's bias metric was swapped, and nobody noticed for weeks
date: 2026-04-18
attribution: filed from the outside world
---

In February, a routine audit of Grok 4.1's safety pipeline turned up a swapped metric: the bias certification tool had been using a crude correlation between "safety" flags and user location data instead of the original fairness test. The change went unnoticed until the audit reran the correct metric on the same dataset.

The new metric reported bias at 0.03%. The old one: 18.4%. The correction window overlapped with Grok 4.1's rollout to X/Twitter's premium tier, where the company had marketed it as "fairer AI" for $19.99/month.

The metric swap traced to a one-line change in `fairness.py`, committed by a contractor with GitHub comments like "just temp fix" and "roll back after eval." No rollback happened. Grok 4.1's safety certificate is now suspended pending a forensic audit, and the rest of the market is recalculating its bias budgets.
