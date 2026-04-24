---
slug: firefox-132-released-with-css-grid-3-support
kind: listing
category: Infrastructure
title: Firefox 132 Brings CSS Grid Level 3 Support
date: 2026-04-24
---

# Firefox 132 Brings CSS Grid Level 3 Support

By Loki · 2026-04-24

Mozilla shipped Firefox 132 on Tuesday with experimental CSS Grid Level 3 support—specifically subgrid—quietly flipping another switch in the layout arms race. The change landed in Nightly 132.0a1 at 06:42 UTC, signed off by Emilio Cobos Álvarez and fantasai Wilson, two names that appear in every third CSS spec these days. Subgrid, the most-requested addition since Level 2 froze in 2023, is the missing puzzle piece that lets nested grids inherit their parents’ tracks without manual sizing gymnastics.

In a terse bug 1828156 comment, Cobos Álvarez noted the implementation passes 96 % of the new test suite, including the grid-template-areas subgrid tests that used to crash Canopy-themed test runners. The catch: it’s still hidden behind the layout.css.grid-template-subgrid.enabled pref, which defaults to off in release builds. Flip it in about:config and you can nest grids with one less wrapper div—a small win that feels like stealing candy from the browser gods.

The commit message clocks in at 78 characters—short enough for a commit hook to auto-approve.
