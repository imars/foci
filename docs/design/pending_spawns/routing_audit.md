# Pending spawn: routing audit (pinned-state drop sweep beyond fix-turn)

**Status:** queued — spawned 2026-04-20 but OAuth on the spawn runtime failed while the self-improvement miner was already running (likely concurrent-session limit). Re-spawn once the miner completes.

**Title:** Routing audit: pinned-state drop sweep beyond fix-turn

**tldr:** Sweep non-fix-turn code paths (create, extend, orchestrator-dispatched) for latent analogues of the routing bugs M0 exposed — places where pinned state (task_slug, sub_project, target_filename, output_version) gets re-derived from task_msg strings instead of honoured from state. Produce an audit report first, then fix in a follow-up.

---

## Prompt (verbatim — re-spawn with this)

Audit Loki's non-fix-turn routing paths for the same "pinned state dropped before the coder reads it" bug class that M0 exposed across three PRs. Ian has green-lit this as a side-quest to the self-improvement miner.

### Context (read this first)

The M0 sub-project experiment (tracked in `docs/design/m0_findings.md`) was blocked by three separate routing gates, each fixed in its own PR:

- **#343 / #344** — M0 post-P1 re-run documented that routing still gated the test even after the Edit/Write contract landed.
- **#346** (M3) — `fix(routing): sub-project routing — P1 fix-turn reaches nested out/<app>/<sub>/ paths`. Landed the four-field pinning in `add_task` (task_slug, sub_project, target_filename, output_version) when a prompt names a nested path.
- **#347** — documented a remaining "basename leg leaks" issue.
- **#348** (M3.1) — `fix(routing): M3.1 — forward pinned target_filename through to coder`. The coder was deriving target_filename from parsing the executor's task_msg string instead of using `state["target_filename"]`. In sandbox mode the pinned value was silently overridden by upstream drift. Also fixed session-carried `prior_slug` / `prior_filename` clobbering pinned state in `_run_pipeline_background`.

The underlying pattern: **pinned state is set in `add_task` but re-derived from task_msg/context strings downstream.** Each layer that does this is a silent data loss. M0 found three in fix-turn. Other turn types (create, extend, orchestrator-dispatched, iterative refinement, dispatcher/researcher rehydration) almost certainly have latent analogues.

### Goal

Sweep-then-fix. Two-phase:

1. **Audit phase (read-only).** Produce `docs/design/routing_audit.md` listing every call site where a downstream component derives `task_slug`, `sub_project`, `target_filename`, or `output_version` from anything other than the state dict those fields were pinned into. For each, assess: which turn types exercise it, whether it's observable (i.e. would a realistic prompt trigger the bug), and a proposed fix sketch.

2. **Fix phase (after Ian reviews the audit).** Forward pinned state through each identified site. Pattern matches #348 — prefer `state[<field>]` when present, fall back to parsing only when state is empty. Add regression tests analogous to `tests/test_sub_project_routing.py` for any turn type not already covered.

Do NOT start the fix phase until Ian has seen the audit. The audit is the first deliverable.

### Scope

- In scope: every routing site between `add_task` / `_run_pipeline_background` and the four agents that currently consume these fields (coder, tester, architect/decomposer if it consumes them, extender).
- Out of scope: the L1 conversational layer routing (stable per #327/#328/#329/#330/#332/#334/#335). If an L1 site shows up in the sweep, flag it in the audit but do not propose a fix there — that needs a separate discussion.
- Out of scope: changes to the observation log (#338) or todos (#340) — they are not consumers of pinned state in this sense.

### Audit methodology

1. Start from the four pinned fields. `git grep` each one. For each call site that reads the field *without* going through state, record: file:line, calling function, which turn type(s) trigger it, data path it's reading from (task_msg parse? session carry? request body parse?).
2. Cross-check against `tests/test_sub_project_routing.py` — which turn types are covered, which aren't.
3. For each uncovered path, write a synthetic trigger prompt (e.g. "create at out/foo/bar/v1/baz.html") and trace by hand (do not run the full pipeline) whether the pinned value survives.
4. Classify findings into: (a) confirmed bug with reproducer sketch, (b) defensible as-is (state not expected to be populated at that site — explain why), (c) low-risk but worth hardening (works today by luck, not by contract).

### Deliverable

Two PRs, stacked if convenient:

- **Audit PR:** just `docs/design/routing_audit.md`. One table per pinned field, one row per call site, classified (a/b/c). Summary section: how many confirmed bugs, recommended fix order by blast radius.
- **Fix PR:** forwards pinned state through each (a)-class site; adds regression tests; updates `docs/design/routing_audit.md` with verdict per row (fixed / deferred / wontfix-explained). Do not fix (c)-class sites in this PR unless trivial — those can wait until someone hits them.

### Constraints

- Shared venv at `foci-venv`.
- SSH for git as `imars`.
- PR-based workflow; Ian reviews the audit before the fix PR lands.
- Tests run via the same harness `tests/test_sub_project_routing.py` uses — don't introduce a new test runner.

### Explicit non-goals

- Do NOT refactor how pinned state flows architecturally (e.g. introduce a new State object). If the current add_task → state dict → consumer path has the right shape and the bugs are just missed-forwarding, forward the values and move on. Structural refactor is a separate discussion.
- Do NOT touch the coder tool surface (owned by #337 and follow-ups).
- Do NOT modify the observation schema or todos store.

### If the audit comes back empty

If the sweep finds no new (a)-class bugs — great, close the audit PR as a "routing is clean post-M3.1" record and skip the fix PR. That outcome is itself valuable: it tells us the M0 cascade fully shook out this bug class and we can move to multi-page sub-projects with confidence.

### If the audit finds far more than expected

If (a)-class findings exceed ~6 sites, stop and report back before fixing. That many bugs suggests a structural issue (state object, canonicalisation pass) that deserves its own design discussion, not a line-by-line sweep.
