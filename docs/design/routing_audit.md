# Routing audit — "pinned state dropped before coder reads it" sweep

**Status:** audit + fix phase landed 2026-04-20.
**Author:** 2026-04-20, side-quest to the self-improvement miner.
**Scope:** Every call site between `add_task` / `_run_pipeline_background`
and the downstream consumers (coder, tester, executor, architect,
spawn workers) that reads `task_slug`, `sub_project`, `target_filename`,
or `output_version` without going through `state[...]`.
**Out of scope:** L1 conversational routing (stable per #327–#335);
observation log (#338); todos store (#340). These are flagged inline
where they touched a trace, but not classified for fix work.

## 1. Context

The M0 sub-project experiment blocked three times on the same bug
class: pinned state set in `add_task` but re-derived from a parsed
`task_msg` string (or a session-memory restore that omitted one
field) before the consumer read it.

- **#343 / #344** — scoping the gap, re-run showing routing still gates the test.
- **#346 (M3)** — four-field pinning in `add_task` when a prompt names a nested path.
- **#348 (M3.1)** — the coder was parsing `target_filename` from
  `task_msg` instead of preferring `state["target_filename"]`; the
  session-iterative carry in `_run_pipeline_background` was clobbering
  `task_slug` / `target_filename` when `sub_project` was pinned.

M0 closed on the fix-turn path that the M0 fixture explicitly exercises.
This audit asks: for every *other* turn type, what analogous site
still derives a pinned field from anything but `state`?

## 2. Methodology

1. `grep` each of the four pinned fields across `src/`.
2. Classify each read: (direct state access) / (parsed from message) /
   (restored from session memory) / (defaulted).
3. Cross-reference `tests/test_sub_project_routing.py` to see which
   paths have regression coverage.
4. For each uncovered path, trace by hand a synthetic trigger that
   would expose pinned-state loss.

## 3. Findings by field

Rows classified:

- **(a)** Confirmed bug, reproducible by a turn type not currently tested.
- **(b)** Defensible as-is (fallback, dead code, or state-authoritative already).
- **(c)** Low-risk but worth hardening before it becomes load-bearing.

### 3.1 `sub_project`

| # | Site | Class | Trigger | Verdict |
|---|------|-------|---------|---------|
| 1 | [tester.py:321-329](../../src/agents/tester.py) — builds `out/<task_slug>/v<version>/<target_filename>` **without a `sub_project` segment** | **(a)** | Any sub-project run. The tester says "file does not exist" at the top-level path and loops the coder back with a false-negative feedback. Sub-project M0 run "worked" only because the coder's surgical edit had already landed against the fixture — the tester never validated the right bytes. | **Fixed.** Swapped to `versioned_dir` / `project_dir` helpers (same pattern as pa_runtime/coder). Regression test: `test_tester_honours_sub_project`. |
| 2 | [runtime_wrapper.py:4066-4217](../../src/api/runtime_wrapper.py) — `_run_pipeline_background` iterative-refinement restore reads `prior_slug`, `prior_filename`, `prior_version` from session memory but **never restores `sub_project`** | **(a)** | Two-turn session: turn 1 names `out/<app>/<sub>/v1/<file>` (pins sub_project); turn 2 is a bare "fix the typesetting" follow-up. `add_task` on turn 2 sees no path so `sub_project = None`; iterative mode reuses `prior_slug` + `prior_filename` but sub_project stays None — coder reads from `out/<app>/v<N>/<file>`, misses the fixture, falls through to INITIAL BUILD. Same pathology as M3.1 but at the session layer rather than the add_task layer. | **Fixed.** Added `prior_sub_project` restore under the "not pinned by current turn" guard. Regression test: `test_iterative_session_restores_sub_project_from_memory`. |
| 3 | [runtime_wrapper.py:4576-4583](../../src/api/runtime_wrapper.py) — `_save_pipeline_result` persists `loki_last_slug` / `loki_last_filename` / `loki_last_version` but **never persists `sub_project`** | **(a)** | Upstream cause of row 2. Split out because the fix is additive (one extra `mem.set`) and independently verifiable. | **Fixed.** One additional `mem.set("loki_last_sub_project", …)`. Covered by the same regression test as row 2. |
| 4 | [executor.py:289-294](../../src/agents/executor.py) — `_fallback_execute` builds `out/<task_slug>/v<version>` ignoring `sub_project` | **(c)** | Only the mock/error-recovery path. Fires when `use_mock` or the primary `CoderAgent.code` call raises. Blast radius: the fallback writes to the wrong top-level directory; the sandbox symlink and commit logic never run, so the sub-project tree is not corrupted — just the fallback write is misplaced. |
| 5 | [pa_runtime.py:1316-1317](../../src/runtime/pa_runtime.py) — `_guaranteed_focus_write` builds `self.out_dir / task_slug / target_filename` ignoring `sub_project` | **(c)** | Only fires when the graph returns `success=True` but the named file isn't on disk. Writes a placeholder template at the top-level path; the real sub-project tree is untouched. |
| 6 | [spawn_worker.py:41-45](../../src/runtime/spawn_worker.py) — subprocess coder_state seeds with `task_slug` only | **(c)** | Side-channel (AgentSpawner subprocess). No current caller passes sub-project context through `task_config`. Would break if a future auto-fix agent targets a nested path, but not exercised today. |
| 7 | [agent_spawner.py:96-101](../../src/runtime/agent_spawner.py) — in-process coder spawn seeds with `task_slug=""` | **(c)** | Same as row 6 but in-process. `state_overrides` lets a caller inject sub_project, but `_run_git_agent` never does. |
| 8 | [coder.py:535-561 `_parse_task_context`](../../src/agents/coder.py) — regexes `target_filename` out of `task_msg` | **(b)** | Since M3.1 (`state["target_filename"]` wins at [coder.py:996-997](../../src/agents/coder.py)), this is a documented fallback for orchestrators that don't populate state. State is authoritative for every in-tree caller. Leave. |
| 9 | [loki_planner.py:29-30](../../src/api/loki_planner.py) — L1 carries `slug_hint` but no `sub_project_hint` | **L1 — out of scope** | Same shape as the iterative-mode gap but at the conversational layer. Flag here so a future session-hint design discussion picks it up. Do not fix in this audit's fix phase. |

### 3.2 `target_filename`

| # | Site | Class | Trigger |
|---|------|-------|---------|
| 10 | [runtime_wrapper.py:4198-4209](../../src/api/runtime_wrapper.py) — iterative mode sets `init_state["target_filename"] = prior_filename` (or swaps extension). Protected by `pinned_sub_project` guard (M3.1) so a fresh nested-path prompt isn't clobbered, but **NOT protected when `add_task` pinned `target_filename` for other reasons** (e.g. `target_mode == "in_place"` with `target_files[0]`, or `workspace_root` + `target_files[0]`) | **(a)** | In-place self-modify follow-up inside the same session as a prior sandbox build: session memory carries a sandbox `prior_filename` (e.g. `loki-site.html`), new turn is an `!self_modify FILES: src/foo.py` invocation. `add_task` pins `target_filename = "src/foo.py"` from `target_files[0]`; the iterative block at 4194 only checks `sub_project`, so it happily overwrites `target_filename` with `loki-site.html`. Coder's in-place write then tries `<worktree>/loki-site.html`, fails the allowlist check, writes nothing. Rare in practice today (in_place is root-only + proactivity 3), but the guard shape is wrong on principle. **Fixed:** guard renamed to `pinned_target` and now covers `sub_project`, `target_mode == "in_place"`, and `workspace_root`. Regression test: `test_iterative_pinned_guard_covers_in_place_and_workspace`. |
| 11 | [tester.py:329](../../src/agents/tester.py) | **(a)** | Same row as 1 — tester uses state `target_filename` correctly but joins it onto a wrong (no-sub_project) directory. Listed once in 3.1; not repeated. |
| 12 | [coder.py:996-997](../../src/agents/coder.py) — `state_filename = state.get("target_filename"); target_filename = state_filename or ctx["target_filename"]` | **(b)** | The M3.1 fix. State wins over parsed ctx. Correct. |
| 13 | [coder.py:1141-1144](../../src/agents/coder.py) — `current_step.get("filename")` override | **(b)** | Intentional per-build-step override (architect emits build_steps with per-step filenames for multi-file builds). Re-reads `existing_code` at the new filename, no sub-project loss. |

### 3.3 `task_slug`

| # | Site | Class | Trigger |
|---|------|-------|---------|
| 14 | [runtime_wrapper.py:4196-4197](../../src/api/runtime_wrapper.py) — iterative mode overrides `init_state["task_slug"] = prior_slug` | **(b)** | Protected by `pinned_sub_project` guard. A fresh nested path sets sub_project which bypasses the clobber. Absent sub_project, overwriting task_slug with prior is the intended session-slug-carry behaviour (PR #330). |
| 15 | All `out/<task_slug>/…` string constructions in [pa_runtime.py](../../src/runtime/pa_runtime.py) and [coder.py](../../src/agents/coder.py) that go through `versioned_dir()` / `project_dir()` | **(b)** | Helpers take `sub_project` as a parameter; every call site I swept passes it from state. |
| 16 | [researcher.py:164-166](../../src/agents/researcher.py) — `research_dir = Path(f"out/{task_slug}/research_reports")` | **(b)** | Research reports are per-app, not per-sub-project. If two sub-projects of the same app both researched, they'd share the reports dir — arguably desirable. Do not change. |
| 17 | [spawn_worker.py:43](../../src/runtime/spawn_worker.py), [agent_spawner.py:98](../../src/runtime/agent_spawner.py) | **(c)** | Covered under 3.1 rows 6–7. |

### 3.4 `output_version`

| # | Site | Class | Trigger |
|---|------|-------|---------|
| 18 | [runtime_wrapper.py:4215-4217](../../src/api/runtime_wrapper.py) — iterative mode sets `init_state["output_version"] = prior_version` | **(b)** | Correct — this is how follow-up turns extend the version counter. The `pinned_sub_project` guard at 4194 does *not* cover this line, but the desired behaviour when a sub-project is pinned is still "continue from the pinned version" if add_task set one (`pinned_version` at [pa_runtime.py:549](../../src/runtime/pa_runtime.py)), which takes precedence at add_task time. Worth double-checking under the fix phase but not a confirmed bug. |
| 19 | [tester.py:322-326](../../src/agents/tester.py) | **(a)** | Covered under 3.1 row 1. |
| 20 | [pa_runtime.py:1120](../../src/runtime/pa_runtime.py) — Loki L3 reprogram sets `output_version: 0` | **(b)** | Intentional: force re-read of the template step. sub_project is carried via `_carry_preferences`, untouched. |

## 4. Summary by blast radius

**Confirmed (a)-class findings: 3** (plus 1 edge-case — row 10, which is
real but narrow).

| Site | Turn type exposed | Blast |
|------|-------------------|-------|
| Row 1 — tester path construction | Every sub-project run | Tester validates the wrong file (or the false-negative feedback forces extra coder cycles). The M0 M3.1 re-read "worked" because the coder's surgical edit had already landed; the tester's verdict was incidental. |
| Row 2 — iterative-mode restore | Multi-turn sub-project sessions where turn N+1 doesn't re-name the nested path | Follow-up "fix the typesetting" demotes to a top-level write. Full-file regression class returns at the wrong directory. |
| Row 3 — session save | Upstream cause of row 2 | Without persisting `sub_project`, there is no way for row 2 to restore it. |
| Row 10 — target_filename clobber in in_place follow-up | `!self_modify` follow-up in a session that had a prior sandbox build | In-place write fails allowlist; no write lands. |

**Total (a)-class: 4**, below the >6 off-ramp threshold. Fix phase is
justified.

**(c)-class worth hardening later:** rows 4, 5, 6, 7 (fallbacks and
side-channel spawns).

**(b)-class defensible:** rows 8, 12, 13, 14, 15, 16, 18, 20.

## 5. Proposed fix sketches

Fixes kept minimal and mirror the #348 pattern: prefer state when
present; restore state at every layer that re-hydrates session context.

### 5.1 Tester (row 1)

```python
# tester.py:321
task_slug = state.get("task_slug", "")
sub_project = state.get("sub_project") or None
version = state.get("output_version", 0)
from src.skills.slug_resolver import versioned_dir, project_dir
if task_slug and version > 0:
    out_dir = Path(versioned_dir(task_slug, sub_project, version)).resolve()
elif task_slug:
    out_dir = Path(project_dir(task_slug, sub_project)).resolve()
else:
    out_dir = Path("out").resolve()
```

One-for-one swap to the helpers that pa_runtime and coder already use.
No other change needed — `target_filename` already comes from state.

### 5.2 Session save + iterative restore (rows 2, 3)

```python
# runtime_wrapper.py:_save_pipeline_result, after line 4582
mem.set(self._ctx_key("loki_last_sub_project", session_id),
        result.get("sub_project") or "")

# runtime_wrapper.py:_run_pipeline_background, near 4068
prior_sub_project = mem.get(
    self._ctx_key("loki_last_sub_project", ctx.session_id), "")

# in the iterative-refinement block, after the pinned_sub_project check
if prior_sub_project and not pinned_sub_project:
    init_state["sub_project"] = prior_sub_project
```

The `not pinned_sub_project` guard mirrors the existing slug/filename
guards — a fresh nested-path prompt on turn N+1 owns the sub-project
choice, not session carry.

### 5.3 in_place follow-up guard (row 10)

Extend the guard at 4194 from `pinned_sub_project` to any
"target_filename was pinned by add_task for a non-default reason":

```python
pinned_target = (
    init_state.get("sub_project") is not None
    or init_state.get("target_mode") == "in_place"
    or bool(init_state.get("workspace_root"))
)
if prior_slug and not pinned_target: ...
if prior_filename and not pinned_target: ...
```

Same idea, broader predicate.

## 6. Regression tests to add

- `test_tester_honours_sub_project` — stage the M0 fixture, invoke
  `TesterAgent.test` with `sub_project="display-tex"`, assert the
  returned verdict is not "file does not exist". Same harness shape as
  `test_coder_read_existing_file_honours_sub_project`.
- `test_iterative_session_preserves_sub_project` — two add_task calls
  with a mocked session memory; assert the second call's init_state
  has `sub_project == "display-tex"` even though the prompt doesn't
  name a nested path. Exercises both rows 2 and 3 end-to-end.
- `test_in_place_follow_up_preserves_target_filename` — in-place turn
  after a sandbox turn in the same session; assert `target_filename`
  is the `target_files[0]` path, not the prior sandbox filename.

## 7. Off-ramp check

- `>6 (a)-class findings` off-ramp: 4 found, below threshold.
- `empty sweep` off-ramp: not triggered.

Fix phase landed alongside the audit. All 4 (a)-class findings are
closed with regression tests. (c)-class findings are deferred per the
audit brief ("defer (c)-class unless trivial").

## 7.1 Fix phase — summary

- **src/agents/tester.py** — swapped path construction to `versioned_dir` / `project_dir`.
- **src/api/runtime_wrapper.py** — persist `loki_last_sub_project` in `_save_pipeline_result`; restore it in `_run_pipeline_background` under a "not pinned by current turn" guard; broaden that guard from `pinned_sub_project` to `pinned_target` (covers sub-project, in_place, and workspace modes).
- **tests/test_sub_project_routing.py** — three new regression tests: `test_tester_honours_sub_project`, `test_iterative_session_restores_sub_project_from_memory`, `test_iterative_pinned_guard_covers_in_place_and_workspace`.
- Full test suite: 83 passed (0 regressions in adjacent tester / planner-routing / coder-fix-turn / concurrent-sessions suites).

No architectural change, no state refactor, no observation-schema
churn. Forward the pinned value; tighten the guard; move on.

## 8. Non-goals reaffirmed

- No `task_slug` refactor (the five-roles concern in
  [sub_project_routing.md §9](sub_project_routing.md) stays deferred).
- No new State object; no observation / todos schema changes.
- No changes to the coder's tool surface or editing-skill gate.
