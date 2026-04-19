# Sub-project routing — scoping the M3 slice after the M0 baseline

**Status:** design note, not yet implemented
**Author:** drafted 2026-04-19 after the M0 fixture experiment
**Related:** [m0_findings.md](m0_findings.md) §1, [per_concept_sub_projects.md](per_concept_sub_projects.md) §5 + §7 Milestone 3, PRs [#327](../../) (path-pinned slug), [#330](../../) (session slug carry)

## 1. The observed gap

The M0 prompt (task `348787d000e0`, 2026-04-19) named an explicit nested
target:

> In `out/equation-solver/display-tex/v1/display-tex.html`, change the
> formula…

Loki routed that as a fresh build of the top-level `equation-solver`
slug, producing three new versions under
`out/equation-solver/v{1,2,3}/equation-solver.html` while
`out/equation-solver/display-tex/v1/display-tex.html` stayed
byte-identical (MD5 equality with the reference fixture).

The routing is off by exactly one path segment. We have code to pin
the project slug when `out/<slug>/…` is mentioned; we do not have code
to preserve the sub-project segment between that slug and the version
dir.

## 2. Where the gap lives — walk of the code

Three sites, one invariant:

### 2.1 [src/skills/slug_resolver.py:30-33](../../src/skills/slug_resolver.py) — slug extraction is first-segment only

```python
_OUT_PATH_RE = re.compile(
    r"\bout/([a-z0-9][a-z0-9-]*)(/[^\s)>\"'`]*)?(?=[\s)>\"'`]|$)"
)
```

Group 1 is the app slug. Group 2 is `"/display-tex/v1/display-tex.html"`
as a single opaque string — used only as a "has tail?" flag to decide
whether to pin an aspirational (non-existent) slug. The sub-project
name, the version, and the filename are never parsed out.
`extract_pinned_slug` returns `"equation-solver"` and nothing else.

### 2.2 [src/runtime/pa_runtime.py:521-549](../../src/runtime/pa_runtime.py) — `add_task` builds the output tree from `task_slug` alone

```python
task_slug = self._generate_task_slug(user_query, slug_hint=slug_hint)
# ...
target_filename = f"{task_slug}{ext}"
# ...
task_out_dir = self.out_dir / task_slug
```

Two consequences:
- `target_filename` is derived from the top-level slug, so even if
  routing landed in the right directory, the file the coder would
  attempt to touch would be `equation-solver.html`, not
  `display-tex.html`.
- `task_out_dir` is flat: `out/equation-solver/`, not
  `out/equation-solver/display-tex/`.

There is already a `workspace_root and target_files` branch at
[pa_runtime.py:541-545](../../src/runtime/pa_runtime.py) that pins
`target_filename = target_files[0]` when a caller supplies an explicit
file list, but the API path for normal conversational turns sets
neither field — those get set only by `!self_modify` and by explicit
workspace runs ([runtime_wrapper.py:4019-4082](../../src/api/runtime_wrapper.py)).

### 2.3 [src/agents/coder.py:599-638](../../src/agents/coder.py) — the coder reads and writes purely from `(task_slug, output_version, target_filename)`

`_read_existing_file`, `_resolve_existing_path`, `_write_and_return`,
`_build_incremental_prompt`, and the symlink/commit paths all
construct `out/{task_slug}/v{N}/…` directly. There are ~10 call
sites. Nothing in the path construction honours a sub-project
segment because nothing propagates one.

Net: even if the planner were willing to route into a sub-project,
the coder has no state channel telling it to.

## 3. Minimal state change

Two fields, one at each scope, mirroring the #327/#330 pattern one
level deeper:

| Scope    | Field                 | Source of truth                                              |
|----------|-----------------------|--------------------------------------------------------------|
| Session  | `active_sub_project`  | Last task that touched a sub-project; carried by L1 planner  |
| Task     | `sub_project`         | Set by `add_task` when the prompt names `out/<app>/<sub>/…`  |

Both are plain strings — `"display-tex"` — not paths. The app slug
stays in `task_slug`; the sub-project segment is a separate dimension.
Path construction becomes:

```
out / task_slug / (sub_project or "") / f"v{N}" / target_filename
```

Everywhere `task_slug` is currently used as a dir prefix, insert the
optional sub-project segment. Everywhere `task_slug` is used as a
filename stem, leave it alone — the filename stays derived from the
app slug unless the prompt names a file explicitly.

### 3.1 Update triggers — in descending authority

1. **Explicit nested path in the prompt.** `out/<app>/<sub>/v<N>/<file>`
   or `out/<app>/<sub>/<file>` sets both `task_slug = app` and
   `sub_project = sub`. If the full file path exists, `target_filename`
   is pinned to its basename (same rule as the existing
   `workspace_root + target_files` branch, extended one level deeper).
2. **Prior-build carry.** If the previous task in this session built
   under `out/<app>/<sub>/`, bare follow-ups ("fix that") inherit the
   sub-project via `active_sub_project` in the session hint — same
   mechanism as `slug_hint` in #330.
3. **Planner/researcher decision.** Out of scope for M3 — that is M2
   (`!decompose`) and M4 (automatic decomposition). M3 routes, it
   does not decompose.

### 3.2 Why *not* use a slash in `task_slug`

Tempting: just let `task_slug = "equation-solver/display-tex"` and
let `pathlib` do the concatenation. Rejected because `task_slug` is
also the source of `target_filename` (`f"{task_slug}{ext}"`), the slug
for git commit messages, the basename for symlinks
(`out/{task_slug}/{target_filename}`), and the argument to
`_detect_prior_extension`, `_generate_task_slug`'s sanitiser, and
several regex checks. Slash-in-slug would leak into all of those and
produce surprising artifacts (`equation-solver/display-tex.html` as a
*filename*, not a path). Keeping the two dimensions separate is
cheaper.

## 4. Detecting the trigger — why a regex may not be enough

The M0 case is easy: a well-formed `out/<app>/<sub>/v<N>/<file>.html`
reference is unambiguous once the regex is extended to capture more
segments. A tighter pattern than §2.1:

```python
_SUB_PATH_RE = re.compile(
    r"\bout/"
    r"(?P<app>[a-z0-9][a-z0-9-]*)/"
    r"(?P<sub>[a-z0-9][a-z0-9-]*)/"
    r"(?:v\d+/)?"
    r"(?P<file>[^\s)>\"'`]+)"
)
```

plus a "second segment must not start with `v<digits>`" guard so
`out/foo/v1/foo.html` (top-level, no sub-project) doesn't capture
`sub="v1"`.

What regex cannot do:

- **"Fix the typesetting"** — no path, just intent. Needs the session
  hint (§3.1 rule 2) or an LLM classifier.
- **Paraphrased paths** — "the display-tex page", "the sub-project I
  built last turn". Session hint covers the last case; the first
  needs a small LLM lookup against the set of `out/<app>/<sub>/`
  dirs.
- **"Add a sub-project called edit-tex"** — that's decomposition, not
  routing. M2, not M3.

Recommendation for M3: regex for rule (1), session hint for rule (2),
defer everything else. If rule-1 + rule-2 together cover the M0 and
the natural conversational follow-up, we have enough to validate the
mechanism before adding a classifier.

## 5. The smallest slice that would make M0 route correctly — and why it is wider than it first looks

Goal: when the user prompt contains `out/<app>/<sub>/…`, the coder
edits the named file in place rather than producing
`out/<app>/v{N}/<app>.html`.

### 5.1 First attempt (rejected): reuse `workspace_root + target_files`

The natural temptation is to piggyback on the existing workspace-mode
branch at [pa_runtime.py:541-545](../../src/runtime/pa_runtime.py):
when we see `out/<app>/<sub>/<file>`, set `workspace_root = <repo root>`
and `target_files = ["out/<app>/<sub>/<v?>/<file>"]` and let the
workspace-write path take over.

Walking the call graph ruled this out:

- **The coder's read path does not honour `workspace_root`.**
  [_read_existing_file at coder.py:563-610](../../src/agents/coder.py)
  has an `in_place` branch and a sandbox branch, but no workspace
  branch. Sandbox is what fires for workspace runs, and it builds
  its directory from `task_slug` alone: `out/{task_slug}` +
  `target_filename`. If we stuffed the full sub-project path into
  `target_filename`, the read joins to
  `out/equation-solver/out/equation-solver/display-tex/v1/display-tex.html`
  — nonsense. The fix-turn contract depends on a successful read
  (`existing_code` non-empty gates `is_fix_turn`), so a broken read
  silently demotes the turn to a create-turn full rewrite — the
  exact failure mode we are trying to prevent.
- **Write path has the symmetric problem.** `_write_workspace_and_return`
  would succeed because it joins `workspace_root + target_filename`,
  but the sandbox symlink and git-commit path at
  [coder.py:1660-1682](../../src/agents/coder.py) is guarded on
  `task_slug` alone and would either no-op (if workspace_root is
  set) or corrupt the `out/` top-level layout. Threading
  workspace_root through those guards is the same shape of change
  as threading a new field through.
- **`workspace_root` semantics are overloaded.** It currently means
  "this session is bound to a separate git worktree of a foreign
  repo, opened by `WorkspaceSession`." Co-opting it for "an `out/`
  sub-project that happens to live in our own tree" widens that
  meaning and invites a class of bug where an unrelated workspace
  path assumes git-worktree state that isn't there.

### 5.2 The actually-minimal slice — a new `sub_project` state field

A dedicated field inserted into the path template at every
construction site. The template goes from

```
out / task_slug / f"v{N}" / target_filename
```

to

```
out / task_slug / (sub_project or "") / f"v{N}" / target_filename
```

Required edits:

- [src/skills/slug_resolver.py](../../src/skills/slug_resolver.py):
  add `extract_pinned_file` returning `(app, sub, version_or_None,
  basename)`. ~40 LOC + tests.
- [src/types/agent_state.py](../../src/types/agent_state.py): add
  `sub_project: Optional[str]`. 2 LOC.
- [src/runtime/pa_runtime.py](../../src/runtime/pa_runtime.py):
  - In `add_task`, populate `sub_project` from the extractor and
    pin `target_filename` and `output_version` when the prompt
    names an existing file. ~20 LOC.
  - Add `sub_project` to `_carry_preferences`. 1 LOC.
  - Update the 5 `out/{task_slug}/v{N}/…` sites at lines 857, 866,
    872, 877-878, 1110-1131, 1187-1192, 1203, 1279-1288 to insert
    `sub_project` when set. ~15 LOC.
- [src/agents/coder.py](../../src/agents/coder.py):
  - Update `_read_existing_file` and `_resolve_existing_path`
    sandbox branches to honour `sub_project`. ~8 LOC.
  - Update `_write_and_return` sandbox branch for versioned dir,
    symlink, and git commit. ~8 LOC.
- Tests: extended `extract_pinned_file`, plus one coder integration
  test that exercises the M0 path.

Net: ~95 LOC across 4 files + tests. Wider than the scoping task
expected but not structurally deep — every site is a one-segment
Path insertion.

### 5.3 Recommendation

This is the right shape but it is *not* the ~50-LOC change the scoping
task budget assumes. The honest read is that the gap is wider than
one path-pinning tweak because `task_slug` has five semantic roles
(see §9) and the directory-role is entangled with the filename-role
at every site.

Two paths forward, pick one:

- **Land the slice as written.** ~95 LOC, one PR, fully covers the
  M0 case and does not paint the codebase into a corner. This is
  the recommended choice if P1 is stable and there is appetite for
  a day of coordinated plumbing.
- **Defer and consolidate with a `task_slug` refactor.** Split
  `task_slug` into `project_slug` (directory) and `app_name`
  (filename stem + commit prefix + symlink basename). Then
  sub-project routing is a one-line insertion of a second segment
  into `project_slug`. Larger refactor, cleaner end state, but
  lands later.

The slice in §5.2 is already written up in this note at enough
detail to implement directly. No further scoping work is required;
the next step is a review/green-light, not more investigation.

### 5.1 What this slice does NOT do

- It does not support bare "fix that" follow-ups against a
  sub-project — that needs `active_sub_project` in the session hint,
  which means extending `L1_session.slug_hint` (new field on whatever
  struct carries it) and updating the planner prompt to emit it. Add
  in a follow-up once the explicit-path case is landed.
- It does not support creating a new sub-project from a prompt like
  "add a display-tex sub-project" — that is M2 (decomposition).
- It does not teach the coder about sub-project boundaries for
  regression suppression — that is the point of P1 (tool-layer
  contract) plus the file-size shrink that decomposition gives you.
  Routing is independent of both.
- It does not touch the sandbox-mode `out/{task_slug}/v{N}/` layout
  for cases that *don't* mention a nested path. Those continue to
  behave exactly as they do today.

## 6. Non-goals for M3

From [per_concept_sub_projects.md §7](per_concept_sub_projects.md):
M3 is "sub-project-aware L1 routing", full stop. Explicitly out of
scope:

- Full decomposition orchestration (M2).
- Automatic architect fan-out (M4).
- A new tester-routing rule per sub-project (§5 open question —
  defer until we have more than one sub-project in one tree).
- Shared-asset hoisting / `shared/` sub-project directory (§4 risk —
  defer until duplicated theme CSS actually shows up in practice).
- Versioning semantics when sub-projects and top-level app both
  version (§4 risk — start by letting each sub-project version
  independently, compose never versions).

## 7. Risks in even the narrow slice

- **The regex false-positives on prose.** A user pasting a stack
  trace that happens to contain `out/foo/bar/baz.html` would trip
  routing. Mitigation: only route when the referenced file exists
  on disk (symmetric with `extract_pinned_slug`'s existing guard).
- **Shadowing the top-level slug.** If both
  `out/equation-solver/equation-solver.html` and
  `out/equation-solver/display-tex/display-tex.html` exist, a prompt
  mentioning only the former must *not* route to the latter. The
  regex per §4 captures the full segment, so this is a property of
  the extractor — covered by a test.
- **Symlink surgery.** `_write_and_return` updates
  `out/{task_slug}/{target_filename}` as a symlink to the latest
  version. Sub-project writes route through `_write_workspace_and_return`
  instead, which skips that symlink entirely — good for this slice,
  but it does mean the "latest of a sub-project" is not surfaced at
  the top of the UI. Note for M1 (multi-page).
- **Surgical-edit rejection must preserve the file.** With P1 (not
  yet in this branch) the coder's only mutation affordance in
  fix-turn mode is `_apply_edits_in_memory`. If the edit spec fails
  uniqueness/match, the file stays byte-identical and the tester
  gets the error. That property is what makes this slice safe —
  without it, a mis-routed edit would still full-file-rewrite the
  fixture. Depends on P1 landing (see m0_findings.md §"What P1
  changes for this scenario").

## 8. Recommendation

- **Produce the §5.2 slice in a dedicated PR, not as part of this
  scoping work.** ~95 LOC + tests; coordinated across 4 files but no
  structural depth. Safe because P1 (Edit/Write split + Read-before-Edit)
  has landed on main as [a9346ce](../../) — a mis-routed or
  partially-routed edit cannot full-file-rewrite a fixture any more.
- **Defer the session-hint carry** (`active_sub_project`) to a
  second PR, after the path-pinned case is validated against a real
  M0 re-run.
- **Defer the LLM classifier** until we have evidence the regex+hint
  pair is too narrow. Likeliest surfacing: a user saying "fix the
  typesetting" after building three sub-projects in one session.
- **Do not reuse `workspace_root`.** §5.1 walks through why — the
  read path, symlink, and commit guards are all keyed on `task_slug`,
  and the workspace abstraction already carries git-worktree
  semantics we don't want to overload. The `sub_project` field is
  the right shape even though it touches more files.
- **Revisit `task_slug`'s five roles before M4** (see §9). Without
  that split, every further sub-project or multi-page feature will
  touch the same ~10 path sites.

## 9. Structural concerns uncovered by this scoping

Two worth flagging; neither blocks the slice.

- **`task_slug` is overloaded.** It's currently (a) the output
  directory name, (b) the source of `target_filename`, (c) the git
  commit-message prefix, (d) a slug hint for the LLM researcher,
  (e) the basename for symlinks. A proper sub-project story
  eventually wants (a) and (b) separated — "directory I write into"
  is different from "what the app is called". This is a future
  refactor, not a blocker, but it will come due when M1 (multi-page)
  lands.
- **The workspace/in_place/sandbox mode matrix is already wider than
  it looks.** Three mode flags (`target_mode`, `workspace_root`,
  `workspace_id`) with partial overlap. Reusing `workspace_root` for
  sub-project routing widens that overlap further. Acceptable for
  M3, but a mode-reduction pass before M4 is likely warranted —
  otherwise the architect will have to learn a matrix before it can
  decide where to write.
