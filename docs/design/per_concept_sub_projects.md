# Per-concept sub-projects: a decomposition pattern for non-trivial Loki builds

**Status:** design discussion, not yet green-lit
**Author:** drafted 2026-04-19 in response to conv2/3/4 eqn-editor findings
**Related:** #304 (surgical edit), #327/#328/#329/#330/#332/#334/#335 (L1 conversational layer), commits [1591fe7](../../) (conv2 recap) and [5519be7](../../) (conv3 recap)

## 1. Problem statement

Across three consecutive conversational sessions on the equation-editor build (conv2 on `out/mathjax-preview/`, conv3/conv4 on `out/equation-solver/`) the L1 plumbing now works: scope questions stay in chat, slugs pin correctly, lookups return real sizes, the tester actually executes JavaScript, and the phantom-completion guard catches fabricated fixes. What does *not* work is the coder's behaviour on user-feedback turns. When the user points at a real bug ("MathJax.typesetPromise needs an array") the coder applies the requested change but **rewrites the whole file from scratch**, dropping adjacent code: the dark theme disappears, `<textarea>` is replaced with `<input>`, an unwanted Solve button is added, the critical `preview.innerHTML = input.value` line gets commented out. The next turn asks Loki to undo the regressions, the coder rewrites again, fixes some things while breaking others. After 5–9 iterations none of them produces a working file.

The root cause is internal to the coder model: from its POV the file is one opaque string, the user's fix request is one paragraph, and rewriting the whole string is the path of least cognitive resistance even when surgical edits are technically available (the #335 routing succeeds but the model still emits full-file replacements). Conv4 confirmed this survives even the newly-added `iterative_refinement` flag — the bottleneck isn't a missing flag, it's that the coder has no reliable internal representation of "which lines belong to which feature."

Loki already has **structural diffing** (pipeline picks v{N+1} paths, surgical-edit preserves unchanged lines when it fires). What's missing is **conceptual diffing** — the system can't reason about "this turn is touching only the live-preview wiring, leave the rendering and solver code alone."

## 2. Proposed approach

Decompose a non-trivial build target into **conceptually-separable sub-projects**, each owning a narrowly-scoped piece. Each sub-project is an independent mini-pipeline with its own `out/<app>/<sub>/v{N}/` tree, its own tester fixtures, its own refinement loop. Once each piece works in isolation, a **composition layer** assembles them into the integrated app.

For the equation editor, a plausible decomposition:

| Sub-project        | Scope                                                 | Tester can check                      |
|--------------------|-------------------------------------------------------|---------------------------------------|
| `display-tex`      | MathJax typesets a fixed LaTeX string                 | rendered output contains `<mjx-…>`    |
| `edit-tex`         | textarea + live preview wiring (no MathJax)           | keystroke updates preview DOM         |
| `linear-solver`    | parser + closed-form for `ax+b=c`                     | unit tests on parser output           |
| `quadratic-solver` | parser + discriminant for `ax²+bx+c=0`                | unit tests on roots                   |
| `shell`            | HTML skeleton, dark theme, layout                     | visual snapshot of empty shell        |
| `composition`      | wire 1–5 into one HTML file                           | integrated smoke test                 |

Key claim: if the typeset code lives in its own tiny file with its own tests that exercise *only* typesetting, then the "fix typesetting" turn is structurally unable to regress the styling or textarea code — those concepts live in other files the turn never loads.

The same pattern unlocks multi-page apps naturally: each page is a sub-project, the app shell is the composition layer. That's probably where this earns its keep first, because page boundaries are unambiguous (unlike "concept" boundaries inside one page).

### 2.1 Per-sub-project research step

A sub-project's pipeline should optionally begin with a **research step** when the coder would otherwise have to guess at domain knowledge. The `quadratic-solver` sub-project is the canonical example: a small local model (DeepSeek, Qwen-Coder, etc.) is unlikely to remember the discriminant form reliably, and even for known formulas the preferred numerically-stable variant is non-obvious. A bounded researcher call — "how do I solve `ax²+bx+c=0` in JavaScript, return the roots as an array, handle complex and repeated cases" — produces a short reference the coder inlines as context for the build pass.

This already exists in Loki as the researcher agent (see #328/#332 where we taught the L1 layer *not* to spawn it on scope-confirmation). The sub-project pattern gives it a cleaner trigger point: each sub-project's manifest can declare `needs_research: true`, and the research output is cached at `out/<app>/<sub>/research/` so subsequent refinement turns on the same sub-project reuse it rather than re-querying. Per-sub-project scoping also fixes a real pain point from conv2: the researcher hallucinated unrelated PMI textbook content when invoked without a narrow target. A sub-project gives it a narrow target by construction.

Trigger heuristic options: (a) declarative — the decomposition step marks which sub-projects need research, (b) on-demand — the coder asks for research if its first build attempt fails a test, (c) both. (c) is probably right: declarative for known-hard domains (math, crypto, parsing), on-demand for surprises.

### 2.2 Landed work mapped to Lisp idioms

The proposal is a restatement of Lisp's bottom-up tradition (see §6.1 for the philosophical lineage) applied to agentic code generation. Each piece we've already shipped is an enactment of that tradition:

| Landed PR                              | Lisp idiom it realises                                                  |
|----------------------------------------|--------------------------------------------------------------------------|
| Edit-only coder contract (#337)        | Respecting existing definitions; no silent redefinition of working code  |
| Todos (#340)                           | One-primitive-at-a-time progression through a REPL-like session          |
| Observation log (#338 + #351/#353/#354) | The REPL transcript — every call visible, inspectable, mineable          |
| Miner M1 (#349)                        | Pattern recognition over usage: "what primitive is waiting to exist?"    |
| First promotion (#356)                 | Promoting a recurring pattern into a named, reusable invariant           |
| Sub-project routing (#346/#348/#350)   | Namespaced primitives that compose predictably                           |

The self-improvement loop as a whole is **bottom-up abstraction-raising**: observed patterns get lifted into named primitives (rules, skills, decomposition priors), and those primitives become the vocabulary the next layer reasons in. That's how `car`/`cdr`/`cons` produced Lisp, and it's how our coder-prompt invariants will accumulate.

## 3. Pros

- **Concept-level isolation prevents adjacent-code regressions** of the kind observed in conv2/3/4. A rewrite in `display-tex/` cannot touch the textarea wiring because the textarea wiring isn't in the file.
- **Sharper testers.** A `typeset_test.html` that loads MathJax and asserts `<mjx-math>` appears in the DOM is cheaper to write and less ambiguous than a test for the whole composed app. Validation surface shrinks, signal-to-noise goes up.
- **Multi-page apps fall out for free.** The current model has no first-class notion of a second page; decomposition makes it trivial.
- **Long conversations stay coherent.** Each turn maps to one sub-project, not a monolith. The planner has a narrower attention surface.
- **Plays well with surgical edit (#304/#335).** Small files + small requests + surgical tool = less to drop. The scope for regression is bounded by the sub-project size, not the app size.
- **Parallelism is available** (even if we don't use it at first). Sub-projects with no dependencies can build concurrently.
- **Workspace reuse.** A `display-tex` that works is a reusable artifact the user can compose into the next math app they build.
- **Cheap, targeted research.** A narrow sub-project is a clean trigger point for the researcher agent (see §2.1) — small local models can fetch the one piece of domain knowledge they actually need (discriminant formula, MathJax API surface) without the scope creep that caused the conv2 PMI-textbook hallucination.

## 4. Cons / risks — honest

Several of the concerns in earlier drafts have clean answers in the Lisp bottom-up tradition (see §6.1), so the honest set of remaining risks is narrower than it first appeared. What's left:

- **Ambient-state composition hazards.** Browser runtime has global scope, CSS cascade, MathJax timing, and window-level event ordering — more like Lisp's dynamic `*special*` variables than pure lexical closure. Primitives can be individually clean and still clash at compose time. This is a real tax on composition testing that Lisp doesn't pay, and it's where the bugs the user actually hit in conv2/3/4 (preview not updating, MathJax async-init race) lived. Decomposition reduces per-primitive regression blast radius but does not catch this class. The composition-layer tester has to be sharp, not just a smoke test.
- **The discipline has to be tooled, not trusted.** A human Lisper practises bottom-up as culture — they write `car`, test it, write `cdr`, test it, never rewrite `car` when they meant to extend `cdr`. An LLM practises whatever its prompt and affordances push it toward. The coder's rewrite-from-scratch habit was the discipline failing. Edit-only (#337) + todos (#340) + observation log (#338) encode the discipline; without those, the LLM regresses. So the cons here are not about decomposition — they're about *maintaining the bottom-up discipline inside an agent*, which is a tooling investment we have to keep paying.
- **Sub-project granularity.** Not a judgement call in the vague sense — the Lisp answer is sharp: *a primitive belongs if it has a clear isolation test.* `display-tex` qualifies (tester checks `<mjx-math>` appeared). A speculative `theme-colors` wouldn't — no isolation test, so it's not a primitive, it's a CSS snippet. The risk isn't "picking the right grain" so much as "not over-decomposing into primitives without testers."
- **Workspace UX explosion.** `out/<app>/<sub>/v{N}/` nesting is Nx5–Nx10 more directories than today. The web UI's file browser has to evolve to summarise sub-project heads without flooding the user. Real cost, already known.
- **Cost and latency multiply.** N sub-projects ≈ N× pipeline invocations, N× tester runs, N× LLM spend. For a 50-line demo that today builds in one pass for cents, per-build cost can climb sharply. Parallelism mitigates latency, not cost. M2-promoted primitives (rules, skills) amortise this over time but the early phase is net more expensive.
- **Conversation-intent mapping adds a dimension.** "Fix that bug" was a slug-disambiguation problem at project granularity, solved by #327/#330. Sub-project granularity adds a second dimension — the L1 planner now has to decide both *which project* and *which sub-project*. Sub-project-aware routing is §7 M3 and is itself a tooling-investment item.
- **Workspace explosion.** `out/equation-solver/v3/equation-solver.html` becomes `out/equation-solver/{display-tex,edit-tex,linear-solver,quadratic-solver,shell,composition}/v{N}/…`. The UI is already cluttered; this is Nx5–N×10. Users inspecting artefacts will struggle.
- **Cost and latency multiply.** N sub-projects ≈ N× pipeline invocations, N× tester runs, N× LLM spend. For a 50-line demo that today builds in one pass for a few cents, the per-build cost could climb sharply. Parallelism mitigates latency, not cost.
- **Conversation-intent mapping gets harder.** "Fix that bug" is already a slug-disambiguation problem (solved in #327/#330 at project granularity). Sub-project granularity adds a second dimension — the L1 planner now has to decide both *which project* and *which sub-project* a vague reference points at. The user wants to say "fix the typesetting"; Loki has to route that to `display-tex` without ambiguity.
- **The composition layer inherits the same rewrite-the-whole-file pathology.** If the coder's habit when asked to "wire these together" is to emit a monolithic HTML file, we've just moved the problem up a level. The composition step itself needs a surgical/template-based discipline.
- **Versioning semantics get murky.** If `display-tex/v3` and `linear-solver/v5` are the current heads, is the composed app `equation-solver/v1` with a manifest pointing at those, or does the whole app version monotonically? Both have trade-offs.

## 5. Open design questions

- **Decomposition: automatic, explicit, or hybrid?** Does an architect agent propose the decomposition, or does the user spec it (`/decompose equation-editor into display-tex edit-tex solver shell`), or do we start with hybrid where the user nudges and the agent refines?
- **Trigger heuristic:** how does Loki decide a request is "one sub-project" vs "needs decomposition"? First-line size estimate from the planner? An LLM classifier over the prompt? User annotation? Probably: start with a flag (`!decompose`) and measure uptake before automating.
- **Sub-project contract:** what's the interface between a sub-project and the composition layer? Options: (a) pure function exports via `<script>` include, (b) stringified HTML fragments concatenated, (c) module imports, (d) postMessage between iframes for full isolation. (a) is simplest for the HTML target; (d) is most faithful to the isolation claim but overkill.
- **Conversational planner routing:** how does L1 know which sub-project "that" refers to? Probably a new layer of slug-pinning analogous to #327/#330: session carries both `active_project` and `active_sub_project`, updated when a sub-project is named or a build runs against it.
- **Unit of refinement:** today `iterative_refinement` runs against the whole file. Per-sub-project refinement is the obvious shift, but we also need a composition-level refinement step when integration bugs appear.
- **Conceptual diffing concretely:** three options, pick one — (a) a static *feature registry* per project that tags files to concepts, (b) an LLM classifier that labels every edit with its concept, (c) no classifier — the directory structure *is* the classifier. (c) is cheapest and probably sufficient if the decomposition is clean.
- **Interaction with existing slug-pinning (#327/#330):** sub-projects probably need their own session-scoped `active_sub_project` hint. Composition across the two hint levels needs spec'ing.
- **Test routing:** N sub-projects ≠ N tester runs per turn. A turn that touches `display-tex` should run only its tester plus the composition smoke test. Need a routing rule tied to which sub-project the edit landed in.
- **Shared assets:** designated `shared/` sub-project with read-only imports? Hoisted at compose time? Duplicated? Pick one before it becomes a bug magnet.
- **Workspace UX:** flat `out/<app>/v{N}/` is navigable today. Nested `out/<app>/<sub>/v{N}/` needs a UI story — probably a summary view at `out/<app>/` showing sub-project heads and the composed artifact.
- **Research cache invalidation:** per-sub-project research output at `out/<app>/<sub>/research/` is cheap to cache but can go stale (library APIs change, the sub-project's scope widens mid-conversation). Policies: TTL, manual re-research flag, or invalidate-on-scope-change detected by the planner. Start simple (no expiry, manual re-run), add policy when it bites.

## 6. Comparison to prior art — Lisp bottom-up, Claude Code gold standard

Two reference points ground this proposal. **Lisp bottom-up programming** is the philosophical lineage — a 60-year tradition of building small things that work, testing them interactively, and combining them into applications. **Claude Code** is the modern agentic crystallisation of that tradition and the execution framework Gold mode is explicitly targeting. Read together, Lisp says *why* the pattern works and Claude Code says *how it's been made to work at scale for LLM-driven development*.

### 6.1 Lisp / bottom-up programming — the philosophical lineage

Lisp is a language that writes languages that write languages. You begin with atoms, pair them with `cons`, and the pair is itself an atom in the next layer's vocabulary — a building block that builds the building blocks. Code is data; data is code; a macro is a program that writes programs, which can themselves be macros that write macros. The REPL is Lisp talking to Lisp about Lisp. Its metacircular evaluator describes Lisp in Lisp on a single page, and from that page every other feature grows. Sixty years on, the fixed point still hasn't moved — which is itself the point.

> "Lisp isn't a language, it's a building material." — Alan Kay
>
> "Lisp is so great not because of some magic quality visible only to devotees, but because it is simply the most powerful language available." — Paul Graham
>
> "Lisp is worth learning for the profound enlightenment experience you will have when you finally get it; that experience will make you a better programmer for the rest of your days, even if you never actually use Lisp itself a lot." — Paul Graham

The Lisp tradition, from McCarthy's 1958 paper through SICP (Abelson/Sussman, 1984) and Paul Graham's "Programming Bottom-Up" (*ANSI Common Lisp*, 1995), treats a program as a language being grown from primitives. You don't architect top-down and hope the leaves implement cleanly; you build small procedures that solve well-defined sub-problems, test each interactively at the REPL, then use them as vocabulary for higher-level ones. By the time you reach the "application" layer, most of the work is already done in the primitives, and the top-level program reads almost declaratively.

Four specific lessons from that tradition directly inform the sub-project pattern:

- **"Every program is a language."** The sub-projects are Loki's way of growing the domain language for a given app. A math app's language is `{display-tex, edit-tex, linear-solver, quadratic-solver, shell}`; a portfolio site's language is `{home, about, contact, composition}`. The composition layer is a program *in* that language, not a container around it.
- **A primitive belongs when it's independently testable.** This gives us a sharp granularity test (§4 above). `display-tex` has a tester that asserts `<mjx-math>` appeared — it's a primitive. `theme-colors` has no such test — it's a CSS snippet, not a primitive. The REPL-testability criterion is how Lispers decide what gets a name; it's how we should decide what gets a sub-project.
- **Recurring patterns get hoisted to shared vocabulary.** In Lisp, the third time you write the same three-line idiom, you factor it into a macro or a helper. In Loki, the third time the miner sees a pattern (a regression class, a tester rule, a successful recipe), it's a promotion candidate. The self-improvement loop is literally this idiom-lifting discipline, automated. See §2.2 for the PR-by-PR mapping.
- **Wishful thinking — name the abstraction first, build the primitives that fulfill it.** SICP's planning technique: write the solution at the abstraction level you want to work at, treating not-yet-existing functions as if they exist, then implement them. This is exactly what an architect agent does when it emits a decomposition manifest. The user says "a 3-page portfolio site"; the architect names the four sub-projects; the orchestrator dispatches builds to fulfill the names.

Where the Lisp analogy strains: ambient runtime state. Lisp functions on clean data; HTML runs in a browser with global scope, CSS cascade, MathJax timing, and window-level event ordering. Primitives can be individually correct and still collide at compose time (this is the one remaining honest con in §4). That's why the composition layer's tester matters more in our setting than in a pure-function Lisp environment.

### 6.2 What Claude Code does that we should match

- **Sub-agents with isolated context windows.** `Agent(subagent_type=..., prompt=...)` spawns a task with its own context window, narrow tool allowlist, and a self-contained prompt. The parent thread gets back a summary, not a transcript. Parent context stays clean; the sub-agent's exploration or build can be verbose without polluting the driver. This is our sub-project pipeline run, almost literally.
- **Worktree isolation as a first-class flag.** `Agent(isolation: "worktree")` gives the sub-agent a physical copy of the repo on its own branch. Loki already uses worktrees for `!self_modify`; extending the same mechanism to sub-project runs gives us parallel Level-2 execution with zero new plumbing around file conflicts.
- **Background execution with explicit completion signals.** `Agent(run_in_background: true)` — the parent doesn't poll; the runtime notifies on completion. This is the right shape for Level-2 auto-coding: fan out N sub-projects, get notified as each one's pipeline finishes, compose when all are green.
- **Plan mode as a distinct phase.** `EnterPlanMode` forces a read-only design step before any mutation. Directly maps to the architect/decomposition phase of our sub-project proposal — and solves the "when does decomposition happen" open question by making it a gated state, not a heuristic.
- **Skills as reusable scoped capabilities.** Named, invocable, with their own instructions and expected inputs. A `display-tex` sub-project that works once should be promotable to a skill the next math app's decomposition step can cite by name.
- **The Edit tool as a forced-diff contract.** `Edit(old_string, new_string)` cannot rewrite a file. `Write` exists but is a separate, semantically-distinct call the model treats as "create/replace." The parent must Read before Edit. This trio is the single biggest structural pressure against rewrite-from-scratch — and it's orthogonal to decomposition. Claude Code would still mangle code if it had a `rewrite_file` tool in place of Edit.
- **Todos for per-task progress.** Lightweight per-task state kept outside the model — a pattern we could adopt for sub-project status without needing a full workflow engine.
- **Layered context (CLAUDE.md).** Global, project, and subdirectory context are merged automatically. The shared-assets question in §5 has a direct answer in this pattern: `out/<app>/CLAUDE.md` or equivalent holds the shared theme/contract, each sub-project directory inherits it.

### 6.3 Mapping onto Gold mode and Level-2

| Claude Code concept              | Gold mode (conversational)                                 | Level-2 (auto-coding)                                        |
|----------------------------------|------------------------------------------------------------|--------------------------------------------------------------|
| Main thread + sub-agent dispatch | User + L1 planner; sub-projects = dispatched pipeline runs | Single orchestrator fanning out sub-project runs             |
| `isolation: "worktree"`          | Already present for `!self_modify`; extend to sub-projects | Default on; each sub-project gets its own worktree + branch  |
| `run_in_background`              | Rarely needed — user is waiting                            | Default for sub-projects; compose on completion fan-in       |
| `EnterPlanMode`                  | Scope/confirmation turns already do this informally        | Explicit architect step before coder fan-out                 |
| Skills                           | Reusable sub-project templates cited by name               | Same, but also the composition-layer templates               |
| Edit / Write / Read              | Coder's fix-turn affordance (see 6.4 below)                | Same contract, enforced at the coder-tool layer              |
| Todos                            | Per-session sub-project checklist                          | Per-run sub-project status board for the orchestrator        |

### 6.4 Where Claude Code's approach diverges from ours — and why it matters

- **Rewrite-from-scratch is prevented at the tool layer, not the workspace layer.** This is the most important observation in this section. The conv2/3/4 regressions aren't structurally inevitable — Claude Code avoids them on files orders of magnitude larger by offering only `Edit(old_string, new_string)` as the mutation affordance in fix-turn-like contexts. Loki's surgical-edit mode (#304/#335) is a *routing* decision — the coder can still produce a full-file replacement even when the mode is "active." Matching Claude Code means making the diff the *only* affordance during fix turns, with full-file `Write` reserved for `create` turns. Decomposition is orthogonal to this fix and cannot substitute for it.
- **Sub-agents report findings, the parent mutates.** Claude Code sub-agents almost never write files that land directly in the user's tree; they return summaries that the parent thread uses to drive an Edit. Our sub-project pipelines write directly into `out/<app>/<sub>/v{N}/`. Mirroring Claude Code more faithfully would route sub-project output through a composition step that owns the app tree — sub-projects propose, the composer disposes. This is a bigger structural shift than the sub-project proposal as written, and deserves discussion before we commit.
- **Composition is ambient for Claude Code, explicit for us.** Claude Code operates on existing code, so integration is already in the repo. Loki generates from scratch, so every sub-project decomposition inherits a composition problem Claude Code never has. This is the single hardest part of the analogy — the composition layer has no Claude Code analogue and will need to be invented, not ported.
- **Claude Code's Read-before-Edit is enforced.** The Edit tool errors if the file hasn't been Read in the current session. This forces the model to establish context before mutating. Loki's coder gets the file contents injected into context; there's no ritual that makes the coder *attend* to them. Matching Claude Code means treating the read as a distinct step with its own output the coder must quote from.

### 6.5 Other prior art (brief)

- **Monorepo layouts (Lerna/Turborepo/Nx).** Lesson: task-routing tooling ("only rebuild what changed") is the hard part, not the directory structure. Nx's dependency graph is the analogue to per-edit sub-project routing if we ever need it.
- **Component-driven dev (Storybook).** Lesson: isolation catches style/prop bugs cheaply; integration bugs require a separate layer. Supports our prediction that composition-layer testing is load-bearing.
- **Microservices vs monolith.** Lesson: decomposition is cheap to do early, expensive to reverse. Keep sub-project boundaries loose and revisit per project.
- **Agent ensembles (CrewAI/AutoGen).** Lesson: the coordinator becomes the bottleneck. Relevant to composition-layer design, not to sub-project design.

### 6.6 The complementary fixes

Taken together, the Claude Code comparison points at three fixes that are complementary, not alternatives, and all should be pursued:

1. **Tool-layer contract (match Claude Code's Edit/Write split).** In fix-turn mode, the coder's only mutation affordance is `edit_file(path, old_string, new_string)` — no `write_file`. `write_file` is reserved for `create` turns. Full-file replacements require an explicit tool call that the runtime (not the model) must authorise. This directly addresses the conv2/3/4 pathology and is the smallest of the three changes.
2. **Workspace decomposition (the sub-project proposal above).** Shrinks blast radius, enables L2 parallelism via sub-agent-style dispatch, unlocks multi-page apps, and mirrors Claude Code's sub-agent + worktree pattern. The bigger architectural investment, but it's what makes L2 auto-coding feasible at scale.
3. **Todos as first-class progress state (match Claude Code's TodoWrite pattern).** Lightweight per-session checklist held outside the model: L1 planner writes todos when dispatching multi-step work (e.g. a decomposition into sub-projects); L2 orchestrator writes todos for its architect's output and marks them as sub-project pipelines complete. Todos are the user-visible surface of decomposition at localhost:7860 — without them, decomposition is invisible progress. Todo state changes also emit observations into the unified log from `self_improvement_loop.md`, giving the miner crisp per-task signals to learn from.

(1) is higher-leverage for the immediate pain. (2) is the larger architectural bet. (3) is the glue — it makes (2)'s decomposition visible and makes (2)'s outcomes mineable by the self-improvement loop. The §9 recommendation treats all three as first-class.

## 7. Phased implementation plan (if green-lit)

**Milestone 0 — throwaway experiment (0.5–1 day).** Hand-author a `display-tex` sub-project (one HTML file + a tiny tester). Run a conversational session: "add MathJax typesetting to the fixed string `E=mc^2`." Measure: does the coder touch only that file, and does a subsequent "change the string to a^2+b^2=c^2" request regress anything? This tests the core hypothesis before building any orchestration.

**Milestone 1 — multi-page app via sub-projects (1–2 days).** Multi-page is the cheapest real use case because page boundaries are unambiguous. Add `!multi_page` (or just let the architect emit it) producing `out/<app>/<page>/v{N}/` trees with an explicit `composition/` for the shared shell. No conceptual diffing yet, just file-level decomposition.

**Milestone 2 — user-explicit concept decomposition (2–4 days).** `!decompose` flag on a build request: user spells out sub-project names and their scopes, Loki builds them in sequence, composition is a separate final step. This is where we learn what the composition-layer bugs actually look like.

**Milestone 3 — sub-project-aware L1 routing (2–3 days).** Teach the conversational planner about `active_sub_project`. Bare "fix that" turns route to the last-touched sub-project. Slug-disambiguation analogous to #327/#330 but one level deeper.

**Milestone 4 — automatic decomposition via architect agent (open-ended).** Only attempt after M0–M3 have given us enough ground truth to evaluate a proposer. Likely an LLM call with a few-shot prompt over prior decompositions.

Stop at any milestone if the evidence says it's not earning its keep.

## 8. Decision needed from Ian

The smallest experiment worth running: **Milestone 0 above — hand-author a `display-tex` sub-project, run one conversational session, see if adjacent-code regressions disappear.** This is half a day of work, requires zero runtime changes, and directly tests the central claim. If the regression disappears, we have evidence for the whole pattern. If the regression shows up *inside* the sub-project (i.e. the coder drops the typesetting code while trying to fix it), then the problem is coder behaviour, not workspace structure, and decomposition won't save us.

**Specific ask:** green-light the M0 experiment, or propose a sharper test. No runtime code changes needed to run M0 — just a hand-authored fixture plus one session log.

## 9. Recommendation

Run M0 this week. Treat it as a falsification test for the decomposition hypothesis, not as the first step of an assumed-correct rollout. If M0 wins cleanly, push M1 (multi-page via sub-projects) because it has the best pain/complexity ratio — real user demand, unambiguous boundaries, minimal new orchestration. Hold off on M2+ until multi-page has shipped and we see whether composition-layer bugs dominate or stay quiet.

Parallel track, regardless of M0 outcome: keep pressing on the coder-model root cause. The rewrite-from-scratch habit is the actual pathology; decomposition is a containment strategy, not a cure. A harder surgical-mode contract (coder emits only a diff, never a full file, in fix-turn mode) is the complementary fix and probably cheaper to attempt.

Second parallel track: land todos (§6.6 item 3). They're near-zero risk, user-visible within a day, and unlock clean observation-log signal for the self-improvement loop. Worth doing independent of whether M0 or the tool-layer fix hits their targets.
