# Self-improvement loop: Loki studies its own conversations to improve auto-coding (and vice versa)

**Status:** design discussion, not yet green-lit
**Author:** drafted 2026-04-19 as a sibling to [per_concept_sub_projects.md](per_concept_sub_projects.md)
**Related:** [project_learner_self_sustainment.md](../../../Claude/memory/project_learner_self_sustainment.md), [project_learner_extender.md](../../../Claude/memory/project_learner_extender.md), [project_self_modify_increment3.md](../../../Claude/memory/project_self_modify_increment3.md), [feedback_session_retention.md](../../../Claude/memory/feedback_session_retention.md), commits 1591fe7 / 5519be7 (conv2/3 recaps)

## 1. Problem statement

Foci's core thesis is self-improvement. Loki currently runs in three layers of increasing proactivity — L0 (least proactive, completion-style), L1 (Gold mode, conversational planner), L2 (auto-coding, autonomous pipeline). Each produces rich data during operation: user corrections, decomposition choices, regression events, tester verdicts, final acceptance or abandonment. None of that data currently flows back into the system as an improvement signal. Each layer operates in a read-only relationship to its own history.

The conv2/3/4 equation-editor sessions make the opportunity cost concrete. Across those three sessions the user corrected the coder on the same regression class — dropped theme, replaced textarea with input, commented-out critical line — more than a dozen times. Each correction is a labelled example of a coder failure mode. None of those corrections ever updated a prompt, a skill, a tester rule, or a negative-example set. Next session, the same regressions occurred. This is the target of the self-improvement loop: close the feedback circuit so that a correction made once in L1 becomes a constraint the L2 coder observes thereafter (and vice versa).

## 2. Proposed approach

Four pieces, introduced in order of dependency:

1. **Unified observation log.** A single append-only stream that every layer writes to. Schema accommodates L0/L1/L2 uniformly even if initial mining focuses on L1↔L2.
2. **Miner / learner agent.** Periodic Claude-based pass over the log extracts candidate improvements: regression classes, successful recipes, decomposition templates, tester rules. This reuses the learner extender infrastructure already designed.
3. **Promotion pipeline.** Candidates don't auto-land. Each promotion is a reviewable commit that adds a skill, a coder-prompt rule, a tester rule, or an architect decomposition prior. Human-gated at first, selectively automated later.
4. **Eval harness.** Before-and-after benchmark that measures regression rate, integration-bug rate, user-correction count across a frozen set of replayed sessions. Promotions that don't move the needle are reverted.

The loop: layer runs → observation logged → miner extracts candidate → promotion pipeline proposes change → eval harness scores it → change lands or is reverted → layer runs with updated behaviour. Scoped per project initially, with promotion to cross-project scope as a later step once signal generalises.

## 3. What each layer produces

The three layers produce asymmetric signal. The loop's value comes from exploiting the asymmetry, not averaging it.

| Layer | Role                   | Proactivity | Ground-truth quality                  | Context quality                    | Throughput |
|-------|------------------------|-------------|---------------------------------------|------------------------------------|------------|
| L0    | CLI completion         | least       | crisp (accept/reject per completion)  | thin (single-turn, no build)       | highest    |
| L1    | Gold mode conversational | medium    | fuzzy (user corrections in prose)     | rich (full conversational history) | lowest     |
| L2    | auto-coding pipeline   | most        | crisp (tester pass/fail per build)    | medium (architect + coder traces)  | medium     |

**L1 → L2:**
- User corrections in prose become labelled regression examples. "you dropped the theme" + before/after file = a tagged negative example for the coder's fix-turn prompt.
- Natural-language decomposition hints ("first just do the typesetting, then worry about the editor") become priors for the architect agent.
- Tester gaps — bugs the user caught that the tester missed — become new tester rules.
- Abandoned sessions (user gave up after N iterations) mark hard failure modes worth flagging in the coder prompt.

**L2 → L1:**
- Auto-coding runs at scale produce prompt calibration data. Which coder-prompt shapes minimise regression rate? Feed the winners back into L1's coder invocations.
- Sub-projects that pass their composition tests consistently become candidate skills that L1 can cite by name, short-circuiting rediscovery.
- Decomposition-quality scores (architect choice vs composition outcome) tune the architect's priors that L1 inherits when it dispatches.
- Raw coder behaviour — unmediated by chat — is a calibration signal for whether L1-side fixes (e.g. the Edit-only tool contract from `per_concept_sub_projects.md` §6.5) are actually moving the underlying model's output.

**L0 → L1/L2:**
- L0 is the CLI completion path — lowest-proactivity layer, single-turn `loki <prompt>` style usage with no conversational state and no build loop.
- High-throughput crisp signal on local model capabilities: does DeepSeek 0-shot remember the quadratic discriminant? Does Qwen-Coder emit a correct `typesetPromise` call?
- Establishes per-model capability maps that the architect agent can query when deciding what to delegate vs what to research first.
- Schema slot defined from day one so CLI sessions are captured as they happen; active mining deferred until L0 sees more usage and the throughput actually materialises.

**Bidirectional cross-pollination:**
- Successful L2 compositions replay as L1 demo sessions ("here's a working equation editor") that become few-shot examples.
- L1 conversational fixes inform L2 auto-refinement loops (if the user says "undo that", auto-refinement learns to revert rather than patch).

## 4. Pros

- **Compounds over time.** Every session improves the next. The equation-editor pain is a one-time cost if the loop is in place.
- **Reuses existing infrastructure.** Learner extender design, self-modify with worktree isolation (Increment 3 landed, safe for unsupervised use), session retention. The missing pieces are schema, miner prompts, and eval harness — not net-new infrastructure.
- **Cross-layer learning shares cost.** L0's crisp-but-thin signal calibrates model choice; L1's rich signal provides regression taxonomy; L2's crisp-and-medium signal validates promotions. No layer is redundant.
- **Makes tester and skill catalogues grow by observation.** Instead of a human writing each tester rule, the miner proposes rules derived from caught bugs, and the human approves.
- **Natural home for the architect's decomposition priors** from the sub-project proposal. Decomposition quality improves with data, not just design.
- **Observability for free.** The unified log is also the debugging tool — "why did that session go off the rails?" becomes a query, not a log-diving exercise.

## 5. Cons / risks — honest

- **Overfit to recent sessions.** If the user mostly builds equation editors, promotions will over-index on MathJax. The eval harness must use a deliberately-diverse benchmark or the loop narrows the system over time. This is a real risk, not a theoretical one — Foci's user base is currently one person.
- **Promotion authority is a governance problem.** Auto-promoting changes to a live system is how self-modifying agents get interesting and how they also break themselves. Every class of promotion needs an explicit authority level (human-only / auto with revert / auto-land).
- **Signal-quality asymmetry is hard to fuse.** L1 has rich context but fuzzy truth; L2 has crisp truth but thin context; averaging doesn't work. The miner has to be deliberately aware of which layer it's reading and weight accordingly.
- **The miner is a Claude agent** and therefore inherits all the cost, latency, and occasional-hallucination properties of any LLM pipeline. A hallucinated candidate that passes eval by chance would be actively harmful. Eval harness design matters more than miner design.
- **Unified schema is a commitment.** Once layers write to a common log format, changes to the format are migrations. Over-specify early and we pay forever; under-specify and we re-scan from scratch. Design the schema for additive evolution (new optional fields, no required semantic changes).
- **Storage and privacy.** Full session transcripts contain user prompts, file contents, potentially secrets. Retention already says don't delete; this proposal implies more tooling reads the log. Need access controls even in single-user mode, and a redaction pass before any cross-project promotion.
- **Feedback loop latency.** A miner that runs nightly and promotes weekly is slow; one that runs per-session is expensive and noisy. Pick a cadence that matches the observed rate of novel patterns, not a default.
- **Negative-example prompts bloat.** "Known regressions to avoid" grows monotonically unless pruned. The prompt-budget consequence is real and not small — L2 coder prompts are already near the context-efficient sweet spot.
- **Eval harness is itself a learned artifact** and can drift from reality if it's not updated. Static benchmarks rot. A replay-based harness using recent real sessions mitigates this but is more expensive to maintain.

## 6. Open design questions

- **Observation schema.** What's in the log? At minimum: timestamp, layer (0/1/2), session id, turn id, user-utterance (if L1), dispatched task, decomposition (if any), sub-project outcomes, tester verdicts, user-next-action (accept/correct/abandon), final file state. Open: how much raw model output do we store? Full token stream is expensive but necessary for some prompt-calibration work.
- **Promotion taxonomy.** Categories in scope: (a) coder negative examples, (b) tester rules, (c) skills, (d) architect decomposition priors, (e) L1 CORE_PROMPT refinements. (e) is included but behind a stricter gate than the others because drift or instability there has the largest blast radius — it shapes every conversational turn.
- **Authority levels.** Per category, what's the gate? Proposed defaults: (a) human-reviewed always, (b) auto-promote if eval harness delta ≥ threshold, (c) human-reviewed always initially, (d) human-reviewed always, (e) **strict gate** — human-reviewed always + mandatory eval-harness delta ≥ threshold across a *large* replay set (not just recent sessions) + staged rollout (canary project first) + auto-revert on any regression signal in the first N subsequent sessions. Never auto-promoted regardless of delta.
- **Miner cadence.** Per-session (high signal, high cost), nightly (balanced), weekly (cheap but slow). Probably hybrid: lightweight per-session classification, heavy weekly synthesis.
- **Eval harness composition.** Replay-based (run frozen sessions against current system, compare outputs) vs synthetic (purpose-built fixtures). Replay has better ecological validity; synthetic is cheaper and more diverse. Do both.
- **Cross-project generalisation gate.** When does a pattern learned on project X apply to project Y? Probably: opt-in at project-start ("inherit learned patterns from shared pool"), with the pool being human-curated initially.
- **Relationship to Claude Code's skills mechanism.** If Gold mode targets Claude Code as the gold standard (per `per_concept_sub_projects.md` §6), promoted skills should use Claude Code's skill format directly so they're portable.
- **How does the loop handle user preference drift?** "Last month the user said X, this month they said ¬X." Probably: timestamp every promotion source and decay older contradictory signal rather than treating the log as timeless.
- **What observations does L0 need?** L0 is the CLI completion path; even with thin context it produces crisp accept/reject signal per completion. Minimum schema fields: model, prompt-shape-hash, completion, user-accepted (bool), latency, cost. Captured from day one; actively mined later once throughput warrants.

## 7. Relationship to the sub-project proposal

The self-improvement loop and the sub-project proposal are independent but synergistic.

- Sub-projects generate **more and cleaner training signal.** Per-sub-project testers produce crisper pass/fail than whole-app testers. The composition layer is where integration bugs land, so it becomes the richest source of learned patterns.
- The loop **makes decomposition get better over time.** The architect's decomposition priors are exactly the kind of thing the miner should learn, and they're otherwise hard to specify by hand.
- Running order: either can go first. The loop can start mining current non-decomposed sessions immediately; decomposition makes the signal cleaner later. I'd run them in parallel.

They do not share infrastructure except the observation log, which both benefit from.

## 8. Phased implementation plan (if green-lit)

**Milestone 0 — schema + silent logging (1–2 days).** Define the observation schema. Instrument L1 and L2 to write to it. L0 schema slot reserved, writer stubbed. No miner yet. This is pure plumbing — nothing changes about behaviour, we just start accumulating structured data. Zero risk.

**Milestone 1 — read-only miner (2–3 days).** Run the miner weekly over accumulated observations. Output a human-readable report: candidate regression classes, candidate tester rules, candidate skills. No promotions yet. Goal: validate that the signal is actually there and the miner's extraction is sane. The report itself is the deliverable.

**Milestone 2 — human-gated promotions, narrowest categories (3–5 days).** Enable promotion for coder negative examples and tester rules only — the two lowest-risk categories. Every promotion is a PR the human reviews. Measure: does the coder's regression rate on the affected class go down? Measure via the next natural L2 run, no purpose-built harness yet.

**Milestone 3 — eval harness (1 week).** Replay-based harness over a frozen set of recent sessions. Run before/after every candidate promotion. Block promotions that don't improve the measured metric. This is the gate that makes automated promotion safe.

**Milestone 4 — skill promotion (1+ week).** Add skill as a promotion category. Skills use Claude Code's format to stay portable. Needs sub-project work from the sibling doc to be landing in parallel — a sub-project that consistently passes its composition test is the natural candidate.

**Milestone 5 — architect decomposition priors (1+ week).** Learn from which decompositions produced fewer integration bugs. Feed back into the architect agent's prompt. Requires both the loop and sub-projects to be running.

**Milestone 6 — selective auto-promotion (open-ended).** For categories where the eval harness delta has historically been a reliable predictor of real improvement, auto-promote when the delta clears threshold. Human still reviewable after the fact; auto-revert if subsequent sessions show regression.

Stop at any milestone if signal isn't materialising.

## 9. Decision needed from Ian

The smallest experiment worth running is **Milestone 0 — schema + silent logging.** It is plumbing only, cannot regress anything, and starts accumulating data the moment it lands. Until data exists, the rest is speculation.

**Specific ask:** green-light M0 (silent logging). **Resolved 2026-04-19:** L0 is confirmed as the CLI completion path; L1 CORE_PROMPT refinements are in-scope for promotion but behind the strict gate described in §6 (authority level (e)).

## 10. Recommendation

Land M0 this week, in parallel with the Claude-Code-matching upgrades already spawned from `per_concept_sub_projects.md`. Run M1 (read-only miner) after two weeks of accumulated data — sooner is noisy, later is overkill. Hold M2+ until M1's report demonstrates the signal is actually extractable by a Claude-based miner; if it isn't, the whole loop needs redesign before further investment.

Explicit near-term scope: the loop initially improves L2 (and captures L0 observations for later mining). L1 CORE_PROMPT refinements are permitted as a promotion category but gated strictly (§6 authority level (e)) — no L1 change lands until the eval harness is running (M3) and has demonstrated stable, predictive deltas on lower-risk categories first. This preserves the plumbing wins from #327/#328/#329/#330/#332/#334/#335 while leaving the door open for measured improvement later.

End state if this works: Loki reaches a point where novel bug classes observed in one session do not reappear in subsequent sessions, where sub-projects that work become named skills by observation rather than by design, and where the architect agent's decomposition choices measurably improve over time without a human rewriting its prompt. That's the compounding Foci is built to produce.
