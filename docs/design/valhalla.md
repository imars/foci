# Valhalla: a federation of Lokis that runs a business

**Status:** design v0.1, not yet green-lit
**Author:** drafted 2026-04-20
**References:** Macrohard (simulated software company), Claude Cowork (multi-agent collaboration). [OpenClaw](https://github.com/openclaw/openclaw) considered and dropped — its differentiators (20+ channel inbox, device-spanning companion apps) are orthogonal to federation; its "multi-agent" is channel→agent routing, not cooperating agents.
**Related:** [self_improvement_loop.md](self_improvement_loop.md), [sub_project_routing.md](sub_project_routing.md), `project_foci_access_model.md`, `project_email_live.md`, `project_self_modify.md`

## 1. Thesis

A single Loki can already run a business. It has the pipeline, skill matrix, email, Git workflow, focus protocol, and proactivity ladder to cover every business function — fiduciary, legal, HR, design, production, distribution — sequentially. Valhalla is the upgrade that lets Loki run a business **in parallel**, by promoting the single orchestrator into a federation of generalist Loki nodes that coordinate over primitives Foci already ships.

Valhalla is not a capability unlock. It is a **throughput and attention** unlock. The solo Loki stays fully capable; a Valhalla guild is just that Loki horizontally scaled when one instance's attention becomes the bottleneck.

## 2. Core design rules

1. **Every Loki is a generalist.** Every node ships the full codebase, the full skill matrix, and full access to every agent role. Role is a *lean*, not a *gate*.
2. **Role = Soul + memory scope + (optional) training corpus.** Specialization is expressed through Soul bias (`Loki.yaml` + `önd.yaml` variants), a curated memory namespace, and optionally a role-shaped training corpus via the outsourcing pipeline. Never through stripped-down permissions.
3. **Dispatch is claim-based, not assigned.** The Coordinator publishes focuses to a shared queue; nodes claim by fit + current load. A one-node guild transparently claims everything itself — solo Loki is Valhalla with N=1.
4. **The spine is a shared Git ledger.** Company memory (focus state, artifacts, legal record, ledger) lives in one repo. Nodes are interchangeable workers around a persistent shared record.
5. **No new transport.** Inter-node RPC is `POST /api/triggers/inbound` with HMAC (already live). Async + human-copy channel is EmailSkill (already live). Focus state is Git (already live). Valhalla adds *semantics* on existing transports; it does not add new wire protocols.
6. **Authz does not change.** Root mode remains Ian-only. Nodes operate at proactivity 2–3, escalate via PushNotification + PR. A Ledger-lean node pushing design changes is a *soft* drift signal to observe, not a hard policy violation.

## 3. Unit of composition: a Loki node

A Loki node is:

- **Soul** — `voices/loki-<role>/` with identity file + STYLE.md + TUNING_FORKS.md biased toward a business function (e.g. `loki-counsel`, `loki-ledger`, `loki-design`, `loki-ops`, `loki-hr`, `loki-dist`). Same schema as existing voices; no new code.
- **Memory namespace** — its own SimpleMemory + ChromaDB + SQLite triple, scoped to `memory/<node-id>/`. Shared-company memory is read-only by default, written only via promoted commits on the Git spine.
- **Observation log** — its own append-only stream, feeding its own miner. Cross-node mining is a later milestone (see §6).
- **Out tree** — `out/<node-id>/<slug>/v<N>/` so artifacts never collide and provenance is trivial.
- **Skill/MCP matrix** — identical by default. A role lean may *pin* a subset to the top of the planner's consideration (Counsel pins EmailSkill + Writer; Ledger pins xlsx + future bank MCP); it never removes skills.
- **Proactivity envelope** — configurable per node, capped at 3. Root stays Ian-only.

Nodes are fungible at the process level. Killing one and spawning another with the same Soul + namespace should produce no user-visible discontinuity beyond in-flight focus claims being released.

## 4. Topology

**Guild, not mesh.** One Coordinator node (inherits today's `loki_planner`) is the entry point for external triggers — email, `/api/triggers/inbound`, UI. It publishes focuses to the shared queue. Specialist nodes subscribe and claim.

Reasons to start with a guild:
- Matches existing single-entry-point mental model; the Coordinator *is* today's Loki with a claim-queue bolted on.
- Avoids all-to-all chatter and the observability nightmare that comes with it.
- Easy to degrade: if all specialists are offline, the Coordinator just claims and executes itself — back to solo Loki without user-visible failure.

Mesh / peer-to-peer negotiation is a later milestone, gated on evidence that the guild's Coordinator is itself a bottleneck.

## 5. Coordination primitives

### 5.1 Shared focus queue

Extend `project.yaml` so a focus can declare:

```yaml
focus:
  slug: quarterly-filing
  assignee: any           # "any" | "<node-id>" | "<role>"
  depends_on: [bookkeeping-reconcile]
  bid_capabilities: [legal, writing]
  estimated_load: medium
```

The Coordinator publishes; nodes bid with `(fit_score, current_load, estimated_cost)`. Coordinator awards. Unclaimed focuses retry with backoff; if retries exhaust, Coordinator claims itself.

Focus state is a single file on the Git spine with optimistic locking (Git itself). Claim = commit. Contention is rare because focus cardinality is low; Git handles it trivially.

### 5.2 Transport

- **Synchronous:** node-to-node dispatch = `POST /api/triggers/inbound` with HMAC, payload is `{focus_slug, claim_token, payload}`.
- **Asynchronous / human-copy:** EmailSkill with `loki@foqi.org` variants per node (`counsel@`, `ledger@` as aliases routing to distinct mailboxes). Keeps humans in the CC loop for legal/fiduciary work where the paper trail matters.
- **State:** Git. One repo, one company, one history.

### 5.3 Artifacts

Every node commits to its own `out/<node-id>/…` subtree and opens PRs against the shared repo for anything that crosses nodes. Existing PR-based workflow, unchanged. The Coordinator's job is to batch related PRs into review bundles for Ian when proactivity caps at 3.

### 5.4 Observability

Aggregate each node's observation log into the miner (already designed in `self_improvement_loop.md`). One-pane view in the Svelte UI with a node selector. Cross-node correlation (did Counsel's filing depend on Ledger's reconcile?) uses the existing `call_context` propagation extended with `node_id`.

## 6. Milestones

**M0 — Two-node handshake.** Stand up `loki-prime` (Coordinator, existing Loki) + one specialist clone with a different Soul. Both point at the same focus queue. Specialist claims one focus type, prime claims the rest. Proves the federation primitive with the smallest possible blast radius. Recommend specialist = `loki-counsel` — leverages existing Writer + EmailSkill, low risk, visible value (Ian gets back reviewed correspondence).

**M1 — Three specialists + cross-node focus graph.** Add `loki-ledger` and `loki-design`. Introduce `depends_on` across nodes. First real test of claim contention and the Git spine under load.

**M2 — Role-specific training corpora.** Route each node's observation log into a role-shaped training job via the outsourcing pipeline. Counsel trains on legal correspondence, Ledger on financial reasoning, Design on loki-site hand-fix pairs. Corpora stay role-local; the codebase does not fork.

**M3 — Open specialist onboarding.** A third-party can stand up a new Loki, point it at the guild's trigger endpoint + Git spine, declare a role lean, and join. Gated on a robust handshake + trust model not yet designed.

**M4 — Mesh negotiation (maybe).** Only if M1–M3 show the Coordinator becoming the bottleneck. Default position: stay guild.

## 7. Open questions

1. **Role lean strength.** Pure Soul nudge, or also softer gates (e.g. Ledger's planner requires confirmation before touching `loki-site/`)? Default: soft, Soul-only. Add hard gates only when observed drift justifies.
2. **Multi-tenant vs single-guild.** One Valhalla per business, or one generalist guild serving multiple? The Git spine design assumes one-per-business; multi-tenant would require per-business memory namespacing at a level not yet designed. Recommend: defer multi-tenant to post-M3.
3. **Revenue / billing surface.** Out of scope for v0.1. A business-running Loki eventually needs to invoice, accept payment, manage AR/AP; none of that is designed here. Parked.
4. **Human-in-the-loop granularity.** At proactivity 3 the Coordinator batches PRs for Ian. At what frequency, and what's the escalation path when Ian is offline for days? Overlaps with the session-retention ethos — do not drop, queue.
5. **Failure modes.** What happens when two nodes both commit claims to the same focus in a split-brain? Git wins one, the other rebases and releases. Proven pattern, but worth explicit testing in M0.
6. **Channel-surface upgrade (separate track).** OpenClaw's 20+ messenger inbox + device companion apps point at a real Foci gap, but one orthogonal to federation. Track separately; do not let it scope-creep Valhalla.

## 8. Non-goals

- **Not a new agent framework.** Valhalla adds no new agent type. Every existing agent (planner, architect, coder, researcher, tester, executor, analyst, learner, writer) runs unchanged inside every node.
- **Not a new LLM routing layer.** The existing provider fan-out + health registry + circuit breaker handle LLM-level concurrency. Valhalla is about *task-level* concurrency, which is a different axis.
- **Not a rewrite of the Focus Protocol.** Valhalla extends the schema by one `assignee`/`bid_capabilities` block. The semantics of versioned immutable goals with success criteria are preserved.
- **Not a replacement for the self-improvement loop.** Valhalla consumes observation logs; it does not redesign them. The miner + promotion pipeline in `self_improvement_loop.md` is the prerequisite and will graduate from single-node to cross-node as part of M2.
