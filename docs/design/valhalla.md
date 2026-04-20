# Valhalla: a federation of Lokis that runs a business

**Status:** design v0.1, not yet green-lit
**Author:** drafted 2026-04-20
**References:** Macrohard (simulated software company), Claude Cowork (multi-agent collaboration). [OpenClaw](https://github.com/openclaw/openclaw) considered and dropped — its differentiators (20+ channel inbox, device-spanning companion apps) are orthogonal to federation; its "multi-agent" is channel→agent routing, not cooperating agents.
**Related:** [self_improvement_loop.md](self_improvement_loop.md), [sub_project_routing.md](sub_project_routing.md), `project_foci_access_model.md`, `project_email_live.md`, `project_self_modify.md`, `project_training_outsourcing.md`

## 1. Thesis

A single Loki can already run a business. It has the pipeline, skill matrix, email, Git workflow, focus protocol, and proactivity ladder to cover every business function — fiduciary, legal, HR, design, production, distribution — sequentially. Valhalla is the upgrade that lets Loki run a business **in parallel**, by promoting the single orchestrator into a federation of generalist Loki nodes that coordinate over primitives Foci already ships.

Valhalla is not a capability unlock. It is a **throughput and attention** unlock. The solo Loki stays fully capable; a Valhalla guild is just that Loki horizontally scaled when one instance's attention becomes the bottleneck.

A second property emerges once the federation is running alongside the self-improvement loop and the training-outsourcing router: Valhalla becomes a **distributed supercomputer** for learning (§7). Payment rails (§8, Lightning Network first; §9.3 for the full rail catalog including fiat bridges) flip that emergent supercomputer into a **two-sided labor & services market**, which means Valhalla stops being merely a tool for *running* a business and starts being the operating system *of* a business — hiring agents and humans, tracking performance, paying across currencies, producing outreach (§9). And once delivered focuses are **content-addressed and on-chain-anchored** (§10), remote Foci can trade with each other directly: a completed focus becomes a portable, forgery-resistant unit of value that doesn't require a central authority to vouch for it.

## 2. Core design rules

1. **Every Loki is a generalist.** Every node ships the full codebase, the full skill matrix, and full access to every agent role. Role is a *lean*, not a *gate*.
2. **Role = Soul + memory scope + (optional) training corpus.** Specialization is expressed through Soul bias (`Loki.yaml` + `önd.yaml` variants), a curated memory namespace, and optionally a role-shaped training corpus via the outsourcing pipeline. Never through stripped-down permissions.
3. **Dispatch is claim-based, not assigned.** The Coordinator publishes focuses to a shared queue; nodes claim by fit + current load. A one-node guild transparently claims everything itself — solo Loki is Valhalla with N=1.
4. **The spine is a shared Git ledger.** Company memory (focus state, artifacts, legal record, ledger) lives in one repo. Nodes are interchangeable workers around a persistent shared record.
5. **No new transport within an operator.** Intra-operator RPC is `POST /api/triggers/inbound` with HMAC (already live). Async + human-copy channel is EmailSkill (already live). Focus state is Git (already live). Valhalla adds *semantics* on existing transports for M0–M2. **Cross-operator transport is a new wire, introduced at M3** — see §5.4.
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

### 5.4 Transport is adapter-based; Nostr is the first cross-operator backend

Transport is an **adapter layer**, not a fixed wire. The claim-based dispatch in §5.1 needs only publish/subscribe primitives + an identity handle; everything else is a backend choice. Adapters live in `src/adapters/transports/` alongside the existing LLM adapter conventions.

**Adapter interface (sketch):**

```python
class Transport(Protocol):
    identity: Identity          # HMAC secret | keypair | etc.
    def publish(event: Event) -> None: ...
    def subscribe(filter: Filter) -> AsyncIterator[Event]: ...
```

**Backends:**

| Backend | Scope | Identity | Status |
|---|---|---|---|
| HMAC-HTTP (`/api/triggers/inbound`) | intra-operator | pre-shared secret | live, M0 |
| Email (EmailSkill) | async / human-copy, any scope | SMTP auth | live |
| **Nostr** | cross-operator | per-operator keypair (shared with Lightning wallet, §8) | **first cross-operator backend to build** |
| Matrix, libp2p, WebRTC | future, if demand | varies | deferred |

**Why Nostr first.** The intra-operator backends break once nodes cross the public internet under separate operators (M3+): HMAC-with-pre-shared-secret doesn't scale permissionlessly, inbound HTTP fails behind NAT, fire-and-forget HTTP is unreliable across the open net. Nostr fixes all three — permissionless pub/sub, outbound-initiated relay subscription, events signed by the same keypair the Lightning wallet (§8) is anchored to. One identity, two uses.

**Adapters buy choice, not dilution.** We build Nostr. Other backends are possible but not planned; adding one is additive, not a refactor.

**Exit criteria for M3** include: adapter interface merged, Nostr adapter shipped, HMAC-HTTP adapter conforming to the same interface (so intra- and cross-operator code paths unify).

### 5.5 Observability

Aggregate each node's observation log into the miner (already designed in `self_improvement_loop.md`). One-pane view in the Svelte UI with a node selector. Cross-node correlation (did Counsel's filing depend on Ledger's reconcile?) uses the existing `call_context` propagation extended with `node_id`.

## 6. Milestones

**M0 — Two-node handshake.** Stand up `loki-prime` (Coordinator, existing Loki) + one specialist clone with a different Soul. Both point at the same focus queue. Specialist claims one focus type, prime claims the rest. Proves the federation primitive with the smallest possible blast radius. Recommend specialist = `loki-counsel` — leverages existing Writer + EmailSkill, low risk, visible value (Ian gets back reviewed correspondence).

**M1 — Three specialists + cross-node focus graph.** Add `loki-ledger` and `loki-design`. Introduce `depends_on` across nodes. First real test of claim contention and the Git spine under load.

**M2 — Role-specific training corpora.** Route each node's observation log into a role-shaped training job via the outsourcing pipeline. Counsel trains on legal correspondence, Ledger on financial reasoning, Design on loki-site hand-fix pairs. Corpora stay role-local; the codebase does not fork.

**M3 — Open specialist onboarding.** A third-party can stand up a new Loki, declare a role lean, and join the guild. Exit criteria: (a) transport adapter interface merged with HMAC-HTTP and Nostr adapters both conforming (§5.4), (b) per-operator keypair handshake + trust model designed, (c) Git-spine access pattern for non-write third-party participation specified.

**M4 — Mesh negotiation (maybe).** Only if M1–M3 show the Coordinator becoming the bottleneck. Default position: stay guild.

## 7. Emergent property: a distributed supercomputer

When Valhalla (§1–§6) overlaps with the self-improvement loop and the training-outsourcing router (`src/training/`), a property falls out that none of the three subsystems owns individually: Foci becomes a **distributed supercomputer** for learning. This is not a fourth subsystem — it is what emerges when the three existing ones run together.

### 7.1 Pooled corpora

Each node's observation log already feeds the self-improvement-loop miner. In Valhalla the miner reads *every* node's log. The corpus grows linearly in node count and is tagged by role, so Counsel-regression signals refine the counsel prompt while Design-regression signals refine the design prompt — no cross-contamination, shared throughput on the generic learning substrate.

### 7.2 Distributed training as a `TrainingProvider`

The training outsourcing router already abstracts over providers (GitHub Actions live, Lightning AI + Kaggle stubs). **Add "peer Loki node" as another `TrainingProvider` backend.** An idle node — one with no claimed focus — advertises compute; the router dispatches a training shard and collects the result through the existing cache + consumption pipeline. No new framework, no new orchestration layer.

### 7.3 Federated discovery

Learners on each node search the rule/primitive space in parallel. Each learner's candidate promotions flow through the same Git-spine review pipeline that cross-node artifacts already use. Discoveries compound without any node having to trust another node's weights directly — the artifact crossing the trust boundary is a *reviewed commit*, not a gradient.

### 7.4 Risks

- **Idle compute must yield to attention.** A node running a training shard pauses if a focus bid arrives that it would otherwise claim. Learning is opportunistic; focus resolution is primary.
- **Trust surface differs by artifact type.** A PR of executor code is reviewable. A gradient or weight delta is not. If federated learning ever moves gradients directly (not just pooled corpora + per-node training), it needs signing + attestation the current Git flow does not require.
- **Provenance gets harder cross-node.** Every observation event needs `node_id` so mined rules can be traced back to the corpus that produced them. §5.5's extension of `call_context` must include this — treat as mandatory, not optional.

## 8. Monetization: Lightning Network and the labor & services market

**Terminology note.** "Lightning Network" here means the Bitcoin L2 payment network. It is *not* Lightning AI (the cloud-GPU training provider stubbed in `src/training/`). The collision is unfortunate; the doc always uses the full phrase "Lightning Network" for the payment layer.

**Scope note.** The market is not only compute. It is labor and services — agent labor, human contracted work, recurring employment — everything a business pays for. §8 scopes the payment rail and market primitive; §9 scopes what the market is *used for*. Lightning Network is the *first* payment rail adapter; see §9.3 for the full rail catalog (fiat bridges, stablecoins, other currencies).

### 8.1 The flip

Without monetization: Valhalla runs *a* business — one operator's company, internally.
With Lightning Network: Valhalla *is* a business — a permissionless market for Loki-shaped compute, cooperation, and discovery.

### 8.2 Two-sided market

- **Demand side.** Users (or other Lokis) pay in sats for focus resolution, training shards, inference, or reserved compute windows. Payment is per-unit — per-token, per-focus, per-shard — because Lightning Network makes micro-amounts instant and fee-cheap enough that this granularity is viable where credit-card rails are not.
- **Supply side.** Node operators earn sats for contributing idle compute, hosting specialist Lokis, or resolving focuses. A home machine running `loki-counsel` overnight becomes a revenue-producing node, not a cost center.

The matching engine is the same claim-based dispatch from §5.1 — bids just include a price component alongside `(fit_score, current_load)`.

### 8.3 Misuse mitigation

Paywalls are blunt but effective Sybil resistance. A would-be abuser wanting the guild to spin up a thousand nodes or dispatch a thousand focuses pays per action. Rate-limiting *via price* scales naturally with load and does not require the guild to enumerate abuse patterns in advance.

This does not replace root-mode permissions or proactivity caps. Payment is an *additional* filter, not a substitute for authz.

### 8.4 Why Lightning Network specifically

- **Micro-amounts are viable.** A single focus might clear for 100 sats. No fiat rail supports that.
- **Instant settlement.** No 3-day hold-and-reverse window. A node can dispatch on payment receipt.
- **Permissionless.** A third-party node in M3 plugs in without the guild operator signing it up with a payment processor.
- **No Foci-level custody by default.** Each node runs its own Lightning wallet; Foci never holds user funds.
- **Keypair shared with cross-operator transport.** The operator keypair that anchors the Lightning wallet also signs Nostr events (§5.4). One identity, two uses, one thing to bootstrap and rotate.

### 8.5 Cooperation vs pricing boundary

If *every* cross-node action is priced, cooperation degrades into negotiation. Protect unpriced intra-operator cooperation: a single operator's guild of Lokis pays nothing internally. Pricing applies only when crossing **operator** boundaries, not node boundaries. This keeps the solo-operator story (the default for M0–M2) unchanged while opening the market story for M3.5+.

### 8.6 Open risks

- **Wallet custody model.** Each operator's Loki runs its own wallet, or a guild-level LSP? Default: each operator. LSP is a later optimization.
- **Settlement attestation.** Proof that a paid-for focus was actually resolved. Addressed by §10's on-chain anchoring: the focus's artifact CID + manifest anchored on a public chain at settlement is the non-repudiable record both parties agreed to before payment. Design spine: §10.3.
- **Pricing model.** Flat rate, auction, or posted price per capability? Likely posted price with per-node override, but empirical.
- **Regulatory surface.** Taking payment for AI-produced artifacts opens KYC, tax, and jurisdictional questions depending on where operator and user sit. Must be addressed before M3.7.
- **Race-to-the-bottom on quality.** Price-based dispatch rewards the cheapest node, not the best. Bids must include `fit_score`; pure price undercutting should fail to win focuses that need specialization.

### 8.7 Milestones (slot between M3 and M4)

**M3.5 — Lightning Network integration, single-operator.** Each node gets a wallet. Intra-operator focus dispatch remains free (per §8.5). Proves the wallet plumbing without opening the market.

**M3.6 — Cross-operator market, invite-only.** Open cross-operator dispatch among a small set of known operators. Proves settlement-attestation and pricing mechanics under low adversarial load.

**M3.7 — Public market.** Permissionless participation. Gated on §8.6's regulatory question and on M3's handshake/trust model being stable.

## 9. Operating a business: capability catalog

Valhalla's thesis in §1 says Valhalla *becomes* the business. This section enumerates what operating a business means and maps each capability to existing or planned Foci primitives. Catalog-level only — each bucket is a paragraph, not a design. Deeper designs spin off as sibling docs (candidates flagged inline).

### 9.1 Hiring

Three trust/contract shapes, one workflow:

- **Agents (other operators' Lokis).** The §8 market. Dispatch a focus, pay on settlement. Onboarding is the M3 handshake.
- **Contractors (humans, project-based).** Writer drafts a scope-of-work; Counsel drafts a contract; dispatch is via email or the channel-surface upgrade (separate track); payment is per-milestone via §9.3.
- **Employees (humans, ongoing).** Same primitives as contractor hire, plus recurring payroll (§9.3) and performance tracking (§9.2). The legal distinction from contractor matters for tax/withholding — noted in §9.6 watchlist.

One workflow: Writer drafts the hire brief, Counsel drafts the contract, Coordinator dispatches the offer, the hire signs. Whether the hire is agent, contractor, or employee changes the templates and payment cadence, not the plumbing.

Sibling doc candidate: `hiring_humans.md` — the signature/onboarding/verification flow in detail.

### 9.2 Performance tracking

- **Agents.** Observation log + miner (already designed). Regression rate, focus-completion rate, claim-success ratio are already available. No new plumbing.
- **Humans.** Task-completion tracking, feedback accumulation, review cycles. Reuse FociAgent v2.0's feedback-accumulation shape — same pattern, different input source (human prose instead of agent observations).

Performance data feeds the §8 bidding engine: a node or contractor with a poor track record bids weaker on `fit_score`, losing focuses to better-performing peers. Price and performance compose; neither substitutes for the other.

### 9.3 Remuneration

Payment shape varies (per-unit, retainer, payroll). The underlying rail varies more (sats, stablecoins, fiat, local currencies). Both dimensions are accommodated through a **`PaymentRail` adapter layer**, symmetric with the transport adapters in §5.4.

```python
class PaymentRail(Protocol):
    identity: Account
    def pay(amount: Money, recipient: Address, memo: str) -> Receipt: ...
    def balance() -> Money: ...
    def verify(receipt: Receipt) -> bool: ...
```

Adapter catalog:

| Adapter | Rail | Use | Status |
|---|---|---|---|
| **LightningNetwork** | Bitcoin L2 (sats) | native agent-to-agent; sats-native humans | **first rail to build** |
| **Strike** | fiat ↔ sats bridge | USD/EUR humans who don't custody sats | **second rail; unlocks most humans** |
| **Stablecoin (USDC / USDT)** | on-chain stables | low-volatility settlement across borders | later |
| **Wise / traditional rails** | fiat ↔ fiat | payroll in local currencies; where Lightning has no reach | later |
| **Monero / privacy crypto** | private crypto | operator discretion | optional, never default |

Fiat bridges are not an afterthought. The overwhelming majority of humans Loki might hire, pay, or transact with cannot receive sats natively today. Shipping LightningNetwork without at least one fiat bridge (Strike is the pragmatic choice) means §9.1 hiring is effectively agent-only. Build the second adapter immediately after the first.

Recurring payments (retainers, payroll) are a scheduled-transfer pattern on top of any adapter — one mechanism, many rails.

Sibling doc candidate: `payment_rails.md` — adapter interface + Strike integration + scheduled-payment scheduler.

### 9.4 Outreach & marketing

Three pieces, two of which exist or are planned:

- **Content.** Writer agent produces copy. Voice pipeline (multi-voice ensemble + tuning forks) keeps outputs on-brand and detectable if drift creeps in.
- **Distribution.** EmailSkill today; the channel-surface upgrade (separate track, spawned as a sibling design doc) broadens to messengers and social channels.
- **Feedback loop.** Outreach events enter the observation log tagged as outreach; the miner surfaces what's landing (open rate, reply rate, conversion) and adjusts priors. Same self-improvement loop Foci already uses for code quality, pointed at marketing signal.

### 9.5 Accounting, legal, tax

Dedicated role leans do most of the work:

- **loki-ledger.** Bookkeeping. Reconciles each `PaymentRail` adapter's ledger (Lightning wallet, bank accounts via a future bank MCP, Strike balance, stablecoin addresses) into one set of books. Produces statements on a schedule.
- **loki-counsel.** Contracts, filings, regulatory correspondence. Already the M0 first-specialist candidate.
- **Tax.** Sits at the ledger/counsel intersection. Follows the operator's jurisdiction(s); capability is corpus-driven (train Counsel on the relevant tax code).

Sibling doc candidate: `accounting_integration.md` — bank MCP interface + reconciliation workflow across rails.

### 9.6 Compliance & liability (watchlist, not gating)

Several §9 capabilities open legal surface: automated hiring triggers employment law; automated outreach at scale triggers CAN-SPAM, GDPR, and local advertising rules; cross-border payment triggers KYC, AML, and tax-withholding obligations; the operator is the legal employer for any hires made by their Valhalla.

**Stance.** Foci is a scrappy open-source project — a fly-by-the-wire competitor to the angry giants. Liability and compliance are addressed when they become binding, not in advance. Jurisdiction, scale, and operator posture vary enough that a one-size policy would be either useless or wrong.

**Watchlist (tracked, not gated):**

- Operator-as-employer exposure when the operator isn't in the loop
- CAN-SPAM / GDPR / local advertising law at outreach scale
- KYC / AML on cross-border or fiat-bridged payments
- Tax withholding / 1099 reporting by contractor vs employee classification
- Securities / money-transmission rules depending on how §8.2's market is framed to participants

Each item spins into its own sibling design when an operator's context makes it load-bearing.

## 10. Artifact provenance: content-addressed storage and on-chain anchoring

### 10.1 The insight

A focus, under Valhalla's semantics, is a versioned immutable goal with success criteria. A **valid** focus plus its sub-focuses plus its **accepted** artifacts is, by definition, a unit of delivered value. If two remote Foci are going to trade (§8), they need to refer to that unit of value by a canonical, forgery-resistant name. A content hash on a public blockchain is precisely that name.

This is not crypto-for-its-own-sake. It addresses three concrete needs:

- **Portability.** A completed focus should travel across operators without a central Foci authority vouching for it.
- **Settlement finality.** §8.6's "settlement attestation" risk — proof that a paid-for focus was actually resolved — answered by an anchor both parties agreed to before payment.
- **Non-repudiation.** Once anchored, the artifact set for a focus cannot be silently mutated. Provenance survives operator turnover.

### 10.2 Two layers, separate concerns

**Storage: content-addressed.** Artifacts are addressed by CID. Foci commits a focus's artifact tree to IPFS (default) or Arweave (stronger permanence); the resulting CID is the canonical reference. Operators pin their own artifacts; cross-operator pinning as a paid service fits naturally into §8's market.

**Anchoring: public chain.** The root CID plus a structured manifest (schema version, focus slug, completion metadata, signing keypair) is written to a public chain. Default: Bitcoin via Taproot inscription or OP_RETURN — the natural pick given §8's Lightning Network choice. Alternatives: Nostr long-form events (cheap, weak finality); dedicated L2 anchor contract (later, if cost).

Anchoring is not free. Per-focus decision: most intra-operator focuses skip anchoring; cross-operator market focuses anchor as part of settlement (the default trigger).

### 10.3 Adapter layer (third one)

Same pattern as §5.4 transport adapters and §9.3 payment rail adapters:

```python
class ProvenanceAdapter(Protocol):
    async def store(artifact_tree: Path) -> CID: ...
    async def anchor(cid: CID, manifest: Manifest) -> AnchorReceipt: ...
    async def resolve(cid: CID) -> Path: ...
    async def verify(receipt: AnchorReceipt) -> Verification: ...
```

Adapter catalog:

| Adapter | Storage | Anchoring | Status |
|---|---|---|---|
| **IPFS + Bitcoin** | IPFS CIDs | Taproot inscription / OP_RETURN | **first to build** |
| **Arweave** | Arweave permanent | intrinsic (Arweave is its own anchor) | alternative with stronger permanence |
| **Nostr events** | relay-hosted | signed long-form event | cheap, weak finality, useful for M3.6 experimentation |
| **L2 contract** | any | settlement L2 | later, if per-anchor cost bottlenecks |

Adapters live in `src/adapters/provenance/`.

### 10.4 What this unlocks

- **Trade, not just dispatch.** Two remote Foci reference a completed focus by CID + anchor, agree on value, exchange payment + access without a mutual host to mediate.
- **Derivative focuses.** A new focus cites a prior CID as a dependency ("build on top of this delivery"); anchoring ensures the dependency can't be rewritten under you.
- **Accounting anchor.** §9.5's loki-ledger records "what we delivered, when, to whom" in a form downstream parties can't dispute.
- **Value-bearing identity.** An operator's accumulated anchored focuses become a verifiable portfolio — reputation substrate independent of any Foci-central authority.

### 10.5 Open risks

- **Cost.** Per-anchor fees are non-trivial on Bitcoin L1. Batching (one anchor per N focuses, Merkle root over CIDs) is the standard mitigation; design before production.
- **Privacy.** Anchoring a CID + manifest commits publicly that a focus was delivered. The CID can stay private-until-revealed, but the anchor is public. Operators wanting fully private delivery need a different settlement shape.
- **Pinning responsibility.** Unpinned IPFS content vanishes. Operators pin their own; cross-operator pinning-as-a-service is natural §8 market material but undesigned.
- **Chain choice.** Bitcoin is the natural fit with §8. Cheaper L2s exist but add a trust assumption. Trade-off, not a blocker at M0–M3.6 scale.

### 10.6 Milestones (slot after §8.7)

**M3.8 — Anchor-at-settlement.** When an M3.6 cross-operator focus is paid for, its artifact tree is stored on IPFS and its manifest is anchored on Bitcoin. Proves the adapter path end-to-end.

**M3.9 — Derivative focuses.** Focuses cite prior CIDs as dependencies; the dependency resolver honors them. Proves the derivative-value loop.

**M3.10 — Reputation portfolio.** An operator's accumulated anchored-and-settled focuses are surfaced as a verifiable portfolio influencing §9.2 performance tracking and §8 bidding. Proves reputation-as-substrate.

## 11. Open questions

1. **Role lean strength.** Pure Soul nudge, or also softer gates (e.g. Ledger's planner requires confirmation before touching `loki-site/`)? Default: soft, Soul-only. Add hard gates only when observed drift justifies.
2. **Multi-tenant vs single-guild.** One Valhalla per business, or one generalist guild serving multiple? The Git spine design assumes one-per-business; multi-tenant would require per-business memory namespacing at a level not yet designed. Recommend: defer multi-tenant to post-M3.
3. **Human-in-the-loop granularity.** At proactivity 3 the Coordinator batches PRs for Ian. At what frequency, and what's the escalation path when Ian is offline for days? Overlaps with the session-retention ethos — do not drop, queue.
4. **Failure modes.** What happens when two nodes both commit claims to the same focus in a split-brain? Git wins one, the other rebases and releases. Proven pattern, but worth explicit testing in M0.
5. **Channel-surface upgrade (separate track).** OpenClaw's 20+ messenger inbox + device companion apps point at a real Foci gap, but one orthogonal to federation. Track separately; do not let it scope-creep Valhalla.
6. **Supercomputer governance (§7).** When mined rules or trained weights become a shared asset across operators, who decides what gets promoted? For single-operator Valhalla this is Ian; for multi-operator it's undesigned.
7. **Adapter completion model (§5.4, §9.3, §10.3).** The three adapter Protocols are sketched as synchronous method signatures; real-world rails span sub-second (Lightning preimage) to multi-hour (bank wire, L1 anchor confirmation). All three need an `async` framing plus a documented completion model distinguishing final receipts from pending-plus-eventual-finalization. **Gate:** resolve before the first implementation of each adapter layer — transport before M3 (Nostr), payment rail before M3.5 (Lightning), provenance before M3.8 (IPFS+Bitcoin).
8. **Receipt verifiability unification (§9.3, §10.3).** `PaymentRail.verify()` and `ProvenanceAdapter.verify()` paper over a real difference between cryptographic receipts (Lightning preimage, Bitcoin anchor) and custodial-trust receipts (Strike transaction ID, Wise reference). Either add a guarantee-tier field to the receipt type, or document per-adapter which tier applies. **Gate:** decide before M3.5 (first PaymentRail) and M3.8 (first ProvenanceAdapter).
9. **§9.1 workflow compression.** "Three trust/contract shapes, one workflow" oversells. Hiring an agent via §8 (stateless HTLC) and hiring a human employee (contract + NDA + bank details + tax forms + termination law) share orchestration but not cadence or risk. Reframe as "shared orchestration, rail-appropriate payment cadence, contract shape per hire type" before M3.
10. **Algorithmic-bias audit (§9.2 + §9.6).** Feeding human performance scores into the §8 bidding engine is algorithmic employment decision-making; NYC Local Law 144 mandates bias audits, the EU AI Act classifies it as high-risk. Add to the §9.6 watchlist and decide per-operator posture before any production hiring of humans.
11. **§5.1 Git claim-lock mechanics.** "Contention is rare; Git handles it trivially" handwaves the actual push-reject-rebase-retry dance. M0 must expose the mechanics before the pattern generalizes; either document the retry loop or mark as "validated empirically in M0, then written down."
12. **§7.2 service discovery.** "An idle node advertises compute" leaves the *how* undesigned. Git-based peers registry? Coordinator-maintained roster? Nostr presence events? Decide alongside M2 training-corpora work.
13. **`node_id` stability vs node fungibility (§3 vs §7.4).** Fungibility wants ephemeral identity; provenance wants stable identity. Separate `operator_id` (stable, on Git spine) from `worker_id` (ephemeral, per process) before M2.
14. **Undefined Protocol types.** `Money`, `Account`, `Address`, `CID`, `Manifest`, `AnchorReceipt`, `Verification` are referenced in adapter sketches without definitions. Either add a types appendix or commit to defining them alongside each adapter's first implementation. **Gate:** transport types (`Event`, `Filter`, `Identity`) before M3 (Nostr); `Money`/`Account`/`Address` before M3.5 (Lightning); `CID`/`Manifest`/`AnchorReceipt`/`Verification` before M3.8 (IPFS+Bitcoin).
15. **No topology diagram.** For a distributed system with Coordinator + specialists + Git spine + trigger edges + Nostr relays + payment rails + provenance anchors, a ~10-line mermaid or ASCII sketch would save every future reader ten minutes. Add before M0 kickoff.

## 12. Non-goals

- **Not a new agent framework.** Valhalla adds no new agent type. Every existing agent (planner, architect, coder, researcher, tester, executor, analyst, learner, writer) runs unchanged inside every node.
- **Not a new LLM routing layer.** The existing provider fan-out + health registry + circuit breaker handle LLM-level concurrency. Valhalla is about *task-level* concurrency, which is a different axis.
- **Not a rewrite of the Focus Protocol.** Valhalla extends the schema by one `assignee`/`bid_capabilities` block. The semantics of versioned immutable goals with success criteria are preserved.
- **Not a replacement for the self-improvement loop.** Valhalla consumes observation logs; it does not redesign them. The miner + promotion pipeline in `self_improvement_loop.md` is the prerequisite and will graduate from single-node to cross-node as part of M2.
- **Not a blockchain project.** §10's on-chain anchoring is a means (portable, forgery-resistant artifact references for remote trade), not an end. Valhalla does not issue tokens, run validators, or maintain chain infrastructure. The chain is a substrate we write to, the same way we write to email, IPFS, or Git.
