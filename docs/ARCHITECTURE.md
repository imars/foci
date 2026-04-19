# Foci Architecture

Foci (codename: Loki) is a multi-agent AI system that orchestrates focused swarms around versioned, success-measurable goals.

## System Layers

```
Human / Admin UI
  Loki front-end (Svelte 5 + Tailwind) with View/Dash toggle, multi-session sidebar, detail slider, pipeline log

Focus Registry & Storage
  Hybrid Persistence Hierarchy (SimpleMemory + VectorMemory ChromaDB + DbSkill SQLite)

Coordination
  LangGraph state machine (PARuntime) + conditional routing + HybridLLMRouter

Agent Runtime
  YAML-driven agents + centralised skills (11+ skills including Editing, Email, MCP, Browser, WebSearch, Permissions)

Control & Safety
  Pipeline hooks dispatcher + knowledge-YAML validator + plan-approval gate + per-skill permission matrix (ASK/ALLOW/DENY)

User Surfaces
  Slash commands + spawn-task chips (Analyst-proposed, auto-completing)

Context Economy
  Deferred skill schemas (SkillRegistry) + semantic compaction (rolling summary) + isolated researcher subagent

Training Outsourcing
  src/training/ (cache + consumption + router) — LocalProvider live; Lightning/Kaggle/GitHubActions pending credentials

LLM Providers
  Parallel racing across 7 providers (OpenRouter, Cerebras, Mistral, Google, NVIDIA, DeepInfra, Cloudflare) + Ollama local
  Provider health monitoring with automatic failover + weighted round-robin rotation

External Services (MCP)
  DuckDuckGo, Context7, Sequential Thinking, Git, Filesystem, Fetch, Playwright

Email Integration
  EmailSkill (IMAP/SMTP, provider-agnostic) — loki@foqi.org via Resend

Specification Layer
  ArchitectAgent (researcher delegation + static fallbacks)

Knowledge & Decomposition
  Domain rules + build steps (config/knowledge/*.yaml) with splice engine (knowledge.py)

Reflection & Learning
  Cross-session heuristic pattern detection (reflection engine + journal with 7-day TTL)
  LearnerAgent for autonomous knowledge discovery (symbolic YAML extraction + neural transformer training)

Observability
  Analyst agent, DbSkill logs, vector snapshots, memory inspector, versioned output folders, agent status API,
  StatusLine (with live token accounting + budget meter), TodoTracker, chapter markers
```

## Agents

| Agent | File | Version | Role |
|-------|------|---------|------|
| Planner | `src/agents/planner.py` | 0.3.0 | Routes tasks to specialist agents |
| Architect | `src/agents/architect.py` | 0.2.9 | Produces and decomposes focus specifications; skips researcher for simple tasks |
| Coder | `src/agents/coder.py` | 0.3.1 | Three-mode generation (tool-call, text extraction, diff-based); retry with model escalation |
| Researcher | `src/agents/researcher.py` | 0.3.0 | Multi-RAG research with Pydantic structured output |
| Tester | `src/agents/tester.py` | 0.2.0 | Validates HTML/Python, max 5 iterations, knowledge-driven test patterns |
| Executor | `src/agents/executor.py` | -- | Executes sandboxed code |
| Analyst | `src/agents/analyst.py` | 0.1.0 | Read-only systems analyst; gathers signal bus, task history, reflections, system resources |
| Assistant | `src/agents/assistant/` | 0.2.3 | User-facing frontend (CLI + Gradio); level-1 proposes plans decisively |
| Learner | `src/agents/learner.py` | 0.1.0 | Autonomous domain knowledge discovery (symbolic YAML extraction + neural transformer training) |
| LearnerExtender | `src/agents/learner_extender.py` | 0.1.0 | Auto-improvement track: proposes new DSL primitives from gap-mined examples, retries with feedback, auto-applies on a feature branch, registers detectors in composition search |
| Writer | `config/agents/writer.md` | 0.1.0 | General-purpose prose agent (markdown, not Python). Routed to by `loki_planner` on prose-keyword prompts; embodies whichever voice is passed in the user prompt (see [VOICES.md](VOICES.md)) |
| Meta (Foci) | `src/agents/meta/` | 2.0.0 | Self-improvement cycle with feedback accumulation (max 5 cycles) |

Most agents load configuration from a companion `.yaml` file (no hard-coded prompts). Executor and Meta agents are configured programmatically. Writer is a markdown agent (focus_022 loader) — see [docs/AGENTS_AS_MARKDOWN.md](AGENTS_AS_MARKDOWN.md).

## Pipeline Flow

```
User prompt
    │
    ▼
loki_planner.plan()  ──────────────► chat reply (no dispatch)
    │
    ├── prose-keyword intent ──► Writer
    │                              │
    │                              ▼
    │                          load voice (identity + style guide injected;
    │                          tuning forks NOT injected — used post-draft)
    │                              │
    │                              ▼
    │                       Turn 1: draft  ──► Turn 2: self-check rewrite
    │                              │              │
    │                              │              ▼
    │                              │       embed-rerank vs tuning forks
    │                              │       (plagiarism + drift detection)
    │                              ▼
    │                       FileSkill.write(target_file) → Output
    │
    └── code/build intent ──► Planner → Researcher → Architect → Coder → Tester → Output
                                  ↑                                 │         │
                                  │                  (model escalation)       │
                                  └──────────── (retry on failure) ───────────┘
```

Level-1 Loki is chat-first: every prompt goes through [loki_planner.plan](src/api/loki_planner.py) (focus_018), which returns either a direct chat reply or a dispatch instruction. Prose-keyword prompts (write, draft, article, dispatch, op-ed, blurb, README) route to **Writer** with a priority override (focus_025) and never reach the code pipeline; runtime_wrapper executes the two-turn draft → self-check → file-write flow. For code/build intent, the Planner decides which agents are needed and routes accordingly. Loop-breakers prevent infinite cycles. On step advance, tester validates first before invoking coder. Coder skips execution when the pipeline already succeeded. When the target file is inside `loki-site/`, Coder prepends [loki-site/DESIGN.md](loki-site/DESIGN.md) to its prompt (focus_027) so self_modify runs match hand-fix output.

## Code Generation Modes (Key Finding)

CoderAgent supports three modes, auto-selected per task:

1. **Tool-calling** -- Remote LLMs with structured output (default for cloud models)
2. **Text extraction** -- Full-file regeneration (large local/cloud models)
3. **Diff-based** -- Snippet-only output, spliced programmatically via `knowledge.py` (small models <=8B params, existing file >=500 bytes)

**Diff-based generation is the core technical breakthrough of the Foci pipeline.** Instead of regenerating entire files each step, the coder outputs only the changed snippet and splices it deterministically. This reduces per-step token count by 5-10x, unlocking small local models (1.7B-8B) for complex multi-step coding that previously required 70B+ cloud models.

Results with a 12-step Rubik's cube:
- **qwen3:4b** -- all 12 steps, 3.5 minutes (previously required 70B+)
- **qwen3:1.7b** -- 10/11 steps, 6.5 minutes (previously timed out completely)

The formula: decompose into narrow knowledge-driven steps + generate only the diff + splice deterministically.

## Knowledge-Driven Decomposition

Domain knowledge files in `config/knowledge/*.yaml` define:

- **Build steps** -- Sequential sub-tasks with test patterns and diff hints
- **Coder rules** -- Domain-specific constraints (e.g., `THREE.WebGLRenderer` not `THREE.Renderer()`)
- **Tester checks** -- Validation patterns loaded automatically
- **Templates** -- Steps with `skip_llm: true` apply templates directly without LLM invocation

The `src/runtime/knowledge.py` splice engine merges step outputs intelligently.

## Model Preference Threading

User-specified model preferences flow from Loki UI through the full pipeline:

1. User selects model/coding mode in Loki
2. Stored in SimpleMemory (`task_model_preference`, `task_coding_mode`)
3. Each agent node reads from LangGraph state, falls back to SimpleMemory
4. Automatic model escalation on repeated tester failures

## Skills

Agent I/O is centralised through skills in `src/skills/`:

| Skill | File | Role |
|-------|------|------|
| FileSkill | `file_skill.py` | Atomic file writes, JSON helpers, directory listing |
| GitSkill | `git_skill.py` | Commits, branches, focus branch creation |
| DbSkill | `db_skill.py` | SQLite facts, vector snapshots, research logging |
| EmailSkill | `email_skill.py` | IMAP/SMTP email (provider-agnostic: Zoho, Migadu, Fastmail, Gmail); zero external deps |
| EditingSkill | `editing_skill.py` | Read/Edit/Grep/Glob primitives for surgical multi-file edits (focus_016) |
| Permissions | `permissions.py` | Per-skill ALLOW/ASK/DENY policy resolver with persisted decision cache |
| SchedulerSkill | `scheduler_skill.py` | Cron-style scheduled agent triggers |
| SkillRegistry | `registry.py` | Deferred tool-schema lookup — advertises skills by name, fetches full schema on demand |
| WebSearchSkill | `web_search_skill.py` | Per-engine health tracking, dynamic priority routing, rolling performance metrics |
| BrowserSkill | `browser_skill.py` | Browser automation (navigation, clicks, form filling, screenshots) |
| GitHubSkill | `github_skill.py` | Issue creation from signals, PR management |
| MCPClient | `mcp_client.py` | Model Context Protocol bridge — lazy connections, tool discovery, async invocation |
| PageExtractor | `page_extractor.py` | Structured data extraction from web pages |
| DependencySkill | `dependency_skill.py` | Package resolution, installation verification |

## Hybrid LLM Routing

Remote models (Groq, Anthropic, OpenRouter) handle personality and reasoning with a safe read-only tool subset. Local Ollama handles tool execution, memory operations, and summaries. The `HybridLLMRouter` LangGraph node manages selection.

Fallback chain: Remote → Local → MockLLM (guaranteed output under rate limits).

## MCP Integration

The Model Context Protocol layer (`src/skills/mcp_client.py`) connects agents to external tool servers configured in `config/mcp_servers.yaml`:

- **DuckDuckGo Search** -- Web search with health-based priority routing
- **Context7** -- Live documentation for 9,000+ libraries
- **Sequential Thinking** -- Structured reasoning tool
- **Git** -- Repository operations via MCP
- **Filesystem** -- Sandboxed file access (scoped to `out/`)
- **Fetch** -- URL content retrieval
- **Playwright** -- Headless browser automation

MCP awareness is injected into all agent system prompts. Connections are established lazily and health-monitored.

## Iterative Refinement

Multi-turn refinement within a single session allows progressive improvement of pipeline outputs. Users can send follow-up messages via `POST /api/tasks/{id}/message` to refine results without restarting the pipeline. The Loki assistant maintains conversation context across turns.

## Parallel Provider Racing

The `LLMProvider` in `src/runtime/llm_provider.py` fans out across 24+ wired providers: GitHub Models (24 access-verified models), Groq, OpenRouter, Cerebras, Mistral, Google, NVIDIA, DeepInfra, Cloudflare, SambaNova, DeepSeek, Cohere, xAI Grok (`grok-4`, `grok-4-fast-reasoning`, `grok-4-fast-non-reasoning`), and Anthropic. On each request, multiple providers are raced in parallel (configurable race count, default 3). The first successful response wins and remaining futures are cancelled. On failure, the system falls back sequentially through remaining providers before reaching MockLLM. `provider_health` session-disables any provider that returns a permanent 402/403 (so a single bad token never poisons the rotation), and CoderAgent escalates to the remote tier before churning through small local models on hard tasks.

Priority lists and race settings are configured in `config/model_priority.yaml`.

## Hybrid Persistence

Three-tier stack:

1. **SimpleMemory** -- Fast JSON KV store + message history + auto-prune
2. **VectorMemory** -- ChromaDB with Ollama embeddings for semantic recall; auto-recovers from corrupt databases
3. **DbSkill** -- SQLite with structured facts, gated vector snapshots, confidence thresholds

## Versioned Output

Every pipeline run produces artifacts in `out/<task-slug>/v<N>/`. LLM-generated slugs name the task directory. Each iteration creates a new version folder. No output is ever overwritten.

## Cross-Session Reflection

The reflection system (`src/reflection/engine.py`, `src/reflection/journal.py`) detects patterns across sessions without requiring LLM calls:

- **Recurring failures** -- Tracks output-type failures (3+ on the same extension triggers a reflection)
- **High-effort tasks** -- Flags tasks where average tester iterations exceed 3
- **Model-specific issues** -- Detects patterns tied to specific models
- **Repeated signals** -- Identifies recurring signal bus patterns

Each reflection has a 7-day TTL and includes category, evidence, and actionable suggestion. Extension-aware heuristics provide template-based remediation for common output types (.pdf, .xlsx, .png, .svg, .html).

## Proactivity Levels

Loki operates at four proactivity levels:

| Level | Name | Behavior |
|-------|------|----------|
| 0 | Reactive | Skip execution, respond only when asked |
| 1 | Conversational | Chat-first via `loki_planner.plan()`; dispatches full pipeline only when the prompt needs agent work |
| 2 | Active | Auto-execute builds (requires long-press to enable, danger glow) |
| 3 | Root | Autonomous analysis + intervention via Analyst agent |

Level 1 was realigned in focus_018 (`conversation_baseline`): `runtime_wrapper` routes prompts through [loki_planner.plan](src/api/loki_planner.py) first, which returns a `LokiActionPlan` — either a direct chat reply or a dispatch instruction. This mirrors the Claude Code chat loop and reserves expensive pipeline runs for prompts that actually need agent work. Level 2 requires a deliberate long-press gesture to prevent accidental activation. Level 3 enables the Analyst agent for continuous health monitoring and autonomous system intervention.

## Session Management

Multi-session support (`src/memory/session_store.py`) allows concurrent isolated sessions:

- Sessions indexed sequentially with metadata (id, title, timestamps, events, task_ids)
- Per-session activity indicators and pulse animations in the sidebar
- Memory scoped by `session_id` to prevent cross-session bleed
- Session CRUD via REST API (`/api/sessions`)

## Frontend

- **Svelte 5 + Tailwind** -- Real-time pipeline log, detail slider (4-level filtering), OutputPreview with version navigation
- **View/Dash Toggle** -- Long-press top-right badge toggles between View (artifact preview) and Dash (monitoring) modes; double-tap toggles panel full/closed
- **DashPanel** -- Shows agent status, memory inspector, task history, and Analyst reports across all monitoring sections
- **Multi-Session Sidebar** -- Session list with activity indicators, per-session settings, long-press delete with arm/disarm toggle
- **FastAPI SSE** -- Server-sent events for streaming pipeline events to the UI, agent status endpoint

## Testing

Test suites covering the core systems:

- `tests/test_decomposition_hypothesis.py` -- Proves small LLMs succeed on decomposed tasks but fail on monolithic prompts
- `tests/test_rubik_decomposition.py` -- 12-step Rubik's cube with diff-based and cloud model approaches
- `tests/test_loki_reflection_scenarios.py` -- 26 unit + 2 live integration tests for Loki self-reflection routing
- `tests/test_reflection.py` -- Reflection journal and pattern detection engine
- `tests/test_concurrent_sessions.py` -- Simultaneous task submission and SSE streaming
- `tests/test_model_selector.py` -- Complexity classification and LLM escalation
- `tests/test_feedback_loop.py` -- Feedback loop convergence and step advancement
- `tests/test_knowledge.py` -- Domain matching, build steps, and validation
- `tests/test_arc_transformers.py` -- ARC puzzle transformer training and batch testing (20/20 pass rate)
- `tests/test_email_skill.py` -- EmailSkill send/receive and provider fallback
- `tests/test_learner.py` -- LearnerAgent symbolic and neural learning pathways

## Claude Code Parity (focus_010)

`focus_010` is an umbrella focus that absorbed the strongest abstractions from Claude Code into Foci without breaking the existing pipeline. Every sub-focus is additive or opt-in behind a feature flag, so the LangGraph routing contract keeps working at every step. Landed across [focus_011..019](config/meta/):

### Observability Surfaces (focus_011)

Three additive UI layers over the SSE stream:

- **StatusLine** -- Running per-agent status strip showing task counts, current provider, and (via focus_019) live token usage + a budget-fill bar keyed off per-provider context windows.
- **TodoTracker** -- In-UI todo list mirrored from agent-emitted `TodoWrite` events; makes plan-then-execute decomposition visible in real time.
- **Chapter Markers** -- Session-level dividers emitted when work shifts phase (exploration → implementation → verification), rendered as a floating ToC.

### Context Economy (focus_012)

Three opt-in surfaces that shrink prompt budget through the pipeline:

1. **Deferred Skill Schemas** -- [SkillRegistry](src/skills/registry.py) advertises skills by name only; full tool schemas are fetched on demand via a ToolSearch-style lookup. Keeps resident system prompts compact.
2. **Semantic Compaction** -- SimpleMemory maintains a rolling conversational summary that supplants verbatim history beyond configured thresholds (focus_012 inc.2). Automatic triggers landed in focus_015 inc.5.
3. **Isolated Researcher Subagent** -- ResearcherAgent runs in its own context window so deep research does not bloat the parent Planner/Architect state.

### Control & Safety (focus_013 + focus_017)

Operator guardrails stacked lightest-to-heaviest:

1. **Pipeline Hooks Dispatcher** -- Lifecycle hooks (before/after agent events); no-op by default, registerable via `settings.json`.
2. **Knowledge-YAML Validator** -- Architect runs a read-only schema/lint pass over `config/knowledge/*.yaml` before load, surfacing issues instead of crashing mid-pipeline.
3. **Plan-Approval Gate** -- Pauses the pipeline after Planner for human review when enabled; resumes on approval event.
4. **Per-Skill Permission Matrix** -- [permissions.py](src/skills/permissions.py) resolves ALLOW / ASK / DENY per skill method (file, github, email, editing). ASK drives the interactive permissions UI round-trip (focus_017), and decisions persist to disk (focus_015 inc.6) so returning users see "always-allow" cache hits.

### User Surfaces (focus_014 + focus_015)

- **Slash Commands** -- Curated skills invoked by name without a full Planner→Coder pipeline. Registered commands: `/research`, `/email`, `/arc-solve` (see [src/api/commands.py](src/api/commands.py)).
- **Spawn-Task Chips** -- Analyst auto-proposes out-of-scope work as clickable chips (focus_015 inc.3). One click spawns an isolated worktree session; the current turn continues uninterrupted. Chips auto-transition to completed state when their backing task finishes (focus_015 inc.4).

### Editing Primitives (focus_016)

[EditingSkill](src/skills/editing_skill.py) gives CoderAgent structured code-editing tool calls — `Read`, `Edit`, `Grep`, `Glob` — alongside the existing full-file and diff-splice paths. Unlocks surgical multi-file edits that previously required whole-file regeneration. CoderAgent auto-selects tool mode when the task touches known files and the target LLM supports tool calling; falls back to diff-splice for small models on single-file tasks. `file_edit` events stream to the PipelineLog.

The diff-based splice engine remains the canonical path for small-model multi-step coding; EditingSkill is additive.

### Token Accounting (focus_019 + focus_024)

[LLMProvider](src/runtime/llm_provider.py) responses are inspected for prompt/completion/total token counts and accumulated into the long-standing `llm_stats.total_tokens` counter. The StatusLine renders live token usage plus a budget-fill bar computed against known per-provider context windows — the Claude-Code-style "context 12% / 180k" surface. Read-only observability; provider selection and routing are never gated on accumulated usage.

focus_024 inc.1 wired `accumulate_token_usage` at every agent LLM chokepoint Foci ships today — Planner, Architect, Coder, Tester, Researcher, Analyst, and `loki_planner` — so the meter reflects fleet-wide usage, not just the conversational layer.

## Post-Parity Follow-ups (focus_020..024)

Five focuses that shore up the surfaces landed by focus_010..019:

### Structured Errors (focus_020)

Agent failures now surface as a typed `AgentError` with a small vocabulary of kinds: `llm_timeout`, `tool_error`, `validation`, `permission_denied`, `resource_exhausted`, `internal`. Carried via a dedicated `agent_error` PipelineEvent and a `structured_errors` field on `AgentSignal`. Downstream consumers (Loki, planner, reflection engine) branch on `kind` instead of pattern-matching on message strings. The classifier lives in [src/types/agent_error.py](src/types/agent_error.py).

### Remote Triggers (focus_021)

External systems can spawn a session and submit a prompt without a human at the keyboard:

- `POST /api/triggers/inbound` — accepts a payload with optional HMAC signature verification; spawns a fresh session.
- `GET /api/triggers` — recent trigger list for audit.
- IMAP poller — background task that converts new inbox messages into trigger events when credentials are configured.

A Dash surface shows recent triggers. Every trigger spawns a fresh session — a trigger never mutates an existing interactive session.

### Agents as Markdown (focus_022 + focus_024 inc.2)

The lowest-floor surface for authoring new agent roles: a `.md` file in `config/agents/` with YAML frontmatter (`name`, `role`, `model hint`, `skills` allowlist, `description`) followed by a prose system prompt. The loader parses it into a `MarkdownAgent` that conforms to the minimum agent protocol (`invoke`, `name`, `description`). `PARuntime.__init__` auto-registers any `config/agents/*.md` at boot (focus_024 inc.2). Mirrors Claude Code's subagent markdown specs.

### Tool-Use Streaming (focus_023 + focus_024 inc.3)

A new `partial_message` PipelineEvent carries `{seq, delta, done, stream_id}`; the PipelineLog appends deltas into a live message bubble keyed by stream_id and coalesces high-frequency deltas for smooth rendering. Streaming is opt-in per call via a `runtime_wrapper` helper; non-opting call sites keep emitting atomic `agent_message` events unchanged. `loki_planner.plan` opts into `llm.stream()` when the provider supports it (focus_024 inc.3). Every stream terminates with a final `agent_message` carrying the coalesced text, so clients that ignore partials still see the complete output.

## Focus Catalog

There are 24 focus blueprints in [config/meta/](config/meta/):

| # | Codename | Role |
|---|----------|------|
| 001 | foci_master_blueprint | Canonical spec enabling any compliant agent to bootstrap Foci |
| 002 | architect_specialist | Architect agent — specification intelligence + decomposition |
| 003 | yaml_parser_validator | Schema validation + linting for focus/knowledge YAML |
| 004 | persistence_layer | Hybrid persistence + SessionStore + VectorMemory recovery |
| 005 | execution_runtime | Sandboxed REPL + tool registry + FastAPI SSE backend |
| 006 | comms_layer | chatroom_send + SSE streaming + SignalBus pub/sub |
| 007 | lifecycle_manager | Focus lifecycle states and priority arbitration |
| 008 | testing_harness | Unit/integration/E2E testing + knowledge-driven test patterns |
| 009 | reflection_and_observability | Cross-session pattern detection + Analyst agent |
| 010 | claude_code_parity | Umbrella for Claude-Code abstractions |
| 011 | observability_surfaces | StatusLine + TodoTracker + chapter markers |
| 012 | context_economy | Deferred skill schemas + semantic compaction + isolated researcher |
| 013 | control_and_safety | Hooks + knowledge validator + plan gate + permission matrix |
| 014 | user_surfaces | Slash commands + spawn-task chips |
| 015 | parity_consolidation | Wires 010 flags/triggers end-to-end without hand-editing |
| 016 | editing_primitives | EditingSkill (Read/Edit/Grep/Glob) + tool-mode CoderAgent |
| 017 | interactive_permissions | PermissionRequest queue + ASK UI round-trip + persisted decisions |
| 018 | conversation_baseline | Chat-first level-1 via loki_planner.plan |
| 019 | token_accounting | Live token extraction + budget meter in StatusLine |
| 020 | structured_errors | Typed AgentError with kind vocabulary on agent_error events |
| 021 | remote_triggers | POST /api/triggers/inbound + optional IMAP poller |
| 022 | agents_as_markdown | MarkdownAgent loader (config/agents/*.md with frontmatter) |
| 023 | tool_use_streaming | partial_message events with live token coalescing |
| 024 | deferred_followups | Fleet-wide token accounting + markdown boot + streaming opt-in |
| 025 | writer_agent | Writer markdown agent + planner prose-routing override + two-turn dispatch |
| 026 | voice_pipeline | voices/ layout + VoiceRegistry + ensemble + tuning-fork plagiarism + drift detection |
| 027 | loki_site_design_pipeline | DESIGN.md context injection for loki-site/* + news template/article split |

See [docs/project.yaml](docs/project.yaml) `focus_catalog` for one-line summaries.

## Training Outsourcing (src/training/)

Foundation for offloading LearnerAgent training to external compute without embedding provider-specific glue in the core pipeline:

- `cache.py` -- Content-addressed artifact cache
- `consumption.py` -- Run accounting
- `router.py` -- Provider selection skeleton
- `providers/` -- LocalProvider live; Lightning, Kaggle, and GitHubActions providers wired (GitHubActions is live; Lightning/Kaggle pending credentials). Colab and Modal were explicitly rejected during scoping.

The `setup-corpus` CLI primes the cache. LearnerAgent never talks to a provider SDK directly — it goes through `router.py`.

## ARC Solver

The ARC solver runs three layered pathways, each used when its preconditions hold:

1. **Object-level rule executors** -- Hand-coded primitives that solve whole puzzle families at zero LLM iterations.
2. **Composition search** -- Depth-1 → depth-2 → depth-3 (`F → F → D`) search over the DSL primitive library, gated by per-puzzle reachability so depth-3 runs only when shallower depths fail.
3. **LLM-in-the-loop DSL synthesis** -- The iterative solver writes candidate DSL programs and verifies them against all training pairs via the inline ```test protocol before committing.

### DSL Primitives

The DSL ([src/transformers/dsl.py](src/transformers/dsl.py)) currently exposes (non-exhaustive):

- `split_merge` -- Split-and-recombine patterns; supports marker-line dividers (non-halving)
- `periodic_fill` -- Periodic pattern completion
- `keep` / `crop_to_largest_component` -- Component selection (now with `which: "largest" | "smallest"` and deterministic tie-break)
- `ray_fill` / `seed_ray_fill` -- Project a cell's color along directions until boundary or stop-cell
- `shape_match_recolor` -- Recolor background-color components whose normalized shape matches a template
- `components_serialize` / `seed_recolor` -- Collapse a 1D line of components to a vector; recolor by seed match
- `components_frequency_rank` -- Order components by colour frequency
- `crop_to_marker_adjacent` -- Crop to the component adjacent to a marker

### Inline TEST Protocol

The iterative LLM solver emits a fenced ```test block carrying a candidate DSL program; `run_program_on_examples` executes it against all training pairs and returns a structured pass/fail report (shape mismatch, cell diffs, actual grid, errors). The wrapper feeds the report back into a follow-up turn so the LLM can debug before committing. TEST is force-fired when a known DSL op is in reach for the puzzle, and a local-model cap prevents small models from churning when remote tier would solve it cheaply. Budget-capped with a forced-commit fallback.

### FallbackLLM + Provider Health

[FallbackLLM](src/runtime/llm_provider.py) wraps the existing provider pool with rate-limit header capture: on a 429, the wrapper records reset time, remaining quota, and provider identity into a `last_info` slot consumers can inspect. An hourly [DeepSeek quota watcher](scripts/watch_deepseek_quota.py) cron job logs available headroom so out-of-budget runs fail loudly instead of silently degrading.

### Reproducibility + Remote Compute

`solve_arc_iterative(..., eval_mode=True)` pins all stochastic seeds for deterministic benchmark re-runs. The [.github/workflows/train-remote.yml](.github/workflows/train-remote.yml) workflow dispatches both ARC solves and Learner training to GitHub Actions runners; GitHubActionsProvider in `src/training/providers/` is the live router target. The `dsl_program_to_concept_tokens` helper + `bootstrap-symbolic` CLI generate training tokens from solved DSL programs for the neural pathway.

## LearnerAgent + LearnerExtender

The LearnerAgent has two pathways: **symbolic** (YAML rule extraction with auto-apply on feature branches) and **neural** (ConceptSeq2Seq transformer training).

**Encoder choice** (`Seq2SeqConfig.encoder_type`):
- `row` (default) -- Row-projection encoder; faster, fewer params, wins at equal compute on the current 480-example bootstrap corpus.
- `cell2d` (opt-in) -- Per-cell tokenizer with 2D sinusoidal positional encoding; attention runs over actual spatial relationships. Prerequisite for the N-D generalisation roadmap. Parked at parity (matched row at 78× slower); revisit on object-level primitives or 5K+ corpus.

**LearnerExtender** ([src/agents/learner_extender.py](src/agents/learner_extender.py)) is the auto-improvement track that proposes new DSL primitives from observed gaps:

| Iteration | Capability |
|-----------|------------|
| 1 | Primitive proposer — emits candidate DSL ops from gap-mined examples |
| 1.5 | Retry-with-feedback loop — failed proposals get the test report and re-attempt |
| 2 | Auto-apply validated proposals to `dsl.py` and commit on a feature branch |
| 2.5 | Auto-generate Phase-0 detectors and register them in composition search |

[scripts/mine_gaps.py](scripts/mine_gaps.py) runs deterministic primitive-gap categorisation against the corpus, producing the worklist the extender feeds on. State snapshot/restore lets a long extender run resume after interruption without losing progress.

## Focus Protocol

A Focus is a versioned goal with:
- `focus_prompt` -- Instructions for agents
- `success_prompt` -- Criteria for judging completion
- `dependencies` -- Other Focus IDs that must succeed first
- `tags` -- For discovery and filtering

Focuses are immutable once published. Updates create new versions in the lineage.

## Configuration

- `config/config.yaml` -- Primary inference engine and model
- `config/model_priority.yaml` -- Model priority lists per provider
- `config/model_selector.yaml` -- Task complexity → model tier mapping
- `config/meta/focus_*.yaml` -- Focus specifications (001-027); focus_001..009 baseline, focus_010..019 Claude-Code parity, focus_020..024 post-parity follow-ups, focus_025..027 voiced-prose track (Writer + voice pipeline + loki-site design pipeline)
- `config/knowledge/*.yaml` -- Domain rules and build steps

See `docs/project.yaml` for the complete protocol definition.
