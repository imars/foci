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
  YAML-driven agents + centralised skills (10 skills including Email, MCP, Browser, WebSearch)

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
  Analyst agent, DbSkill logs, vector snapshots, memory inspector, versioned output folders, agent status API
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
| Meta (Foci) | `src/agents/meta/` | 2.0.0 | Self-improvement cycle with feedback accumulation (max 5 cycles) |

Most agents load configuration from a companion `.yaml` file (no hard-coded prompts). Executor and Meta agents are configured programmatically.

## Pipeline Flow

```
User prompt → Planner → Researcher → Architect → Coder → Tester → Output
                 ↑                                   |         |
                 |                    (model escalation)       |
                 └──────────── (retry on failure) ─────────────┘
```

The Planner decides which agents are needed and routes accordingly. Loop-breakers prevent infinite cycles. On step advance, tester validates first before invoking coder. Coder skips execution when pipeline already succeeded.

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

The `LLMProvider` in `src/runtime/llm_provider.py` supports 7 free/low-cost cloud providers: OpenRouter, Cerebras, Mistral, Google, NVIDIA, DeepInfra, and Cloudflare. On each request, multiple providers are raced in parallel (configurable race count, default 3). The first successful response wins and remaining futures are cancelled. On failure, the system falls back sequentially through remaining providers before reaching MockLLM.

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
| 1 | Suggestive | Run pipeline and report results |
| 2 | Active | Auto-execute builds (requires long-press to enable, danger glow) |
| 3 | Root | Autonomous analysis + intervention via Analyst agent |

Level 2 requires a deliberate long-press gesture to prevent accidental activation. Level 3 enables the Analyst agent for continuous health monitoring and autonomous system intervention.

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
- `config/meta/focus_*.yaml` -- Focus specifications (001-009)
- `config/knowledge/*.yaml` -- Domain rules and build steps

See `docs/project.yaml` for the complete protocol definition.
