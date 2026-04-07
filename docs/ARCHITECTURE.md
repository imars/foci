# Foci Architecture

Foci (codename: Loki) is a multi-agent AI system that orchestrates focused swarms around versioned, success-measurable goals.

## System Layers

```
Human / Admin UI
  Loki front-end (Svelte 5 + Tailwind + Gradio) with DatabaseVisualiser, detail slider, pipeline log

Focus Registry & Storage
  Hybrid Persistence Hierarchy (SimpleMemory + VectorMemory ChromaDB + DbSkill SQLite)

Coordination
  LangGraph state machine (PARuntime) + conditional routing + HybridLLMRouter

Agent Runtime
  YAML-driven agents + centralised skills (FileSkill, GitSkill, DbSkill)

Specification Layer
  ArchitectAgent (researcher delegation + static fallbacks)

Knowledge
  Domain-specific rules (config/knowledge/*.yaml) loaded at runtime

Observability
  DbSkill logs, vector snapshots, memory inspector, versioned output folders
```

## Agents

| Agent | File | Version | Role |
|-------|------|---------|------|
| Planner | `src/agents/planner.py` | 0.3.0 | Routes tasks to specialist agents |
| Architect | `src/agents/architect.py` | 0.2.9 | Produces and decomposes focus specifications |
| Coder | `src/agents/coder.py` | 0.3.1 | Generates code with safety_net fallback |
| Researcher | `src/agents/researcher.py` | 0.3.0 | Multi-RAG research with Pydantic structured output |
| Tester | `src/agents/tester.py` | 0.2.0 | Validates HTML/Python, max 5 iterations |
| Executor | `src/agents/executor.py` | — | Executes sandboxed code |
| Assistant | `src/agents/assistant/` | 0.2.3 | User-facing frontend (CLI + Gradio) |
| Meta (Foci) | `src/agents/meta/` | — | Self-improvement orchestrator |

Each agent loads its configuration from a companion `.yaml` file. No hard-coded prompts.

## Pipeline Flow

```
User prompt → Planner → Researcher → Architect → Coder → Tester → Executor → Output
                 ↑                                              |
                 └──────────── (retry on failure) ──────────────┘
```

The Planner decides which agents are needed and routes accordingly. Loop-breakers prevent infinite cycles.

## Skills

All I/O is centralised through three skills:

- **FileSkill** (`src/skills/file_skill.py`) — atomic file writes, JSON helpers, directory listing
- **GitSkill** (`src/skills/git_skill.py`) — commits, branches, focus branch creation
- **DbSkill** (`src/skills/db_skill.py`) — SQLite facts, vector snapshots, research logging

## Hybrid LLM Routing

Remote models (Groq, Anthropic, OpenRouter) handle personality and reasoning with a safe read-only tool subset. Local Ollama handles tool execution, memory operations, and summaries. The `HybridLLMRouter` LangGraph node manages selection.

Fallback chain: Remote → Local → MockLLM (guaranteed output under rate limits).

## Hybrid Persistence

Three-tier stack:

1. **SimpleMemory** — Fast JSON KV store + message history + auto-prune
2. **VectorMemory** — ChromaDB with Ollama embeddings for semantic recall
3. **DbSkill** — SQLite with structured facts, gated vector snapshots, confidence thresholds

## Versioned Output

Every pipeline run produces artifacts in `out/<task-slug>/v<N>/`. LLM-generated slugs name the task directory. Each iteration creates a new version folder. No output is ever overwritten.

## Frontend

- **Svelte 5 + Tailwind** — Real-time pipeline log, detail slider (4-level filtering), OutputPreview with version navigation
- **FastAPI SSE** — Server-sent events for streaming pipeline events to the UI
- **Gradio** — Alternative web UI for the assistant

## Focus Protocol

A Focus is a versioned goal with:
- `focus_prompt` — Instructions for agents
- `success_prompt` — Criteria for judging completion
- `dependencies` — Other Focus IDs that must succeed first
- `tags` — For discovery and filtering

Focuses are immutable once published. Updates create new versions in the lineage.

## Configuration

- `config/config.yaml` — Primary inference engine and model
- `config/model_priority.yaml` — Model priority lists per provider
- `config/model_selector.yaml` — Task complexity → model tier mapping
- `config/meta/focus_*.yaml` — Focus specifications (001-009)
- `config/knowledge/*.yaml` — Domain-specific rules

See `project.yaml` for the complete protocol definition.
