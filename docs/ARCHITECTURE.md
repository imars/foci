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

Knowledge & Decomposition
  Domain rules + build steps (config/knowledge/*.yaml) with splice engine (knowledge.py)

Observability
  DbSkill logs, vector snapshots, memory inspector, versioned output folders, agent status API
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
| Assistant | `src/agents/assistant/` | 0.2.3 | User-facing frontend (CLI + Gradio); level-1 proposes plans decisively |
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

All I/O is centralised through three skills:

- **FileSkill** (`src/skills/file_skill.py`) -- atomic file writes, JSON helpers, directory listing
- **GitSkill** (`src/skills/git_skill.py`) -- commits, branches, focus branch creation
- **DbSkill** (`src/skills/db_skill.py`) -- SQLite facts, vector snapshots, research logging

## Hybrid LLM Routing

Remote models (Groq, Anthropic, OpenRouter) handle personality and reasoning with a safe read-only tool subset. Local Ollama handles tool execution, memory operations, and summaries. The `HybridLLMRouter` LangGraph node manages selection.

Fallback chain: Remote → Local → MockLLM (guaranteed output under rate limits).

## Hybrid Persistence

Three-tier stack:

1. **SimpleMemory** -- Fast JSON KV store + message history + auto-prune
2. **VectorMemory** -- ChromaDB with Ollama embeddings for semantic recall; auto-recovers from corrupt databases
3. **DbSkill** -- SQLite with structured facts, gated vector snapshots, confidence thresholds

## Versioned Output

Every pipeline run produces artifacts in `out/<task-slug>/v<N>/`. LLM-generated slugs name the task directory. Each iteration creates a new version folder. No output is ever overwritten.

## Frontend

- **Svelte 5 + Tailwind** -- Real-time pipeline log, detail slider (4-level filtering), OutputPreview with version navigation
- **FastAPI SSE** -- Server-sent events for streaming pipeline events to the UI, agent status endpoint
- **Gradio** -- Alternative web UI for the assistant

## Testing

Two integration test suites validate the decomposition approach:

- `tests/test_decomposition_hypothesis.py` -- Proves small LLMs succeed on decomposed tasks but fail on monolithic prompts
- `tests/test_rubik_decomposition.py` -- 12-step Rubik's cube with diff-based and cloud model approaches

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
