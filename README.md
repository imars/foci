# Foci

**Personal AI that orchestrates focused swarms via Git.**

Foci enables groups of AI agents to form temporary, tightly scoped swarms that work against well-defined, versioned, success-measurable Focus goals -- reducing compute waste, drift, and open-ended looping -- while providing local agents with strong personal-assistant capabilities that can seamlessly escalate to coordinated swarm behavior.

## Features

- **Focus Protocol** -- Versioned, immutable goals with success criteria and dependency graphs
- **Multi-Agent Pipeline** -- Planner, Architect, Coder, Researcher, Tester, Executor, Analyst, Learner agents
- **Hybrid LLM Routing** -- Remote models for reasoning, local Ollama for tool execution
- **Parallel Provider Racing** -- 7 free/low-cost LLM providers raced in parallel with automatic fallback
- **Hybrid Persistence** -- SimpleMemory + ChromaDB + SQLite with smart gating
- **Svelte 5 Frontend** -- Real-time pipeline streaming via SSE, View/Dash panel toggle, multi-session management
- **YAML-Driven Bootstrap** -- Every agent loads config from companion YAML files
- **Versioned Output** -- Every iteration preserved in `out/<slug>/v<N>/`
- **Knowledge-Driven Decomposition** -- YAML build steps control task breakdown; 12-step Rubik's cube proven with 4B model
- **Diff-Based Generation** -- Core breakthrough: small models (1.7B-8B) complete tasks that previously required 70B+, by generating only changed snippets per step
- **Model Preference Threading** -- User picks model in Loki, preference persists through full pipeline
- **Cross-Session Reflection** -- Heuristic pattern detection across sessions with TTL-based insights
- **Proactivity Levels** -- Four levels (reactive, conversational, active, root); level 1 is chat-first via `loki_planner` and dispatches the full pipeline only when needed
- **Multi-Session Management** -- Concurrent isolated sessions with per-session activity indicators
- **Self-Improving** -- FociAgent v2.0 meta-focus cycle with feedback accumulation
- **MCP Integration** -- Model Context Protocol layer with 7+ external tool servers (search, docs, browser, git)
- **Email Integration** -- Provider-agnostic IMAP/SMTP via EmailSkill (loki@foqi.org, Resend)
- **Autonomous Learning** -- LearnerAgent discovers domain knowledge via symbolic (YAML) and neural (transformer) pathways
- **ARC Puzzle Solver** -- Swarm-coordinated solver with 20/20 batch test pass rate
- **Iterative Refinement** -- Multi-turn refinement within sessions for progressive improvement
- **Loki Identity** -- Soul files (Loki.yaml + önd.yaml) for persistent personality and identity
- **Provider Health** -- Automatic failover, weighted round-robin rotation, per-provider metrics
- **Claude Code Parity** -- Observability surfaces (StatusLine, TodoTracker, chapter markers), context economy (deferred skill schemas, semantic compaction, isolated researcher), control & safety (pipeline hooks, plan-approval gate, per-skill permission matrix with interactive ASK)
- **Editing Primitives** -- EditingSkill adds Read/Edit/Grep/Glob tool calls for surgical multi-file edits alongside the diff-splice path
- **Slash Commands & Spawn-Task Chips** -- Curated skills invoked by name (`/research`, `/email`, `/arc-solve`); Analyst auto-proposes out-of-scope work as clickable chips that spawn isolated worktree sessions
- **Token Accounting** -- Live prompt/completion/total token usage extracted from provider responses, rendered as a context budget meter in the StatusLine
- **Training Outsourcing** -- Pluggable training providers (Local, GitHub Actions live; Lightning/Kaggle stubs) via `src/training/` cache + consumption + router
- **ARC Rule Executors** -- Object-level executors (split_merge, periodic_fill, keep/crop_to_largest_component) solve puzzle families at zero LLM iterations
- **Structured Errors** -- Typed `AgentError` with kind vocabulary (`llm_timeout`, `tool_error`, `validation`, `permission_denied`, `resource_exhausted`, `internal`) on a dedicated `agent_error` PipelineEvent
- **Remote Triggers** -- `POST /api/triggers/inbound` with HMAC verification + optional IMAP poller so external systems can spawn sessions unattended
- **Agents as Markdown** -- Author new agent roles as `config/agents/*.md` files with YAML frontmatter; auto-registered at boot with no code round-trip
- **Tool-Use Streaming** -- `partial_message` PipelineEvents stream LLM tokens inline with live coalescing in the PipelineLog
- **Writer Agent** -- General-purpose prose agent (`config/agents/writer.md`) with universal rules + per-content-type register table; `loki_planner` routes prose-keyword prompts to Writer, never the code pipeline
- **Voice Pipeline** -- Multi-voice generation under `voices/<name>/` (identity files + STYLE.md + TUNING_FORKS.md + voice.yaml). Identity + style injected per draft; tuning forks embedded post-draft for plagiarism + drift detection. Single-candidate, n-candidate ensemble, and round-robin multi-voice modes. Ships TEMPLATE/ + loki/ + naturalist/
- **Loki-Site Design Pipeline** -- Hand-authored `loki-site/DESIGN.md` codifies design tokens / page shell / widget pattern / anti-patterns; CoderAgent injects DESIGN.md when target is inside `loki-site/` so self_modify runs reach hand-fix parity. `news.html` split into template + per-article markdown
- **Provider Fan-Out** -- 24+ providers raced in parallel: SambaNova, GitHub Models (24 access-verified), DeepSeek, Cohere, xAI Grok (grok-4, grok-4-fast-reasoning, grok-4-fast-non-reasoning), Groq, OpenRouter, HuggingFace. `provider_health` session-disables on permanent 402/403 errors; coder escalates to the remote tier before churning small local models

## Quick Start

```bash
pip install -r requirements.txt
cd ui && npm install && npm run build && cd ..

# Set API keys in .env
cp .env.example .env

# Run with Svelte UI
python src/main.py --mode api
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for detailed setup.

### Writer / Voices

Prose-keyword prompts route to the Writer agent automatically. To
draft against a specific voice from Python:

```python
from src.agents.writer_pipeline import WriterService, WriterRequest

result = WriterService.instance().draft(WriterRequest(
    task="Dispatch on the FCC ruling — 200 words",
    voice="loki", content_type="dispatch", n_candidates=3,
    target_file="loki-site/articles/2026-04-19-fcc.md",
))
```

Or from the CLI:

```bash
python -m src.agents.writer_pipeline \
  --voice loki --content-type op-ed \
  --task "draft a piece on small models beating large ones" \
  --target-file out/draft.md
```

See [docs/VOICES.md](docs/VOICES.md) for how voices are authored
and the tuning-fork / drift-detection contract.

## Modes

| Mode | Command | Description |
|------|---------|-------------|
| API | `--mode api` | Svelte UI + FastAPI backend (port 7860) |
| CLI | `--mode cli` | Terminal chat with Loki assistant |
| Web | `--mode web` | Gradio web interface |
| PA | `--mode pa` | Personal Assistant runtime (default) |
| Foci | `--mode foci` | Meta-focus self-improvement cycle |
| Research | `--mode research` | Standalone research agent |
| Inspect | `--mode inspect` | Memory and communications debug tool |

## Documentation

- [Quick Start](docs/QUICKSTART.md) -- Installation and first run
- [Architecture](docs/ARCHITECTURE.md) -- System design and agent pipeline
- [CLI Reference](docs/CLI.md) -- All modes, flags, and endpoints
- [Voices](docs/VOICES.md) -- Authoring voices for the Writer agent (focus_026)
- [Agents as Markdown](docs/AGENTS_AS_MARKDOWN.md) -- Defining agents as `.md` files (focus_022)
- [Protocol Definition](docs/project.yaml) -- Complete living protocol (v2.7.0), including the 27-focus catalog

## License

MIT
