# Foci

**Personal AI that orchestrates focused swarms via Git.**

Foci enables groups of AI agents to form temporary, tightly scoped swarms that work against well-defined, versioned, success-measurable Focus goals -- reducing compute waste, drift, and open-ended looping -- while providing local agents with strong personal-assistant capabilities that can seamlessly escalate to coordinated swarm behavior.

## Features

- **Focus Protocol** -- Versioned, immutable goals with success criteria and dependency graphs
- **Multi-Agent Pipeline** -- Planner, Architect, Coder, Researcher, Tester, Executor, Analyst agents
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
- **Proactivity Levels** -- Four levels (reactive, suggestive, active, root) with Analyst-driven autonomous monitoring
- **Multi-Session Management** -- Concurrent isolated sessions with per-session activity indicators
- **Self-Improving** -- FociAgent v2.0 meta-focus cycle with feedback accumulation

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
- [Protocol Definition](docs/project.yaml) -- Complete living protocol (v2.3.0)

## License

MIT
