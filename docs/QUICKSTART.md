# Foci Quick Start Guide

## Prerequisites

- Python 3.12+
- Node.js 18+ (for Svelte UI)
- Git

## Installation

```bash
# Clone the repository
git clone https://github.com/imars/foci.git
cd foci

# Install Python dependencies (use shared venv)
pip install -r requirements.txt

# Install UI dependencies
cd ui && npm install && cd ..
```

## Configuration

1. Copy and edit the environment file:
```bash
cp .env.example .env
```

2. Set your API keys in `.env`:
- `ANTHROPIC_API_KEY` — for Claude models (primary)
- `GROQ_API_KEY` — for Groq models (hybrid routing)
- Additional free providers (optional): `OPENROUTER_API_KEY`, `CEREBRAS_API_KEY`, `MISTRAL_API_KEY`, `GOOGLE_API_KEY`, `NVIDIA_API_KEY`, `DEEPINFRA_API_KEY`
- `RESEND_API_KEY` — for EmailSkill (loki@foqi.org sending)
- Ollama should be running locally for tool execution

3. Review `config/config.yaml` for default model settings and `config/model_priority.yaml` for provider racing configuration.

4. (Optional) Review `config/mcp_servers.yaml` for MCP tool server connections (DuckDuckGo, Context7, Playwright, etc.).

## Running Foci

### API Mode (Svelte UI + FastAPI backend) — Recommended

```bash
python src/main.py --mode api
```

Opens at `http://localhost:7860`. The Svelte frontend streams pipeline events in real-time via SSE.

### CLI Assistant Mode

```bash
python src/main.py --mode cli
```

Interactive terminal chat with the Loki assistant.

### Web Assistant Mode (Gradio)

```bash
python src/main.py --mode web
```

Launches a Gradio web interface for the assistant.

### PA Runtime (Default)

```bash
python src/main.py
```

Runs the Personal Assistant runtime with the default focus manifest.

### Meta-Focus Self-Improvement

```bash
python src/main.py --mode foci
```

Runs the meta-focus self-improvement cycle using `config/meta/focus_001.yaml`.

### Standalone Research

```bash
python src/main.py --mode research --topic "your research topic"
```

### Memory Inspector

```bash
python src/main.py --mode inspect --limit 50 --search "keyword"
python src/main.py --mode inspect --clean  # Auto-prune duplicate messages
```

## Development (UI)

```bash
cd ui
npm run dev    # Vite dev server at http://localhost:5173
npm run build  # Production build to ui/dist/
```

The Vite dev server proxies API requests to the FastAPI backend on port 7860.

## Next Steps

- See [ARCHITECTURE.md](ARCHITECTURE.md) for system design
- See [CLI.md](CLI.md) for full command reference
- Edit `config/config.yaml` and `config/model_priority.yaml` to customize model selection
- Add domain knowledge rules in `config/knowledge/`
