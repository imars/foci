# Foci CLI Reference

## Usage

```bash
python src/main.py [--mode MODE] [OPTIONS]
```

## Modes

### `--mode pa` (default)

Personal Assistant runtime. Loads a focus manifest and runs the LangGraph-based agent pipeline.

```bash
python src/main.py
python src/main.py --mode pa
```

Uses `example_focus.yaml` or `examples/example_focus.yaml` as the default manifest.

### `--mode api`

Starts the FastAPI backend + Svelte UI server on port 7860.

```bash
python src/main.py --mode api
```

**Endpoints:**

*Tasks & Pipeline*
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/tasks` | Submit a pipeline task (body: `{"prompt": "..."}`) |
| GET | `/api/tasks/{id}/events` | SSE stream of pipeline events |
| POST | `/api/tasks/{id}/cancel` | Cancel a running task |
| POST | `/api/tasks/{id}/message` | Send iterative refinement message to Loki |
| GET | `/api/tasks/history` | Recent task history |
| GET | `/api/output/{path}` | Serve files from `out/` directory |

*Sessions*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/sessions` | List all sessions with metadata |
| POST | `/api/sessions` | Create new session |
| GET | `/api/sessions/{session_id}` | Get session details |
| PATCH | `/api/sessions/{session_id}` | Update session (title, etc.) |
| DELETE | `/api/sessions/{session_id}` | Delete session |
| POST | `/api/sessions/{session_id}/events` | Add event to session |

*Agents & Monitoring*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/agents/status` | Live agent status (busy/idle, task counts) |
| GET | `/api/agents/detail` | Detailed agent information |
| POST | `/api/analyst/run` | Run Analyst agent analysis |
| GET | `/api/signals` | Get recent signal bus events |
| GET | `/api/system/health` | System health status |

*Settings & Memory*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/settings/proactivity` | Get current Loki proactivity level |
| POST | `/api/settings/proactivity` | Set proactivity level (body: `{"level": 0-3}`) |
| GET | `/api/memory/stats` | Memory statistics (message count, LLM calls) |

*Slash Commands (focus_014)*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/commands` | List user-invokable commands (name + args schema) |
| POST | `/api/commands/{name}` | Invoke a curated skill command without booting the full pipeline |

*Interactive Permissions (focus_017)*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/tasks/{task_id}/permissions` | Pending permission-request queue for a task |
| POST | `/api/tasks/{task_id}/permissions/{request_id}/decide` | Decide a pending request (body: `{"decision": "allow"\|"deny", "remember": bool}`) |

*Remote Triggers (focus_021)*
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/triggers/inbound` | Spawn a session + submit a task from an external system (optional HMAC signature header) |
| GET | `/api/triggers` | Recent inbound trigger list for audit |

*Spawn-Task Chips (focus_014 + focus_015)*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/sessions/{session_id}/chips` | List Analyst-proposed spawn chips for a session |
| POST | `/api/sessions/{session_id}/chips` | Create a chip |
| POST | `/api/sessions/{session_id}/chips/{chip_id}/accept` | Spawn an isolated worktree session from the chip |
| POST | `/api/sessions/{session_id}/chips/{chip_id}/dismiss` | Dismiss the chip |

*UI*
| Method | Path | Description |
|--------|------|-------------|
| GET | `/dashboard` | Dashboard page |
| GET | `/` | Serve Svelte UI (from `ui/dist/`), or build instructions if not built |

### `--mode cli`

Interactive terminal chat with the Loki assistant.

```bash
python src/main.py --mode cli
```

### `--mode web`

Gradio web UI for the assistant.

```bash
python src/main.py --mode web
```

### `--mode foci`

Meta-focus self-improvement cycle (FociAgent v2.0). Loads `config/meta/focus_001.yaml` and runs the FociAgent.

```bash
python src/main.py --mode foci
```

### `--mode research`

Standalone ResearcherAgent for topic research.

```bash
python src/main.py --mode research --topic "quantum computing applications"
python src/main.py --mode research --topic "REST API design" --debug
```

**Options:**
- `--topic TEXT` — Research topic (default: "creating multiplayer 3d air sims")
- `--debug` — Enable debug mode (dumps raw Pydantic object + sidecar YAML)

Reports are saved to `out/research_reports/`.

### `--mode inspect`

Memory and communications inspector. Displays SimpleMemory messages, vector/DB data, and research reports.

```bash
python src/main.py --mode inspect
python src/main.py --mode inspect --limit 50
python src/main.py --mode inspect --search "architect"
python src/main.py --mode inspect --clean
```

**Options:**
- `--limit N` — Max items to display (default: 30)
- `--search TERM` — Filter results by keyword
- `--clean` — Auto-prune duplicate messages from SimpleMemory

## Writer + Voices (focus_025 + focus_026)

The Writer agent is **not** a slash command — `loki_planner` routes
prose-keyword prompts (`write`, `draft`, `article`, `dispatch`,
`op-ed`, `blurb`, `README`) to it automatically with a priority
override that bypasses the code pipeline. Don't look for `/write`
— just write your prompt naturally.

To draft against a specific voice from the standalone CLI:

```bash
python -m src.agents.writer_pipeline \
  --voice loki --content-type op-ed \
  --task "draft a piece on small models beating large ones" \
  --target-file out/draft.md
```

**Options:**
- `--voice NAME` — Directory name under `voices/` (e.g. `loki`, `naturalist`). `python -c "from src.voices import VoiceRegistry; print(VoiceRegistry.list_available())"` lists all.
- `--content-type TYPE` — One of `op-ed`, `dispatch`, `editorial`, `showcase`, `readme`, `email`, `commit-message`, `note`. Drives the register table in [config/agents/writer.md](../config/agents/writer.md).
- `--task TEXT` — The brief.
- `--target-file PATH` — Write final prose here (via `FileSkill`, subject to the permission matrix).
- `--n-candidates N` — Generate N drafts and rerank against tuning forks (default 1).

See [docs/VOICES.md](VOICES.md) for the voice authoring contract
and how identity / style / tuning forks are used at runtime.

## Additional Flags

### `--test-architect`

Run a quick ArchitectAgent test with the "upscale" command. Only applies in PA mode.

```bash
python src/main.py --test-architect
```

Output is saved to `out/architect_test/`.

### `--port PORT`

Override the default server port (default: 7860). Applies to `--mode api`.

### `--no-rebuild`

Skip automatic UI rebuild on server start.

## Environment Variables

Set in `.env` or export directly:

- `ANTHROPIC_API_KEY` — Anthropic Claude API key
- `GROQ_API_KEY` — Groq API key (for hybrid routing)
- `OPENROUTER_API_KEY` — OpenRouter API key (optional)
- `CEREBRAS_API_KEY` — Cerebras API key (optional)
- `GOOGLE_API_KEY` — Google/Gemini API key (optional)
- `MISTRAL_API_KEY` — Mistral API key (optional)
- `NVIDIA_API_KEY` — NVIDIA API key (optional)
- `DEEPINFRA_API_KEY` — DeepInfra API key (optional)
- `CLOUDFLARE_API_KEY` / `CLOUDFLARE_ACCOUNT_ID` — Cloudflare Workers AI (optional)
- `HF_TOKEN` — HuggingFace token (optional)
- `SAMBANOVA_API_KEY` — SambaNova (optional, v2.7.0)
- `GITHUB_MODELS_TOKEN` — GitHub Models PAT, `models:read` scope (optional, v2.7.0)
- `DEEPSEEK_API_KEY` — DeepSeek V3 / R1 (optional, v2.7.0)
- `COHERE_API_KEY` — Cohere Command R+ (optional, v2.7.0)
- `XAI_API_KEY` — xAI Grok 4 / Grok 4 Fast (optional, v2.7.0)
- `RESEND_API_KEY` — Resend API key (for EmailSkill sending via loki@foqi.org)
- `FOCI_TRIGGER_SECRET` — HMAC secret for `/api/triggers/inbound` (focus_021); required if you expose the trigger endpoint to the public internet
- `FOCI_LIVE_TESTS` — Set to `1` to enable `@pytest.mark.live` tests that hit real providers (default: skip)

See [.env.example](../.env.example) for placeholder formats and signup links for each provider.

## Tests

```bash
# Decomposition hypothesis — proves small LLMs succeed on decomposed tasks
pytest tests/test_decomposition_hypothesis.py -v

# Rubik's cube decomposition — 12-step diff-based and cloud approaches
pytest tests/test_rubik_decomposition.py -v

# Loki reflection scenarios — 26 unit + 2 live integration tests
pytest tests/test_loki_reflection_scenarios.py -v

# Concurrent sessions — simultaneous tasks and SSE streaming
pytest tests/test_concurrent_sessions.py -v

# ARC transformer training and batch testing (20/20)
pytest tests/test_arc_transformers.py -v

# EmailSkill send/receive tests
pytest tests/test_email_skill.py -v

# LearnerAgent knowledge discovery
pytest tests/test_learner.py -v

# All unit tests (excludes live LLM tests)
pytest tests/ -v -m "not live"
```

## Output Structure

```
out/
  <task-slug>/
    v1/
      index.html (or other artifacts)
    v2/
      index.html
    ...
  research_reports/
    <timestamp>_<hash>_<topic>.yaml
  architect_test/
    <focus_name>_<timestamp>.yaml
```

Each pipeline iteration creates a new version folder. No outputs are ever overwritten.
