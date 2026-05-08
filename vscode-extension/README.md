# Loki VS Code Extension

Minimum-viable VS Code client for Loki (Phase 6 of the Loki capability roadmap).

Mirrors the precedent of `chrome-extension/` but uses HTTP + SSE against the
running Loki server instead of native messaging.

## Capabilities

- Connect to a running Foci server (default `http://localhost:8080`).
- Sidebar (Activity Bar) chat webview that submits prompts via
  `POST /api/tasks` and streams replies from
  `GET /api/tasks/{task_id}/events` (SSE).
- **Session continuity** — first prompt creates a session via
  `POST /api/sessions`; subsequent prompts pin to it.
- **Resume an existing session** (`Loki: Resume Session…` or the history
  icon in the sidebar header) — picks from `GET /api/sessions`. Adopts
  the id so follow-ups continue the conversation server-side. Persisted
  events are not replayed locally (their schema is web-UI-defined); a
  banner shows the prior-event count instead.
- **Send Selection** (`Loki: Send Selection`, `Cmd/Ctrl+Alt+L`, or the
  editor context menu) — wraps the editor selection in a fenced block
  with file path + line range as context.
- **Files written by Loki** — `output_written` pipeline events render
  as distinct file rows inline in the chat. Coder/tester writes
  (`<task_slug>/v<version>/<filename>`) are clickable: opens the file
  in VS Code if a workspace folder contains a matching `out/<path>`,
  otherwise falls back to `GET /api/output/<path>` in the OS browser.
  Researcher/architect inline YAML artifacts render non-clickable.
- **SSE auto-reconnect** — if the stream drops mid-task the client
  reopens with `?cursor=N` so no events are dropped. Up to 5 retries
  with exponential backoff (250ms → 4s); status bar shows the attempt.
  4xx responses (404 task gone, 401 unauthorized) short-circuit
  instead of burning the retry budget.
- Status bar item indicating idle / submitting / streaming / error;
  click to focus the chat.

Out of scope (later increments): API-key auth, inline diff application
for output_written events (currently opens the written file as-is),
vsce publish flow.

## Develop

```bash
cd vscode-extension
npm install
npm run build
```

Then in VS Code: open the `vscode-extension/` folder, hit **F5** to launch
the Extension Development Host. Click the Loki icon in the Activity Bar of
the new window. Make sure a Loki server is running on the configured URL.

## Configuration

- `loki.serverUrl` — base URL of the Loki server. Default `http://localhost:8080`.

## API endpoints used

- `POST /api/tasks` (body: `{ prompt, session_id? }` → `{ task_id }`)
- `GET  /api/tasks/{task_id}/events` (SSE; `data: {event_type, agent, content, timestamp, metadata}`)
