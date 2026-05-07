# Loki VS Code Extension

Minimum-viable VS Code client for Loki (Phase 6 of the Loki capability roadmap).

Mirrors the precedent of `chrome-extension/` but uses HTTP + SSE against the
running Loki server instead of native messaging.

## Scope of this version

- Connect to a running Loki server (default `http://localhost:8080`).
- Send a prompt via `POST /api/tasks`.
- Stream the reply via `GET /api/tasks/{task_id}/events` (SSE).
- Render the streamed events in a sidebar (Activity Bar) webview.
- One command palette entry: `Loki: Send Prompt`.

Out of scope (later increments): API-key auth, multi-session selector, file
context injection, "send selection to Loki", inline edits, vsce publish.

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
