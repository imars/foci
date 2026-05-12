import * as vscode from "vscode";
import { randomBytes } from "crypto";
import * as path from "path";
import { FociClient, PipelineEvent } from "./fociClient";

/**
 * Extensions we'll try to render in a text editor tab. Anything else
 * (binary formats, archives, media) routes through env.openExternal so
 * the OS handler picks the right viewer.
 */
const TEXT_EXTENSIONS = new Set([
  ".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx", ".json", ".jsonl",
  ".yaml", ".yml", ".toml", ".md", ".markdown", ".txt", ".csv", ".tsv",
  ".py", ".rb", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp",
  ".sh", ".bash", ".zsh", ".env", ".ini", ".cfg", ".conf", ".log",
  ".xml", ".svg", ".vue", ".sql",
]);

export function activate(context: vscode.ExtensionContext) {
  const client = new FociClient(getServerUrl());
  const status = new StatusBar();
  const provider = new LokiChatViewProvider(context.extensionUri, client, status);

  context.subscriptions.push(
    status,
    vscode.window.registerWebviewViewProvider(LokiChatViewProvider.viewType, provider)
  );

  context.subscriptions.push(
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("loki.serverUrl")) {
        client.setBaseUrl(getServerUrl());
        provider.postStatus(`Server URL → ${getServerUrl()}`);
      }
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("loki.focusChat", async () => {
      await vscode.commands.executeCommand("loki.chat.focus");
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("loki.sendPrompt", async () => {
      const prompt = await vscode.window.showInputBox({
        prompt: "Send a prompt to Loki",
        placeHolder: "What should Loki do?",
      });
      if (!prompt) return;
      await vscode.commands.executeCommand("loki.chat.focus");
      provider.runPrompt(prompt);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("loki.sendSelection", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor) {
        vscode.window.showWarningMessage("Loki: no active editor.");
        return;
      }
      const selection = editor.selection;
      if (selection.isEmpty) {
        // Don't silently ship the entire buffer (could contain secrets);
        // require explicit opt-in for whole-file sends.
        const fileName = vscode.workspace.asRelativePath(editor.document.uri);
        const lineCount = editor.document.lineCount;
        const choice = await vscode.window.showWarningMessage(
          `No selection — send the entire file (${fileName}, ${lineCount} lines)?`,
          { modal: true },
          "Send whole file"
        );
        if (choice !== "Send whole file") return;
      }
      const text = selection.isEmpty
        ? editor.document.getText()
        : editor.document.getText(selection);
      if (!text.trim()) {
        vscode.window.showWarningMessage("Loki: nothing to send.");
        return;
      }
      const ask = await vscode.window.showInputBox({
        prompt: "What should Loki do with this code?",
        placeHolder: "e.g. explain this, find bugs, refactor…",
      });
      if (ask === undefined) return; // user dismissed
      await vscode.commands.executeCommand("loki.chat.focus");
      provider.runPrompt(buildSelectionPrompt(editor, selection, text, ask));
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("loki.newSession", () => {
      provider.resetSession();
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("loki.pickSession", async () => {
      try {
        const sessions = await client.listSessions();
        if (sessions.length === 0) {
          vscode.window.showInformationMessage("No existing Loki sessions.");
          return;
        }
        const items: (vscode.QuickPickItem & { id: string })[] = sessions.map(
          (s) => ({
            id: s.id,
            label: s.title || `Session #${s.index}`,
            description: s.id.slice(0, 8),
            detail: `updated ${formatRelative(s.updated_at)}${
              s.pinned ? " · pinned" : ""
            }`,
          })
        );
        const pick = await vscode.window.showQuickPick(items, {
          placeHolder: "Resume an existing Loki session",
          matchOnDescription: true,
          matchOnDetail: true,
        });
        if (!pick) return;
        await vscode.commands.executeCommand("loki.chat.focus");
        await provider.adoptSession(pick.id);
      } catch (err) {
        vscode.window.showErrorMessage(
          `Loki: failed to list sessions — ${(err as Error).message}`
        );
      }
    })
  );
}

function formatRelative(epochSeconds: number): string {
  const ms = Date.now() - epochSeconds * 1000;
  if (ms < 60_000) return "just now";
  const m = Math.floor(ms / 60_000);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  return `${d}d ago`;
}

export function deactivate() {}

function getServerUrl(): string {
  return (
    vscode.workspace.getConfiguration("loki").get<string>("serverUrl") ||
    "http://localhost:8080"
  ).replace(/\/$/, "");
}

/**
 * Reject anything that isn't a clean relative descent. Returns the
 * cleaned segment list on success, or null if the input is unsafe.
 *
 * Defended against:
 *   - `..` segments (literal AND percent-encoded variants).
 *   - Absolute paths (leading `/` or Windows drive letters).
 *   - Backslash separators.
 *   - Empty segments / double slashes.
 *   - Null bytes.
 *
 * The server's /api/output handler also enforces its own traversal
 * guard, but we shouldn't be asking it to fs.stat anything we
 * already know is suspect — and the local-folder open path doesn't
 * pass through the server at all.
 */
function sanitizeRelativePath(input: string): string[] | null {
  if (typeof input !== "string" || input.length === 0) return null;
  if (input.includes("\0")) return null;
  // Decode any single layer of percent-encoding so `%2e%2e` traversal
  // can't sneak past the literal substring check.
  let decoded: string;
  try {
    decoded = decodeURIComponent(input);
  } catch {
    return null;
  }
  if (decoded.includes("\0")) return null;
  // Normalise separators, then split.
  const normalised = decoded.replace(/\\/g, "/");
  if (/^([a-zA-Z]:)?\//.test(normalised)) return null; // absolute
  const segments = normalised.split("/");
  for (const seg of segments) {
    if (seg === "" || seg === "." || seg === "..") return null;
  }
  return segments;
}

function buildSelectionPrompt(
  editor: vscode.TextEditor,
  selection: vscode.Selection,
  text: string,
  ask: string
): string {
  const fileName = vscode.workspace.asRelativePath(editor.document.uri);
  const lang = editor.document.languageId || "";
  const range = selection.isEmpty
    ? `(full file)`
    : `lines ${selection.start.line + 1}-${selection.end.line + 1}`;
  const ask_ = ask.trim() || "Explain this code.";
  return `${ask_}\n\nContext: \`${fileName}\` ${range}\n\n\`\`\`${lang}\n${text}\n\`\`\``;
}

class StatusBar {
  private item: vscode.StatusBarItem;
  constructor() {
    this.item = vscode.window.createStatusBarItem(
      vscode.StatusBarAlignment.Right,
      100
    );
    this.item.command = "loki.focusChat";
    this.set("idle");
    this.item.show();
  }
  set(state: "idle" | "submitting" | "streaming" | "error", detail = "") {
    const icons = {
      idle: "$(circle-outline)",
      submitting: "$(sync~spin)",
      streaming: "$(sync~spin)",
      error: "$(error)",
    };
    const labels = {
      idle: "Loki",
      submitting: "Loki: submitting",
      streaming: "Loki: streaming",
      error: "Loki: error",
    };
    this.item.text = `${icons[state]} ${labels[state]}`;
    this.item.tooltip = detail || labels[state];
  }
  dispose() {
    this.item.dispose();
  }
}

class LokiChatViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "loki.chat";

  private view: vscode.WebviewView | undefined;
  private activeStream: AbortController | undefined;
  private sessionId: string | undefined;

  constructor(
    private readonly extensionUri: vscode.Uri,
    private readonly client: FociClient,
    private readonly status: StatusBar
  ) {}

  resolveWebviewView(view: vscode.WebviewView) {
    this.view = view;
    view.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "media")],
    };
    view.webview.html = this.html(view.webview);

    view.webview.onDidReceiveMessage((msg) => {
      if (msg?.type === "submit" && typeof msg.prompt === "string") {
        this.runPrompt(msg.prompt);
      } else if (msg?.type === "cancel") {
        this.activeStream?.abort();
        this.activeStream = undefined;
        this.status.set("idle", "cancelled");
      } else if (msg?.type === "newSession") {
        this.resetSession();
      } else if (msg?.type === "openOutput" && typeof msg.path === "string") {
        void this.openOutput(msg.path);
      }
    });

    view.onDidDispose(() => {
      // Webview gone (sidebar collapsed or extension reloaded). Drop the
      // reference and abort any active stream so its callbacks don't try
      // to postMessage to a disposed webview.
      if (this.view === view) {
        this.view = undefined;
      }
      this.activeStream?.abort();
      this.activeStream = undefined;
    });

    this.postSession();
  }

  /**
   * Best-effort postMessage to the *current* webview. Always reads
   * this.view (not a captured local) so async callbacks survive a
   * collapse/reopen of the sidebar without targeting a disposed view.
   */
  private post(message: unknown): void {
    void this.view?.webview.postMessage(message);
  }

  postStatus(text: string) {
    this.post({ type: "status", text });
  }

  /**
   * Resolve an output path emitted by the pipeline (relative to the
   * Foci server's out/ dir) and open it. Behaviour:
   *
   *   1. Reject paths that aren't a clean relative descent of `out/`
   *      (..-segments, absolute, leading separators, encoded escapes,
   *      empty segments, null bytes).
   *   2. For text extensions, try each `file://` workspace folder's
   *      out/<path>; if one resolves AND the resolved fsPath is still
   *      under <folder>/out, open as an editor tab.
   *   3. Otherwise fall back to env.openExternal of the server's
   *      /api/output/<path> URL — the OS handler picks the right
   *      viewer (Preview, Acrobat, browser, etc.) for binaries.
   *
   * The fallback path is the common case for users not running VS Code
   * inside a checkout that hosts Foci's out/ dir; that's expected.
   */
  private async openOutput(relativePath: string): Promise<void> {
    const segments = sanitizeRelativePath(relativePath);
    if (!segments) {
      vscode.window.showErrorMessage(
        `Loki: refusing malformed path ${relativePath}`
      );
      return;
    }
    const cleanRel = segments.join("/");
    const last = segments[segments.length - 1] ?? "";
    const ext = path.extname(last).toLowerCase();
    const isText = TEXT_EXTENSIONS.has(ext);

    if (isText) {
      const folders = vscode.workspace.workspaceFolders ?? [];
      for (const folder of folders) {
        // Remote-Containers / Codespaces / vscode-vfs use other schemes;
        // a fs.stat hit there doesn't mean the user can open it as a
        // local editor tab consistent with our promise. Stick to file://
        // and let those users use the env.openExternal fallback.
        if (folder.uri.scheme !== "file") continue;

        const outDirPath = path.join(folder.uri.fsPath, "out");
        const candidatePath = path.resolve(outDirPath, cleanRel);
        // Belt-and-braces: even after sanitizing, confirm the resolved
        // absolute path is still anchored at <folder>/out. (Covers any
        // platform-specific normalization quirks we missed.)
        if (
          candidatePath !== outDirPath &&
          !candidatePath.startsWith(outDirPath + path.sep)
        ) {
          continue;
        }
        const candidate = vscode.Uri.file(candidatePath);
        try {
          const stat = await vscode.workspace.fs.stat(candidate);
          if (stat.type !== vscode.FileType.File) continue;
          const doc = await vscode.workspace.openTextDocument(candidate);
          await vscode.window.showTextDocument(doc, { preview: true });
          return;
        } catch {
          // Not in this folder; try the next.
        }
      }
    }

    // Fallback (binaries, no local checkout, or a remote workspace):
    // hand off to the server's HTTP endpoint via the OS handler.
    const url =
      `${getServerUrl()}/api/output/` +
      segments.map(encodeURIComponent).join("/");
    void vscode.env.openExternal(vscode.Uri.parse(url));
  }

  resetSession() {
    this.activeStream?.abort();
    this.activeStream = undefined;
    this.sessionId = undefined;
    this.post({ type: "reset" });
    this.postSession();
    this.status.set("idle", "new session");
  }

  /**
   * Adopt an existing Foci session id. Doesn't replay the persisted events
   * (their schema is web-UI-defined) — just pins the id so subsequent
   * prompts continue the conversation server-side and shows a banner with
   * how many prior events exist.
   */
  async adoptSession(sessionId: string): Promise<void> {
    // Picking the session you're already on shouldn't abort an active
    // stream or wipe the log — just show the banner.
    const sameSession = this.sessionId === sessionId;
    if (!sameSession) {
      this.activeStream?.abort();
      this.activeStream = undefined;
      this.sessionId = sessionId;
      this.post({ type: "reset" });
      this.postSession();
    }
    this.status.set("idle", `session ${sessionId.slice(0, 8)}`);

    let priorCount = 0;
    let title = "";
    try {
      const detail = await this.client.getSession(sessionId);
      priorCount = (detail.events ?? []).length;
      title = detail.title || "";
    } catch {
      // Non-fatal; just skip the count.
    }
    // If the user picked another session while getSession() was in
    // flight, this banner would describe a stale session — drop it.
    if (this.sessionId !== sessionId) return;
    this.post({
      type: "banner",
      text:
        `Resumed ${title ? `"${title}"` : `session ${sessionId.slice(0, 8)}`}` +
        ` (${priorCount} prior event${priorCount === 1 ? "" : "s"} — not replayed).`,
    });
  }

  private postSession() {
    this.post({
      type: "session",
      sessionId: this.sessionId ?? null,
    });
  }

  private async ensureSession(signal: AbortSignal): Promise<string> {
    if (this.sessionId) return this.sessionId;
    const title = vscode.workspace.name
      ? `VS Code · ${vscode.workspace.name}`
      : "VS Code";
    const id = await this.client.createSession(title, signal);
    this.sessionId = id;
    this.postSession();
    return id;
  }

  runPrompt(prompt: string) {
    // Abort any prior in-flight chain (POST + SSE) BEFORE we kick off
    // a new one, and create the new controller synchronously so a
    // second prompt arriving during our awaits will properly cancel us.
    this.activeStream?.abort();
    const controller = new AbortController();
    this.activeStream = controller;
    const signal = controller.signal;

    this.post({ type: "userPrompt", text: prompt });

    void (async () => {
      try {
        this.status.set("submitting");
        this.post({ type: "status", text: "Submitting…" });
        const sessionId = await this.ensureSession(signal);
        if (signal.aborted) return;
        const taskId = await this.client.submitTask(prompt, sessionId, signal);
        if (signal.aborted) return;
        this.status.set("streaming", `task ${taskId.slice(0, 8)}`);
        this.post({
          type: "status",
          text: `Streaming task ${taskId.slice(0, 8)}…`,
        });

        this.client.streamEvents(
          taskId,
          {
            onEvent: (event: PipelineEvent) => {
              this.post({ type: "event", event });
            },
            onReconnect: (attempt, err) => {
              this.status.set(
                "submitting",
                `reconnect ${attempt}: ${err.message}`
              );
              this.post({
                type: "status",
                text: `Reconnecting (attempt ${attempt})…`,
              });
            },
            onError: (err) => {
              this.status.set("error", err.message);
              this.post({
                type: "status",
                text: `Stream error: ${err.message}`,
              });
              if (this.activeStream === controller) {
                this.activeStream = undefined;
              }
            },
            onEnd: () => {
              this.status.set("idle", "done");
              this.post({ type: "status", text: "Done." });
              if (this.activeStream === controller) {
                this.activeStream = undefined;
              }
            },
          },
          signal
        );
      } catch (err) {
        if ((err as Error).name === "AbortError" || signal.aborted) return;
        const message = (err as Error).message;
        this.status.set("error", message);
        this.post({ type: "status", text: `Failed: ${message}` });
        if (this.activeStream === controller) {
          this.activeStream = undefined;
        }
      }
    })();
  }

  private html(webview: vscode.Webview): string {
    const mediaUri = (file: string) =>
      webview.asWebviewUri(vscode.Uri.joinPath(this.extensionUri, "media", file));
    const nonce = randomNonce();
    const csp = [
      `default-src 'none'`,
      `style-src ${webview.cspSource} 'unsafe-inline'`,
      `script-src 'nonce-${nonce}'`,
    ].join("; ");

    return /* html */ `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="Content-Security-Policy" content="${csp}">
  <link href="${mediaUri("main.css")}" rel="stylesheet">
  <title>Loki</title>
</head>
<body>
  <div id="header">
    <span id="session" title="Current Loki session">No session</span>
    <button type="button" id="newSession" title="Start a new session">New</button>
  </div>
  <div id="status">Idle.</div>
  <div id="log" role="log" aria-live="polite"></div>
  <form id="form">
    <textarea id="input" rows="3" placeholder="Send a prompt to Loki…"></textarea>
    <div class="row">
      <button type="submit" id="send">Send</button>
      <button type="button" id="cancel">Cancel</button>
    </div>
  </form>
  <script nonce="${nonce}" src="${mediaUri("main.js")}"></script>
</body>
</html>`;
  }
}

function randomNonce(): string {
  // CSP nonces must be unguessable — use a CSPRNG, not Math.random.
  return randomBytes(16).toString("base64");
}
