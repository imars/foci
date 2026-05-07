import * as vscode from "vscode";
import { FociClient, PipelineEvent } from "./fociClient";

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
}

export function deactivate() {}

function getServerUrl(): string {
  return (
    vscode.workspace.getConfiguration("loki").get<string>("serverUrl") ||
    "http://localhost:8080"
  ).replace(/\/$/, "");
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
      }
    });

    this.postSession();
  }

  postStatus(text: string) {
    this.view?.webview.postMessage({ type: "status", text });
  }

  resetSession() {
    this.activeStream?.abort();
    this.activeStream = undefined;
    this.sessionId = undefined;
    this.view?.webview.postMessage({ type: "reset" });
    this.postSession();
    this.status.set("idle", "new session");
  }

  private postSession() {
    this.view?.webview.postMessage({
      type: "session",
      sessionId: this.sessionId ?? null,
    });
  }

  private async ensureSession(): Promise<string> {
    if (this.sessionId) return this.sessionId;
    const id = await this.client.createSession("VS Code");
    this.sessionId = id;
    this.postSession();
    return id;
  }

  runPrompt(prompt: string) {
    if (!this.view) {
      void vscode.commands.executeCommand("loki.chat.focus");
    }
    const view = this.view;
    if (!view) return;

    this.activeStream?.abort();
    view.webview.postMessage({ type: "userPrompt", text: prompt });

    void (async () => {
      try {
        this.status.set("submitting");
        view.webview.postMessage({ type: "status", text: "Submitting…" });
        const sessionId = await this.ensureSession();
        const taskId = await this.client.submitTask(prompt, sessionId);
        this.status.set("streaming", `task ${taskId.slice(0, 8)}`);
        view.webview.postMessage({
          type: "status",
          text: `Streaming task ${taskId.slice(0, 8)}…`,
        });

        this.activeStream = this.client.streamEvents(taskId, {
          onEvent: (event: PipelineEvent) => {
            view.webview.postMessage({ type: "event", event });
          },
          onError: (err) => {
            this.status.set("error", err.message);
            view.webview.postMessage({
              type: "status",
              text: `Stream error: ${err.message}`,
            });
          },
          onEnd: () => {
            this.status.set("idle", "done");
            view.webview.postMessage({ type: "status", text: "Done." });
            this.activeStream = undefined;
          },
        });
      } catch (err) {
        const message = (err as Error).message;
        this.status.set("error", message);
        view.webview.postMessage({
          type: "status",
          text: `Failed: ${message}`,
        });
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
  const chars =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  let out = "";
  for (let i = 0; i < 32; i++) out += chars[Math.floor(Math.random() * chars.length)];
  return out;
}
