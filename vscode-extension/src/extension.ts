import * as vscode from "vscode";
import { FociClient, PipelineEvent } from "./fociClient";

export function activate(context: vscode.ExtensionContext) {
  const client = new FociClient(getServerUrl());
  const provider = new LokiChatViewProvider(context.extensionUri, client);

  context.subscriptions.push(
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
}

export function deactivate() {}

function getServerUrl(): string {
  return (
    vscode.workspace.getConfiguration("loki").get<string>("serverUrl") ||
    "http://localhost:8080"
  ).replace(/\/$/, "");
}

class LokiChatViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "loki.chat";

  private view: vscode.WebviewView | undefined;
  private activeStream: AbortController | undefined;

  constructor(
    private readonly extensionUri: vscode.Uri,
    private readonly client: FociClient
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
      }
    });
  }

  postStatus(text: string) {
    this.view?.webview.postMessage({ type: "status", text });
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
        view.webview.postMessage({ type: "status", text: "Submitting…" });
        const taskId = await this.client.submitTask(prompt);
        view.webview.postMessage({
          type: "status",
          text: `Streaming task ${taskId.slice(0, 8)}…`,
        });

        this.activeStream = this.client.streamEvents(taskId, {
          onEvent: (event: PipelineEvent) => {
            view.webview.postMessage({ type: "event", event });
          },
          onError: (err) => {
            view.webview.postMessage({
              type: "status",
              text: `Stream error: ${err.message}`,
            });
          },
          onEnd: () => {
            view.webview.postMessage({ type: "status", text: "Done." });
            this.activeStream = undefined;
          },
        });
      } catch (err) {
        view.webview.postMessage({
          type: "status",
          text: `Failed: ${(err as Error).message}`,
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
