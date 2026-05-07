/**
 * Foci HTTP/SSE client.
 *
 * Connects to a running Foci server (which hosts Loki and the rest of the
 * agent surface). Talks to /api/tasks (POST) and /api/tasks/{id}/events (SSE).
 * Node 18+ has global fetch + ReadableStream, so we don't need a third-party
 * SSE library — we parse the text/event-stream format inline.
 */

export type PipelineEvent = {
  event_type: string;
  agent?: string;
  content?: string;
  timestamp?: number;
  metadata?: Record<string, unknown>;
};

export type StreamHandlers = {
  onEvent: (event: PipelineEvent) => void;
  onError?: (error: Error) => void;
  onEnd?: () => void;
};

export class FociClient {
  constructor(private baseUrl: string) {}

  setBaseUrl(url: string) {
    this.baseUrl = url.replace(/\/$/, "");
  }

  /** Create a new Foci session and return its id. */
  async createSession(title = "VS Code", signal?: AbortSignal): Promise<string> {
    const res = await fetch(`${this.baseUrl}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
      signal,
    });
    if (!res.ok) {
      const text = await safeText(res);
      throw new Error(
        `POST /api/sessions failed: ${res.status} ${res.statusText} ${text}`
      );
    }
    const body = (await res.json()) as { id?: string };
    if (!body.id) {
      throw new Error(
        `POST /api/sessions returned no id: ${JSON.stringify(body)}`
      );
    }
    return body.id;
  }

  async submitTask(
    prompt: string,
    sessionId?: string,
    signal?: AbortSignal
  ): Promise<string> {
    const res = await fetch(`${this.baseUrl}/api/tasks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, session_id: sessionId ?? null }),
      signal,
    });
    if (!res.ok) {
      const text = await safeText(res);
      throw new Error(`POST /api/tasks failed: ${res.status} ${res.statusText} ${text}`);
    }
    const body = (await res.json()) as { task_id?: string };
    if (!body.task_id) {
      throw new Error(`POST /api/tasks returned no task_id: ${JSON.stringify(body)}`);
    }
    return body.task_id;
  }

  /**
   * Open the SSE stream for a task and dispatch parsed events.
   * Caller provides an AbortSignal (typically from a controller that
   * also covers the preceding POSTs, so a single .abort() unwinds the
   * whole submit→stream chain).
   */
  streamEvents(taskId: string, handlers: StreamHandlers, signal: AbortSignal): void {
    void this.runStream(taskId, handlers, signal);
  }

  private async runStream(
    taskId: string,
    handlers: StreamHandlers,
    signal: AbortSignal
  ): Promise<void> {
    try {
      const res = await fetch(`${this.baseUrl}/api/tasks/${taskId}/events`, {
        method: "GET",
        headers: { Accept: "text/event-stream" },
        signal,
      });
      if (!res.ok || !res.body) {
        throw new Error(`SSE open failed: ${res.status} ${res.statusText}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE messages are separated by blank lines. Accept LF or CRLF
        // so a proxy that re-wraps the stream doesn't break parsing.
        const match = /(\r?\n)\1/.exec(buffer);
        let m: RegExpExecArray | null = match;
        while (m) {
          const sep = m.index;
          const raw = buffer.slice(0, sep);
          buffer = buffer.slice(sep + m[0].length);
          const event = parseSseFrame(raw);
          if (event) handlers.onEvent(event);
          m = /(\r?\n)\1/.exec(buffer);
        }
      }
      handlers.onEnd?.();
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      handlers.onError?.(err as Error);
    }
  }
}

function parseSseFrame(frame: string): PipelineEvent | null {
  // Each frame is one or more lines like `data: <json>` (Loki only uses data:).
  const dataLines: string[] = [];
  for (const line of frame.split(/\r?\n/)) {
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).replace(/^ /, ""));
    }
  }
  if (dataLines.length === 0) return null;
  const payload = dataLines.join("\n");
  try {
    return JSON.parse(payload) as PipelineEvent;
  } catch {
    return { event_type: "raw", content: payload };
  }
}

async function safeText(res: Response): Promise<string> {
  try {
    return await res.text();
  } catch {
    return "";
  }
}
