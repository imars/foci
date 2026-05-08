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
  /** Called on transient errors that triggered a reconnect attempt. */
  onReconnect?: (attempt: number, error: Error) => void;
  /** Called when the stream gives up after exhausting retries. */
  onError?: (error: Error) => void;
  /** Called once the server emits stream_end (terminal). */
  onEnd?: () => void;
};

export type SessionSummary = {
  id: string;
  title: string;
  index: number;
  created_at: number;
  updated_at: number;
  pinned?: boolean;
  workspace_id?: string | null;
};

export type SessionDetail = SessionSummary & {
  events: unknown[];
  task_ids: string[];
};

const STREAM_END_TYPE = "stream_end";
const MAX_SSE_RETRIES = 5;
const SSE_BACKOFF_MS = [250, 500, 1000, 2000, 4000];

/**
 * Thrown when the SSE endpoint returns a non-2xx response. Carries the
 * HTTP status so the reconnect loop can short-circuit on 4xx (task gone,
 * unauthorized) instead of burning the full retry budget.
 */
export class SseOpenError extends Error {
  constructor(public readonly status: number, public readonly statusText: string) {
    super(`SSE open failed: ${status} ${statusText}`);
    this.name = "SseOpenError";
  }
}

export class FociClient {
  constructor(private baseUrl: string) {}

  setBaseUrl(url: string) {
    this.baseUrl = url.replace(/\/$/, "");
  }

  /** List existing sessions (lightweight; no events). */
  async listSessions(): Promise<SessionSummary[]> {
    const res = await fetch(`${this.baseUrl}/api/sessions`);
    if (!res.ok) {
      throw new Error(
        `GET /api/sessions failed: ${res.status} ${res.statusText}`
      );
    }
    return (await res.json()) as SessionSummary[];
  }

  /** Get a single session including its persisted events. */
  async getSession(sessionId: string): Promise<SessionDetail> {
    const res = await fetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}`
    );
    if (!res.ok) {
      throw new Error(
        `GET /api/sessions/${sessionId} failed: ${res.status} ${res.statusText}`
      );
    }
    return (await res.json()) as SessionDetail;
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
    let cursor = 0;
    let attempt = 0;

    while (true) {
      try {
        const ended = await this.pumpOnce(taskId, cursor, handlers, signal, (n) => {
          cursor = n;
        });
        if (ended === "stream_end") {
          handlers.onEnd?.();
          return;
        }
        // ended === "aborted"
        return;
      } catch (err) {
        if ((err as Error).name === "AbortError" || signal.aborted) return;
        // Don't burn the retry budget on responses the server is unlikely
        // to start serving differently a moment from now (404 task GC'd,
        // 401 auth flipped, 410 gone, etc.). 5xx and network errors fall
        // through to the backoff loop.
        if (
          err instanceof SseOpenError &&
          err.status >= 400 &&
          err.status < 500
        ) {
          handlers.onError?.(err);
          return;
        }
        if (attempt >= MAX_SSE_RETRIES) {
          handlers.onError?.(err as Error);
          return;
        }
        const delay = SSE_BACKOFF_MS[Math.min(attempt, SSE_BACKOFF_MS.length - 1)];
        attempt += 1;
        handlers.onReconnect?.(attempt, err as Error);
        const napped = await sleep(delay, signal);
        if (!napped) return; // aborted during sleep
      }
    }
  }

  /**
   * One connection's worth of pumping. Returns "stream_end" if the server
   * sent the terminal sentinel, "aborted" if the AbortSignal fired, or
   * throws on any other end (so the outer loop retries).
   */
  private async pumpOnce(
    taskId: string,
    fromCursor: number,
    handlers: StreamHandlers,
    signal: AbortSignal,
    setCursor: (n: number) => void
  ): Promise<"stream_end" | "aborted"> {
    const url =
      `${this.baseUrl}/api/tasks/${encodeURIComponent(taskId)}/events` +
      (fromCursor > 0 ? `?cursor=${fromCursor}` : "");
    const res = await fetch(url, {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      signal,
    });
    if (!res.ok || !res.body) {
      throw new SseOpenError(res.status, res.statusText);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let cursor = fromCursor;

    while (true) {
      const { done, value } = await reader.read();
      if (signal.aborted) return "aborted";
      if (done) {
        // Connection closed without stream_end — let outer loop retry from cursor.
        throw new Error("SSE connection closed before stream_end");
      }
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by blank lines. Accept LF or CRLF so a
      // proxy that re-wraps the stream doesn't break parsing.
      while (true) {
        const m = /(\r?\n)\1/.exec(buffer);
        if (!m) break;
        const raw = buffer.slice(0, m.index);
        buffer = buffer.slice(m.index + m[0].length);
        const event = parseSseFrame(raw);
        if (!event) continue;
        if (event.event_type === STREAM_END_TYPE) {
          return "stream_end";
        }
        // Deliver before advancing the cursor: if onEvent throws, the
        // outer loop's reconnect will replay this event from the server
        // rather than skipping it.
        handlers.onEvent(event);
        cursor += 1;
        setCursor(cursor);
      }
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

/**
 * Resolve true if the wait completed, false if the signal aborted first.
 * Pulled out so the reconnect loop can give up cleanly mid-backoff.
 */
function sleep(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve(false);
    const t = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      resolve(false);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function safeText(res: Response): Promise<string> {
  try {
    return await res.text();
  } catch {
    return "";
  }
}
