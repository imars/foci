/**
 * Foci API client — task submission, SSE streaming, output URLs.
 */

const API_BASE = '/api';

/**
 * Submit a new pipeline task.
 * @param {string} prompt
 * @param {string} [sessionId] - optional session to associate this task with
 * @returns {Promise<string>} task_id
 */
export async function submitTask(prompt, sessionId) {
  const body = { prompt };
  if (sessionId) body.session_id = sessionId;
  const res = await fetch(`${API_BASE}/tasks`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Task submission failed: ${res.status} ${detail}`);
  }
  const data = await res.json();
  return data.task_id;
}

/**
 * Stream pipeline events via SSE. Supports cursor-based reconnection.
 * @param {string} taskId
 * @param {(event: object) => void} onEvent
 * @param {number} [cursor=0] - resume from this event index (for reconnection)
 * @returns {{ close: () => void }} controller to stop listening
 */
export function streamEvents(taskId, onEvent, cursor = 0) {
  const url = cursor > 0
    ? `${API_BASE}/tasks/${taskId}/events?cursor=${cursor}`
    : `${API_BASE}/tasks/${taskId}/events`;
  const source = new EventSource(url);

  source.onmessage = (e) => {
    try {
      const event = JSON.parse(e.data);
      if (event.event_type === 'stream_end') {
        source.close();
        return;
      }
      onEvent(event);
    } catch (err) {
      console.warn('[SSE] Failed to parse event:', e.data, err);
    }
  };

  source.onerror = () => {
    // EventSource auto-reconnects, but if the stream ended this fires too
    source.close();
  };

  return { close: () => source.close() };
}

/**
 * Check if a task is still active on the server.
 * @param {string} taskId
 * @returns {Promise<{active: boolean, event_count: number}>}
 */
export async function checkTaskStatus(taskId) {
  try {
    const res = await fetch(`${API_BASE}/tasks/${taskId}/status`);
    if (!res.ok) return { active: false, event_count: 0 };
    return res.json();
  } catch {
    return { active: false, event_count: 0 };
  }
}

/**
 * Send a message to Loki while a pipeline is running.
 * @param {string} taskId
 * @param {string} content
 * @returns {Promise<string>} Loki's reply
 */
export async function sendMessage(taskId, content) {
  const res = await fetch(`${API_BASE}/tasks/${taskId}/message`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  });
  if (!res.ok) {
    throw new Error(`Message failed: ${res.status}`);
  }
  const data = await res.json();
  return data.reply || '';
}

/**
 * Cancel a running pipeline task.
 * @param {string} taskId
 */
export async function cancelTask(taskId) {
  await fetch(`${API_BASE}/tasks/${taskId}/cancel`, { method: 'POST' });
}

/**
 * Get the URL for an output file.
 * @param {string} path - relative path within out/ (e.g. "rubiks-cube/rubiks-cube.html")
 * @returns {string}
 */
export function getOutputUrl(path) {
  return `${API_BASE}/output/${path}`;
}

// --- Session API ---

/** @returns {Promise<Array<{id: string, index: number, title: string, created_at: number, updated_at: number}>>} */
export async function fetchSessions() {
  const res = await fetch(`${API_BASE}/sessions`);
  if (!res.ok) throw new Error(`Failed to fetch sessions: ${res.status}`);
  return res.json();
}

/** @param {string} [title] @returns {Promise<object>} */
export async function createSessionApi(title = '') {
  const res = await fetch(`${API_BASE}/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(`Failed to create session: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @returns {Promise<object>} session with events */
export async function fetchSession(sessionId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}`);
  if (!res.ok) throw new Error(`Failed to fetch session: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {{title?: string, workspace_id?: string, unset_workspace?: boolean}} data */
export async function updateSessionApi(sessionId, data) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!res.ok) throw new Error(`Failed to update session: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId */
export async function deleteSessionApi(sessionId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Failed to delete session: ${res.status}`);
}

/**
 * Transcribe an audio blob via the server's Whisper endpoint.
 * @param {Blob} audioBlob - webm/ogg audio from MediaRecorder
 * @returns {Promise<string>} transcribed text
 */
export async function transcribeAudio(audioBlob) {
  const res = await fetch(`${API_BASE}/transcribe`, {
    method: 'POST',
    headers: { 'Content-Type': audioBlob.type || 'audio/webm' },
    body: audioBlob,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Transcription failed: ${res.status} ${detail}`);
  }
  const data = await res.json();
  return data.text || '';
}

// --- Slash commands (focus_014 increment 1) ---

/** @returns {Promise<{commands: Array<{name:string, description:string, args_schema:object}>}>} */
export async function fetchSlashCommands() {
  const res = await fetch(`${API_BASE}/commands`);
  if (!res.ok) throw new Error(`Failed to fetch commands: ${res.status}`);
  return res.json();
}

/** @param {string} name @param {object} args */
export async function invokeSlashCommand(name, args) {
  const res = await fetch(`${API_BASE}/commands/${encodeURIComponent(name)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(args || {}),
  });
  if (res.status === 404) {
    const detail = await res.json().catch(() => ({}));
    const err = new Error(detail.detail?.error || `Unknown command: /${name}`);
    err.available = detail.detail?.available || [];
    err.notFound = true;
    throw err;
  }
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Command failed: ${res.status} ${txt}`);
  }
  return res.json();
}

// --- Session todos (focus_011 increment 2) ---

/** @param {string} sessionId */
export async function fetchSessionTodos(sessionId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/todos`);
  if (!res.ok) throw new Error(`Failed to fetch todos: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {string} text @param {string} [status] */
export async function createSessionTodo(sessionId, text, status = 'pending') {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/todos`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, status }),
  });
  if (!res.ok) throw new Error(`Failed to create todo: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {string} todoId @param {{text?: string, status?: string}} patch */
export async function updateSessionTodo(sessionId, todoId, patch) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/todos/${todoId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(`Failed to update todo: ${res.status}`);
  return res.json();
}

// --- Spawn-task chips (focus_014 increment 2) ---

/** @param {string} sessionId */
export async function fetchSessionChips(sessionId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/chips`);
  if (!res.ok) throw new Error(`Failed to fetch chips: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {{title:string, tldr?:string, prompt:string}} body */
export async function createSessionChip(sessionId, body) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/chips`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Failed to create chip: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {string} chipId */
export async function dismissSessionChip(sessionId, chipId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/chips/${chipId}/dismiss`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`Failed to dismiss chip: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {string} chipId */
export async function acceptSessionChip(sessionId, chipId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/chips/${chipId}/accept`, {
    method: 'POST',
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Failed to accept chip: ${res.status} ${txt}`);
  }
  return res.json();
}

/** @param {string} sessionId @param {string} todoId */
export async function deleteSessionTodo(sessionId, todoId) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/todos/${todoId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Failed to delete todo: ${res.status}`);
  return res.json();
}

/** @param {string} sessionId @param {Array<object>} events */
export async function persistSessionEvents(sessionId, events) {
  const res = await fetch(`${API_BASE}/sessions/${sessionId}/events`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ events }),
  });
  if (!res.ok) throw new Error(`Failed to persist events: ${res.status}`);
}

/** Fetch current server-side proactivity level. */
export async function fetchProactivity() {
  const res = await fetch(`${API_BASE}/settings/proactivity`);
  if (!res.ok) throw new Error(`Failed to fetch proactivity: ${res.status}`);
  return res.json();
}

// --- Workspace API ---

/** @returns {Promise<Array<object>>} list of registered workspaces */
export async function fetchWorkspaces() {
  const res = await fetch(`${API_BASE}/workspaces`);
  if (!res.ok) throw new Error(`Failed to fetch workspaces: ${res.status}`);
  return res.json();
}

/** @param {{kind: 'local'|'git', path?: string, url?: string, name?: string}} body */
export async function createWorkspace(body) {
  const res = await fetch(`${API_BASE}/workspaces`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Failed to create workspace: ${res.status} ${detail}`);
  }
  return res.json();
}

/** @param {string} workspaceId */
export async function fetchWorkspace(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}`);
  if (!res.ok) throw new Error(`Failed to fetch workspace: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function deleteWorkspace(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Failed to delete workspace: ${res.status}`);
}

/** @param {string} workspaceId */
export async function fetchWorkspaceUpstream(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/upstream`);
  if (!res.ok) throw new Error(`Failed to fetch upstream: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function fetchWorkspaceIssues(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/issues`);
  if (!res.ok) throw new Error(`Failed to fetch issues: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function fetchWorkspacePRs(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/prs`);
  if (!res.ok) throw new Error(`Failed to fetch PRs: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId @param {string} branch */
export async function fetchWorkspaceCI(workspaceId, branch) {
  const res = await fetch(
    `${API_BASE}/workspaces/${workspaceId}/ci?branch=${encodeURIComponent(branch)}`
  );
  if (!res.ok) throw new Error(`Failed to fetch CI: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function fetchWorkspaceIndexStatus(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/index-status`);
  if (!res.ok) throw new Error(`Failed to fetch index status: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function reindexWorkspace(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/reindex`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(`Failed to trigger reindex: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId */
export async function deleteWorkspaceIndex(workspaceId) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/index`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Failed to delete index: ${res.status}`);
  return res.json();
}

/** @param {string} workspaceId @param {string} branch @param {string} [remote] */
export async function pushWorkspaceBranch(workspaceId, branch, remote = 'origin') {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/push`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ branch, remote }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Push failed: ${res.status} ${detail}`);
  }
  return res.json();
}

/** @param {string} workspaceId @param {{branch: string, title: string, body?: string, base?: string}} data */
export async function createWorkspacePR(workspaceId, data) {
  const res = await fetch(`${API_BASE}/workspaces/${workspaceId}/pr`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`PR creation failed: ${res.status} ${detail}`);
  }
  return res.json();
}
