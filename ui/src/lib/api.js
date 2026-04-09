/**
 * Foci API client — task submission, SSE streaming, output URLs.
 */

const API_BASE = '/api';

/**
 * Submit a new pipeline task.
 * @param {string} prompt
 * @returns {Promise<string>} task_id
 */
export async function submitTask(prompt) {
  const res = await fetch(`${API_BASE}/tasks`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Task submission failed: ${res.status} ${detail}`);
  }
  const data = await res.json();
  return data.task_id;
}

/**
 * Stream pipeline events via SSE.
 * @param {string} taskId
 * @param {(event: object) => void} onEvent
 * @returns {{ close: () => void }} controller to stop listening
 */
export function streamEvents(taskId, onEvent) {
  const source = new EventSource(`${API_BASE}/tasks/${taskId}/events`);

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
