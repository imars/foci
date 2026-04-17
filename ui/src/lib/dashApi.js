/**
 * Dashboard API — polling functions for agent status, memory stats, task history.
 */

const API_BASE = '/api';

/**
 * @returns {Promise<{agents: Array<{name: string, color: string, role: string, status: string, tasks: number, lastActive: string}>}>}
 */
export async function fetchAgentStatus() {
  const res = await fetch(`${API_BASE}/agents/status`);
  if (!res.ok) throw new Error(`Agent status: ${res.status}`);
  return res.json();
}

/**
 * @returns {Promise<{conversations: number, loki_notes: number, vector_entries: number, last_result: string|null}>}
 */
export async function fetchMemoryStats() {
  const res = await fetch(`${API_BASE}/memory/stats`);
  if (!res.ok) throw new Error(`Memory stats: ${res.status}`);
  return res.json();
}

/**
 * @returns {Promise<{tasks: Array<{id: string, prompt: string, status: string, agents: string, time: string}>}>}
 */
export async function fetchTaskHistory() {
  const res = await fetch(`${API_BASE}/tasks/history`);
  if (!res.ok) throw new Error(`Task history: ${res.status}`);
  return res.json();
}

/**
 * @returns {Promise<{signals: Array, summary: {total: number, systemic: number, by_severity: object, by_type: object, by_agent: object}}>}
 */
export async function fetchSignals(since = 0, limit = 50) {
  const res = await fetch(`${API_BASE}/signals?since=${since}&limit=${limit}`);
  if (!res.ok) throw new Error(`Signals: ${res.status}`);
  return res.json();
}

/**
 * @returns {Promise<{timestamp: number, cpu: object|null, disk: object|null, memory: object|null, spawner: object|null, active_tasks: number, proactivity: number}>}
 */
export async function fetchSystemHealth() {
  const res = await fetch(`${API_BASE}/system/health`);
  if (!res.ok) throw new Error(`System health: ${res.status}`);
  return res.json();
}

/**
 * @returns {Promise<{agents: Array<{name: string, key: string, role: string, color: string, status: string, tasks: number, failed: number, avg_duration_s: number, signals: number, critical_signals: number}>}>}
 */
export async function fetchAgentDetail() {
  const res = await fetch(`${API_BASE}/agents/detail`);
  if (!res.ok) throw new Error(`Agent detail: ${res.status}`);
  return res.json();
}

/**
 * @param {string} scope - "full"|"signals"|"tasks"|"system"|"reflections"
 * @param {string} query - optional natural-language question
 * @returns {Promise<{report: string, timestamp: number, scope: string}>}
 */
/**
 * focus_021 inc.3 — fetch the recent inbound-triggers ledger.
 * Shape: { triggers: [{ id, source, prompt, received_at, status, task_id, session_id, from_addr, subject }] }
 */
export async function fetchTriggers(limit = 10) {
  const res = await fetch(`${API_BASE}/triggers?limit=${limit}`);
  if (!res.ok) throw new Error(`Triggers: ${res.status}`);
  return res.json();
}

export async function runAnalystReport(scope = 'full', query = '') {
  const res = await fetch(`${API_BASE}/analyst/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scope, query }),
  });
  if (!res.ok) throw new Error(`Analyst: ${res.status}`);
  return res.json();
}
