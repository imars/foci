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
