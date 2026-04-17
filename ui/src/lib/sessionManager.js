/**
 * Session manager — handles multi-session lifecycle, switching, and persistence.
 */
import { get } from 'svelte/store';
import {
  sessions, activeSessionId,
  events, currentTaskId, isRunning, latestOutput,
  sessionStates, detailLevel, proactivityLevel,
} from './stores.js';
import {
  fetchSessions, createSessionApi, fetchSession,
  updateSessionApi, deleteSessionApi, persistSessionEvents, checkTaskStatus, streamEvents,
} from './api.js';

const RUNES = ['ᚠ','ᚢ','ᚦ','ᚨ','ᚱ','ᚲ','ᚷ','ᚹ','ᚺ','ᚾ','ᛁ','ᛃ','ᛈ','ᛇ','ᛉ','ᛊ','ᛏ','ᛒ','ᛖ','ᛗ','ᛚ','ᛜ','ᛞ','ᛟ'];
const SUBSCRIPT_DIGITS = ['₀','₁','₂','₃','₄','₅','₆','₇','₈','₉'];

/**
 * Map index to Elder Futhark rune. Wraps after 24 with subscript numbers.
 */
export function getRuneLetter(index) {
  const letter = RUNES[index % 24];
  const cycle = Math.floor(index / 24);
  if (cycle === 0) return letter;
  const sub = String(cycle + 1).split('').map(d => SUBSCRIPT_DIGITS[+d]).join('');
  return letter + sub;
}

/** In-memory cache of session state keyed by session ID */
const sessionCache = new Map();

/** localStorage keys */
const PROACTIVITY_KEY = (sid) => `foci:proactivity:${sid}`;

/** Read per-session proactivity from localStorage (null if unset/invalid). */
export function loadProactivityForSession(sessionId) {
  try {
    const raw = localStorage.getItem(PROACTIVITY_KEY(sessionId));
    if (raw === null) return null;
    const n = parseInt(raw, 10);
    return Number.isFinite(n) ? n : null;
  } catch { return null; }
}

/** Persist per-session proactivity to localStorage. */
export function saveProactivityForSession(sessionId, level) {
  try { localStorage.setItem(PROACTIVITY_KEY(sessionId), String(level)); } catch {}
}

function clearProactivityForSession(sessionId) {
  try { localStorage.removeItem(PROACTIVITY_KEY(sessionId)); } catch {}
}

/** Reference to the active SSE controller (set by App.svelte) */
let _sseCloseCallback = null;

/** Register the SSE close callback so switchSession can disconnect */
export function setSseCloseCallback(fn) {
  _sseCloseCallback = fn;
}

/**
 * Update the reactive sessionStates store for a given session.
 * @param {string} sessionId
 * @param {{isRunning?: boolean, needsAttention?: boolean}} patch
 */
export function updateSessionState(sessionId, patch) {
  sessionStates.update(prev => ({
    ...prev,
    [sessionId]: { ...(prev[sessionId] || { isRunning: false, needsAttention: false }), ...patch },
  }));
}

/**
 * Snapshot current global stores into the cache for the given session.
 */
function snapshotToCache(sessionId) {
  const running = get(isRunning);
  sessionCache.set(sessionId, {
    events: get(events),
    currentTaskId: get(currentTaskId),
    isRunning: running,
    latestOutput: get(latestOutput),
    eventCursor: get(events).filter(e => e.agent !== 'user').length,
    detailLevel: get(detailLevel),
    proactivityLevel: get(proactivityLevel),
  });
  // Keep sessionStates in sync for background sessions
  updateSessionState(sessionId, { isRunning: running });
}

/**
 * Restore global stores from cache (or from backend).
 * If the session had an active task, reconnects the SSE stream.
 */
async function restoreFromCache(sessionId) {
  let cached = sessionCache.get(sessionId);
  if (!cached) {
    // Fetch from backend
    try {
      const detail = await fetchSession(sessionId);
      cached = {
        events: detail.events || [],
        currentTaskId: null,
        isRunning: false,
        latestOutput: null,
        eventCursor: 0,
      };
      sessionCache.set(sessionId, cached);
    } catch {
      cached = { events: [], currentTaskId: null, isRunning: false, latestOutput: null, eventCursor: 0 };
    }
  }
  events.set(cached.events);
  currentTaskId.set(cached.currentTaskId);
  latestOutput.set(cached.latestOutput);
  detailLevel.set(cached.detailLevel ?? 3);
  // Only restore proactivity from cache if it was explicitly snapshotted
  // (i.e. from a session switch). On cold load, let the server-side fetch
  // in onMount be the source of truth — don't overwrite with default 1.
  // Proactivity restore order: localStorage (per-session) → in-memory cache → leave as-is.
  // Survives page reload; cold load falls back to global fetch in App.onMount.
  const persisted = loadProactivityForSession(sessionId);
  if (persisted !== null) {
    proactivityLevel.set(persisted);
  } else if (cached.proactivityLevel !== undefined) {
    proactivityLevel.set(cached.proactivityLevel);
  }

  // Clear attention when user switches to this session
  updateSessionState(sessionId, { needsAttention: false });

  // If session had a running task, check if it's still active and reconnect SSE
  if (cached.isRunning && cached.currentTaskId) {
    const status = await checkTaskStatus(cached.currentTaskId);
    if (status.active || status.event_count > (cached.eventCursor || 0)) {
      // Task is still running or has new events — reconnect SSE
      isRunning.set(true);
      const cursor = cached.eventCursor || 0;
      _reconnectSSE(cached.currentTaskId, cursor);
    } else {
      // Task finished while we were away
      isRunning.set(false);
    }
  } else {
    isRunning.set(cached.isRunning);
  }
}

/** Callback for App.svelte to register its SSE reconnection handler */
let _sseReconnectCallback = null;

export function setSseReconnectCallback(fn) {
  _sseReconnectCallback = fn;
}

function _reconnectSSE(taskId, cursor) {
  if (_sseReconnectCallback) {
    _sseReconnectCallback(taskId, cursor);
  }
}

/**
 * Initialize sessions on app mount. Fetches from backend, creates first session if needed.
 */
export async function initSessions() {
  try {
    const list = await fetchSessions();
    if (list.length === 0) {
      const session = await createSessionApi('');
      sessions.set([session]);
      activeSessionId.set(session.id);
      return;
    }
    // One-time migration: move localStorage pins to server-side pin state
    try {
      const raw = localStorage.getItem('foci:pinnedSessions');
      if (raw) {
        const localPins = new Set(JSON.parse(raw));
        if (localPins.size > 0) {
          for (const s of list) {
            if (localPins.has(s.id) && !s.pinned) {
              s.pinned = true;
              updateSessionApi(s.id, { pinned: true }).catch(() => {});
            }
          }
          localStorage.removeItem('foci:pinnedSessions');
        }
      }
    } catch { /* ignore migration errors */ }

    // Sort pinned sessions first on load (pin state is on the session object)
    const sorted = [
      ...list.filter(s => s.pinned),
      ...list.filter(s => !s.pinned),
    ];
    sessions.set(sorted);
    // Restore the most recently updated session
    const activeId = sorted[0].id;
    activeSessionId.set(activeId);
    // Load events for the active session
    await restoreFromCache(activeId);
  } catch (e) {
    console.warn('[sessionManager] init failed, creating local session:', e);
    // Fallback: work without backend sessions
  }
}

/**
 * Switch to a different session.
 */
export async function switchSession(sessionId) {
  const currentId = get(activeSessionId);
  if (currentId === sessionId) return;

  // Snapshot outgoing session BEFORE closing SSE (preserves isRunning=true)
  if (currentId) {
    snapshotToCache(currentId);
    // Persist events to backend (fire-and-forget)
    persistSessionEvents(currentId, get(events)).catch(() => {});
  }

  // Close active SSE stream (but don't change isRunning —
  // the snapshot already captured the true state, and the backend
  // keeps the bus alive for reconnection)
  if (_sseCloseCallback) {
    _sseCloseCallback({ preserveRunningState: true });
  }

  // Restore incoming session
  activeSessionId.set(sessionId);
  await restoreFromCache(sessionId);
}

/**
 * Create a new session and switch to it.
 */
export async function createSession() {
  try {
    const session = await createSessionApi('');
    sessions.update(list => [session, ...list]);
    await switchSession(session.id);
    return session;
  } catch (e) {
    console.error('[sessionManager] createSession failed:', e);
  }
}

/**
 * Delete a session. If it was active, switch to the nearest remaining session.
 */
export async function deleteSession(sessionId) {
  try {
    await deleteSessionApi(sessionId);

    // Remove from local cache
    sessionCache.delete(sessionId);
    clearProactivityForSession(sessionId);
    sessionStates.update(prev => {
      const next = { ...prev };
      delete next[sessionId];
      return next;
    });

    // Remove from sessions store and determine fallback
    const list = get(sessions);
    const idx = list.findIndex(s => s.id === sessionId);
    const updated = list.filter(s => s.id !== sessionId);
    sessions.set(updated);

    // If we deleted the active session, switch to nearest neighbor
    if (get(activeSessionId) === sessionId) {
      if (updated.length === 0) {
        // No sessions left — create a fresh one
        const fresh = await createSessionApi('');
        sessions.set([fresh]);
        activeSessionId.set(fresh.id);
        events.set([]);
        currentTaskId.set(null);
        isRunning.set(false);
        latestOutput.set(null);
      } else {
        const nextIdx = Math.min(idx, updated.length - 1);
        await switchSession(updated[nextIdx].id);
      }
    }
  } catch (e) {
    console.error('[sessionManager] deleteSession failed:', e);
  }
}

/**
 * Reorder sessions by moving one from fromIndex to toIndex.
 */
export function reorderSessions(fromIndex, toIndex) {
  sessions.update(list => {
    const updated = [...list];
    const [moved] = updated.splice(fromIndex, 1);
    updated.splice(toIndex, 0, moved);
    return updated;
  });
}

/**
 * Rename a session.
 */
export async function renameSession(sessionId, title) {
  try {
    await updateSessionApi(sessionId, { title });
    sessions.update(list =>
      list.map(s => s.id === sessionId ? { ...s, title } : s)
    );
  } catch (e) {
    console.error('[sessionManager] renameSession failed:', e);
  }
}

/**
 * Toggle pin state for a session. Persists server-side; the derived
 * pinnedSessions store updates automatically from the sessions store.
 */
export async function togglePin(sessionId) {
  const list = get(sessions);
  const session = list.find(s => s.id === sessionId);
  if (!session) return;
  const newPinned = !session.pinned;
  // Optimistic update — flip in local store immediately
  sessions.update(all =>
    all.map(s => s.id === sessionId ? { ...s, pinned: newPinned } : s));
  // Persist to server
  try {
    await updateSessionApi(sessionId, { pinned: newPinned });
  } catch (e) {
    // Revert on failure
    sessions.update(all =>
      all.map(s => s.id === sessionId ? { ...s, pinned: !newPinned } : s));
    console.warn('[sessionManager] togglePin failed:', e);
  }
}

/**
 * Auto-title a session from the first user message.
 */
export async function autoTitle(sessionId, firstMessage) {
  if (!sessionId) return;
  // Check if session already has a title
  const list = get(sessions);
  const session = list.find(s => s.id === sessionId);
  if (session && session.title) return;

  // Strip common platitude prefixes to get a meaningful title
  const platitudes = [
    /^(please\s+)/i,
    /^(could you\s+(please\s+)?)/i,
    /^(can you\s+(please\s+)?)/i,
    /^(would you\s+(please\s+)?)/i,
    /^(i'd like you to\s+)/i,
    /^(i would like you to\s+)/i,
    /^(i want you to\s+)/i,
    /^(i need you to\s+)/i,
    /^(go ahead and\s+)/i,
    /^(hey,?\s+)/i,
    /^(hi,?\s+)/i,
    /^(hello,?\s+)/i,
  ];
  let cleaned = firstMessage.trim();
  for (const re of platitudes) {
    cleaned = cleaned.replace(re, '');
  }
  // Capitalize first letter after stripping
  cleaned = cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
  const title = cleaned.slice(0, 40).trim();
  try {
    await updateSessionApi(sessionId, { title });
    sessions.update(list =>
      list.map(s => s.id === sessionId ? { ...s, title } : s)
    );
  } catch {
    // silent
  }
}
