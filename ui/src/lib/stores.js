import { writable, derived } from 'svelte/store';

/** @type {import('svelte/store').Writable<Array<object>>} */
export const events = writable([]);

/** @type {import('svelte/store').Writable<string|null>} */
export const currentTaskId = writable(null);

/** @type {import('svelte/store').Writable<boolean>} */
export const isRunning = writable(false);

/**
 * Latest output info, derived from output_written events.
 * @type {import('svelte/store').Writable<{slug: string, filename: string, version: number}|null>}
 */
export const latestOutput = writable(null);

/** Preview panel state: 'closed' | 'thumbnail' | 'open' */
export const sidebarOpen = writable('closed');

/** Right panel mode: 'view' (output preview) | 'dash' (integrated dashboard) */
export const panelMode = writable('view');

/**
 * Detail level for pipeline log filtering.
 * 1 = Critical (errors + task_complete)
 * 2 = Summary (+ agent_start)
 * 3 = Normal (+ output cards)
 * 4 = Verbose (+ agent_message)
 * @type {import('svelte/store').Writable<number>}
 */
export const detailLevel = writable(3);

/**
 * Loki proactivity level.
 * 0 = Reactive (only act when asked)
 * 1 = Suggestive (suggest but don't auto-act)
 * 2 = Active (proactively dispatch agents)
 * 3 = Root (full observability + auto-analyst)
 * @type {import('svelte/store').Writable<number>}
 */
export const proactivityLevel = writable(1);

/**
 * Per-session UI state (visible across sessions, e.g. sidebar indicators).
 * Shape: { [sessionId]: { isRunning: boolean, needsAttention: boolean } }
 * @type {import('svelte/store').Writable<Record<string, {isRunning: boolean, needsAttention: boolean}>>}
 */
export const sessionStates = writable({});

// --- Session management stores ---

/** @type {import('svelte/store').Writable<Array<{id: string, index: number, title: string, created_at: number, updated_at: number}>>} */
export const sessions = writable([]);

/** @type {import('svelte/store').Writable<string|null>} */
export const activeSessionId = writable(null);

/**
 * Pinned session IDs — derived from server-side session data.
 * Backed by the `pinned` field on each session object. The Set is
 * recomputed whenever the sessions store changes, so pin state
 * survives browser restarts and localStorage clears.
 */
export const pinnedSessions = derived(sessions, ($sessions) => {
  return new Set($sessions.filter(s => s.pinned).map(s => s.id));
});

/**
 * Session sidebar state: 'closed' | 'narrow' | 'wide'
 * @type {import('svelte/store').Writable<string>}
 */
export const sessionSidebarState = writable('closed');

// --- Workspace stores ---

/** All registered workspaces.
 * @type {import('svelte/store').Writable<Array<object>>}
 */
export const workspaces = writable([]);

/** Workspace picker modal visibility.
 * @type {import('svelte/store').Writable<boolean>}
 */
export const workspacePickerOpen = writable(false);

/** Workspace bound to the currently active session (or null).
 * Derived from sessions + activeSessionId + workspaces.
 */
export const activeWorkspace = derived(
  [sessions, activeSessionId, workspaces],
  ([$sessions, $activeId, $workspaces]) => {
    if (!$activeId) return null;
    const sess = $sessions.find(s => s.id === $activeId);
    if (!sess || !sess.workspace_id) return null;
    return $workspaces.find(w => w.id === sess.workspace_id) || null;
  }
);

/** Current workspace index status — set by InputBar's polling loop.
 * Shape: { status: 'ready'|'indexing'|'pending'|'failed'|null, indexed_files, total_chunks }
 * @type {import('svelte/store').Writable<object|null>}
 */
export const workspaceIndexStatus = writable(null);
