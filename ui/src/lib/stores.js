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

/**
 * Live status line projection for the active session.
 *
 * Derived purely from existing SSE-populated state: no new endpoint, no
 * backend mutation. On page reload, `events` is rehydrated by fetchSession,
 * so this store paints correct status without extra fetches.
 *
 * Shape: {
 *   agent: string|null,       // last agent to fire an event
 *   phase: string|null,       // pipeline phase inferred from agent role
 *   provider: string|null,    // LLM provider from event metadata, if present
 *   model: string|null,       // model name from event metadata, if present
 *   retries: number,          // count of retry-flavored events in current run
 *   lastEventAt: number|null, // unix seconds of last event
 *   lastContent: string|null, // 1-line excerpt for hover/detail
 *   isRunning: boolean,       // mirror of isRunning store
 *   proactivity: number,      // mirror of proactivityLevel store
 * }
 */
const AGENT_TO_PHASE = {
  loki: 'orchestrate',
  planner: 'plan',
  researcher: 'research',
  architect: 'architect',
  coder: 'build',
  tester: 'verify',
  executor: 'execute',
  analyst: 'analyse',
  learner: 'learn',
  system: 'system',
  user: 'input',
};

function projectStatus(eventsList, running, proactivity) {
  let agent = null;
  let phase = null;
  let provider = null;
  let model = null;
  let retries = 0;
  let lastEventAt = null;
  let lastContent = null;
  // focus_019 inc.3 — token accounting surfaces. Tokens are cumulative
  // across the stream; contextWindow + lastTotal come from the most
  // recent token_usage event.
  let tokensCumulative = 0;
  let lastTurnTokens = 0;
  let contextWindow = 0;

  for (let i = 0; i < eventsList.length; i++) {
    const e = eventsList[i];
    if (e.event_type === 'agent_start' || e.event_type === 'agent_message') {
      if (e.agent) {
        agent = e.agent;
        phase = AGENT_TO_PHASE[e.agent.toLowerCase()] || e.agent;
      }
    }
    if (e.event_type === 'token_usage' && e.metadata) {
      tokensCumulative = Math.max(tokensCumulative, Number(e.metadata.cumulative_total) || 0);
      lastTurnTokens = Number(e.metadata.total) || 0;
      if (e.metadata.context_window) {
        contextWindow = Number(e.metadata.context_window) || contextWindow;
      }
      if (e.metadata.model) model = e.metadata.model;
    }
    if (e.metadata) {
      if (e.metadata.provider) provider = e.metadata.provider;
      if (e.metadata.model) model = e.metadata.model;
      if (e.metadata.retry || e.metadata.retry_count) retries += 1;
    }
    if (typeof e.timestamp === 'number') lastEventAt = e.timestamp;
    if (typeof e.content === 'string' && e.content.trim()) {
      lastContent = e.content.split('\n')[0].slice(0, 160);
    }
  }

  return {
    agent,
    phase,
    provider,
    model,
    retries,
    lastEventAt,
    lastContent,
    isRunning: running,
    proactivity,
    tokensCumulative,
    lastTurnTokens,
    contextWindow,
  };
}

export const statusLine = derived(
  [events, isRunning, proactivityLevel],
  ([$events, $isRunning, $proactivity]) =>
    projectStatus($events, $isRunning, $proactivity)
);

/**
 * Chapter markers (focus_011 increment 3).
 *
 * The backend emits explicit 'chapter' events on pipeline phase shifts
 * (plan/build/verify/refine). Old sessions without chapter events simply
 * produce an empty list and the ToC renders nothing.
 *
 * Shape: Array<{
 *   index: number,        // position in the events[] array (for scroll-anchor)
 *   phase: string,        // plan | build | verify | refine
 *   title: string,        // human-readable chapter title
 *   agent: string,        // agent that entered this phase
 *   timestamp: number,    // unix seconds
 * }>
 */
export const chapters = derived(events, ($events) => {
  const out = [];
  for (let i = 0; i < $events.length; i++) {
    const e = $events[i];
    if (e.event_type !== 'chapter') continue;
    out.push({
      index: i,
      phase: e.metadata?.phase || 'unknown',
      title: e.content || e.metadata?.phase || 'Chapter',
      agent: e.agent || '',
      timestamp: e.timestamp || 0,
    });
  }
  return out;
});
