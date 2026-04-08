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

/** @type {import('svelte/store').Writable<boolean>} */
export const sidebarOpen = writable(false);

/**
 * Detail level for pipeline log filtering.
 * 1 = Critical (errors + task_complete)
 * 2 = Summary (+ agent_start)
 * 3 = Normal (+ output cards)
 * 4 = Verbose (+ agent_message)
 * @type {import('svelte/store').Writable<number>}
 */
export const detailLevel = writable(4);

/**
 * Loki proactivity level.
 * 0 = Reactive (only act when asked)
 * 1 = Suggestive (suggest but don't auto-act)
 * 2 = Active (proactively dispatch agents)
 * @type {import('svelte/store').Writable<number>}
 */
export const proactivityLevel = writable(1);
