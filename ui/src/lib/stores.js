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
export const sidebarOpen = writable(true);
