/**
 * Reactions (likes + dislikes) + preferences client + stores.
 * See docs/design/per_version_likes.md.
 *
 * Zero-friction (§2.0): clicks auto-apply to server; the store mirrors
 * server state. Three-way toggle per version: Neutral, Like, Dislike.
 */
import { writable, get } from 'svelte/store';

const API_BASE = '/api';

/**
 * Currently-pinned like across the running session — null when none.
 * Shape: { slug, sub_project, base_version, reason, liked_at } | null.
 * Status line reads this; heart on each task_complete compares its
 * (slug, version) against it.
 */
export const activePin = writable(null);

/**
 * Per-project reactions cache keyed by `slug::sub`. Value shape matches
 * the server's ``Reactions`` payload: { reactions: { "v1": {kind,at,reason}, ...} }.
 * Heart + dislike buttons read from here.
 */
const _reactionsCache = writable({});
export const reactionsCache = _reactionsCache;

function _key(slug, subProject) {
  return `${slug}::${subProject || ''}`;
}

function _applyReactionsToActivePin(payload) {
  const rx = payload?.reactions || {};
  const entries = Object.entries(rx);
  const liked = entries.find(([, r]) => r.kind === 'like');
  if (!liked) {
    const current = get(activePin);
    if (current && current.slug === payload.slug
        && (current.sub_project || null) === (payload.sub_project || null)) {
      activePin.set(null);
    }
    return;
  }
  const [version, reaction] = liked;
  activePin.set({
    slug: payload.slug,
    sub_project: payload.sub_project || null,
    base_version: version,
    reason: reaction.reason || null,
    liked_at: reaction.at || null,
  });
}

/**
 * Fetch the full reactions payload for a project and update the cache.
 * Always returns a payload (empty reactions dict when none).
 */
export async function fetchReactions(slug, subProject = null) {
  if (!slug) return null;
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const res = await fetch(`${API_BASE}/projects/${encodeURIComponent(slug)}/reactions${qs}`);
  if (!res.ok) throw new Error(`fetchReactions ${res.status}`);
  const payload = await res.json();
  _reactionsCache.update((m) => ({ ...m, [_key(slug, subProject)]: payload }));
  _applyReactionsToActivePin(payload);
  return payload;
}

// Legacy alias for modules still referring to fetchLike.
export const fetchLike = fetchReactions;

/**
 * Pin ``v{version}`` of ``<slug>`` as the base. Idempotent.
 * Optional ``reason`` attaches a short memo (long-press affordance).
 */
export async function pinLike(slug, version, subProject = null, reason = null) {
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const body = reason ? JSON.stringify({ reason }) : '{}';
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(slug)}/versions/${version}/like${qs}`,
    { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body },
  );
  if (!res.ok) throw new Error(`pinLike ${res.status}`);
  return await fetchReactions(slug, subProject);
}

/**
 * Mark ``v{version}`` as disliked. Multiple dislikes per project OK.
 * Optional ``reason`` attaches a short memo (long-press affordance).
 */
export async function pinDislike(slug, version, subProject = null, reason = null) {
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const body = reason ? JSON.stringify({ reason }) : '{}';
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(slug)}/versions/${version}/dislike${qs}`,
    { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body },
  );
  if (!res.ok) throw new Error(`pinDislike ${res.status}`);
  return await fetchReactions(slug, subProject);
}

/**
 * Update just the memo on whichever reaction currently sits on
 * ``v{version}``. Re-pinning with reason is easier than a PATCH since
 * the backend is idempotent; pick like or dislike based on the current
 * cached reaction kind.
 */
export async function setReactionMemo(slug, version, subProject, reason) {
  const kind = reactionKind(slug, subProject, version);
  if (kind === 'like') {
    return pinLike(slug, version, subProject, reason);
  }
  if (kind === 'dislike') {
    return pinDislike(slug, version, subProject, reason);
  }
  return null;  // can't memo a Neutral version
}

/**
 * Clear whatever reaction is on ``v{version}`` (return to Neutral).
 * Idempotent. Covers both directions — don't pair with an unpinLike
 * call.
 */
export async function clearReaction(slug, version, subProject = null) {
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(slug)}/versions/${version}/reaction${qs}`,
    { method: 'DELETE' },
  );
  if (!res.ok) throw new Error(`clearReaction ${res.status}`);
  return await fetchReactions(slug, subProject);
}

// Legacy alias matching the old likes-only API so existing imports
// don't break. Prefer ``clearReaction`` in new code.
export async function unpinLike(slug, version, subProject = null) {
  return clearReaction(slug, version, subProject);
}

/**
 * Return the cached reaction kind for a specific version:
 *   'like' | 'dislike' | null (neutral / unknown).
 */
export function reactionKind(slug, subProject, version) {
  const map = get(_reactionsCache);
  const payload = map[_key(slug, subProject)];
  const r = payload?.reactions?.[`v${version}`];
  return r?.kind || null;
}

// --- coder-free sweeps (design §2.6) ---

/**
 * Active sweep batches keyed by `slug::sub`. Value shape matches the
 * server's ``SweepBatch`` payload. The PipelineLog renders the grid
 * when a batch exists for the task_complete event's project.
 */
export const activeSweeps = writable({});

export async function runSweep(slug, { axis = 'palette', baseVersion, count = 12,
                                       subProject = null } = {}) {
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const body = { axis, count };
  if (baseVersion != null) body.base_version = baseVersion;
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(slug)}/sweep${qs}`,
    { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body) },
  );
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`runSweep ${res.status} ${detail}`);
  }
  const batch = await res.json();
  activeSweeps.update((m) => ({ ...m, [_key(slug, subProject)]: batch }));
  return batch;
}

export async function promoteSweepVariant(slug, batchId, variantVersion,
                                          subProject = null) {
  const qs = subProject ? `?sub_project=${encodeURIComponent(subProject)}` : '';
  const res = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(slug)}/sweeps/${encodeURIComponent(batchId)}/variants/${variantVersion}/promote${qs}`,
    { method: 'POST' },
  );
  if (!res.ok) throw new Error(`promoteSweepVariant ${res.status}`);
  const result = await res.json();
  // Promotion creates a new pinned version — refresh reactions so the
  // heart on the new version renders as pinned.
  await fetchReactions(slug, subProject);
  // Clear the sweep grid for this project (user has chosen).
  activeSweeps.update((m) => {
    const next = { ...m };
    delete next[_key(slug, subProject)];
    return next;
  });
  return result;
}

export function dismissSweep(slug, subProject = null) {
  activeSweeps.update((m) => {
    const next = { ...m };
    delete next[_key(slug, subProject)];
    return next;
  });
}
