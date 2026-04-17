<!--
  ChipTray — spawn-task chips for the active session (focus_014 inc.2).

  Pending chips render as compact cards with Accept / Dismiss buttons.
  Accept spins a worktree-isolated session via the backend; dismissal
  is a first-class event (signal bus), not a DOM-only discard. Completed
  chips stay visible for audit.
-->
<script>
  import { activeSessionId } from '../lib/stores.js';
  import {
    fetchSessionChips,
    dismissSessionChip,
    acceptSessionChip,
  } from '../lib/api.js';

  let chips = $state([]);
  let busyId = $state(null);
  let error = $state(null);

  async function refresh(sessionId) {
    if (!sessionId) { chips = []; return; }
    try {
      chips = await fetchSessionChips(sessionId);
    } catch (e) {
      error = e.message;
      chips = [];
    }
  }

  $effect(() => {
    refresh($activeSessionId);
  });

  async function accept(chip) {
    busyId = chip.id;
    error = null;
    try {
      const updated = await acceptSessionChip($activeSessionId, chip.id);
      chips = chips.map(c => c.id === chip.id ? updated : c);
    } catch (e) {
      error = e.message;
    } finally {
      busyId = null;
    }
  }

  async function dismiss(chip) {
    busyId = chip.id;
    error = null;
    try {
      const updated = await dismissSessionChip($activeSessionId, chip.id);
      chips = chips.map(c => c.id === chip.id ? updated : c);
    } catch (e) {
      error = e.message;
    } finally {
      busyId = null;
    }
  }

  const STATUS_COLOR = {
    pending:   'var(--warning, #d29922)',
    accepted:  'var(--success, #3fb950)',
    dismissed: 'var(--text-muted, #8b949e)',
    completed: 'var(--accent, #58a6ff)',
  };
</script>

<section class="chip-tray">
  <header class="flex items-center justify-between mb-2">
    <h3 class="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
      Side tasks
    </h3>
    <span class="text-[10px] text-[var(--text-muted)]">
      {chips.filter(c => c.status === 'pending').length} pending · {chips.length} total
    </span>
  </header>

  {#if error}
    <div class="text-[10px] text-[var(--error, #f85149)] mb-2" role="alert">
      {error}
    </div>
  {/if}

  {#if !$activeSessionId}
    <div class="text-[11px] text-[var(--text-muted)] italic">No active session.</div>
  {:else if chips.length === 0}
    <div class="text-[11px] text-[var(--text-muted)] italic">
      No chips yet — Analyst hasn't proposed any out-of-scope tasks for this session.
    </div>
  {:else}
    <ul class="flex flex-col gap-2">
      {#each chips as chip (chip.id)}
        <li class="chip-card">
          <div class="flex items-center justify-between mb-1">
            <span class="chip-title">{chip.title}</span>
            <span
              class="chip-status"
              style="color: {STATUS_COLOR[chip.status] || 'var(--text-muted)'}"
            >{chip.status}</span>
          </div>

          {#if chip.tldr}
            <div class="chip-tldr">{chip.tldr}</div>
          {/if}

          {#if chip.status === 'accepted' && chip.accepted_branch}
            <div class="chip-meta">
              ↳ branch <code>{chip.accepted_branch}</code>
              {#if chip.accepted_session_id}
                · session <code>{chip.accepted_session_id}</code>
              {/if}
            </div>
          {/if}

          {#if chip.status === 'pending'}
            <div class="flex items-center gap-1 mt-1">
              <button
                onclick={() => accept(chip)}
                disabled={busyId === chip.id}
                class="chip-btn-accept"
              >{busyId === chip.id ? '…' : 'Accept'}</button>
              <button
                onclick={() => dismiss(chip)}
                disabled={busyId === chip.id}
                class="chip-btn-dismiss"
              >Dismiss</button>
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</section>

<style>
  .chip-tray {
    padding: 10px 12px;
    border: 1px solid var(--border, #30363d);
    border-radius: 6px;
    background: var(--bg-secondary, #161b22);
  }
  .chip-card {
    padding: 8px 10px;
    border: 1px solid var(--border, #30363d);
    border-radius: 4px;
    background: var(--bg-primary, #0d1117);
  }
  .chip-title {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-primary, #c9d1d9);
  }
  .chip-status {
    font-size: 9px;
    font-family: ui-monospace, monospace;
    text-transform: uppercase;
  }
  .chip-tldr {
    font-size: 10px;
    color: var(--text-secondary, #8b949e);
    margin-bottom: 4px;
  }
  .chip-meta {
    font-size: 9px;
    color: var(--text-muted, #6e7681);
  }
  .chip-meta code {
    background: var(--bg-secondary, #161b22);
    padding: 1px 4px;
    border-radius: 3px;
    font-family: ui-monospace, monospace;
  }
  .chip-btn-accept {
    padding: 2px 8px;
    font-size: 10px;
    font-weight: 600;
    border-radius: 3px;
    background: var(--success, #3fb950);
    color: white;
  }
  .chip-btn-accept:disabled { opacity: 0.5; }
  .chip-btn-dismiss {
    padding: 2px 8px;
    font-size: 10px;
    border-radius: 3px;
    border: 1px solid var(--border, #30363d);
    color: var(--text-secondary, #8b949e);
    background: transparent;
  }
  .chip-btn-dismiss:disabled { opacity: 0.5; }
</style>
