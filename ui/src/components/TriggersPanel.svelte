<!--
  TriggersPanel — recent inbound triggers (focus_021 inc.3).

  Polls /api/triggers every 10s. Each trigger shows the source chip,
  the first line of the prompt, status, and time. Click → loads the
  spawned session.
-->
<script>
  import { onMount, onDestroy } from 'svelte';
  import { fetchTriggers } from '../lib/dashApi.js';
  import { activeSessionId } from '../lib/stores.js';

  let triggers = $state([]);
  let error = $state(null);
  let timer = null;

  async function refresh() {
    try {
      const r = await fetchTriggers(10);
      triggers = r.triggers || [];
      error = null;
    } catch (e) {
      error = e.message;
    }
  }

  onMount(() => {
    refresh();
    timer = setInterval(refresh, 10_000);
  });
  onDestroy(() => { if (timer) clearInterval(timer); });

  const SOURCE_COLOR = {
    webhook: 'var(--accent, #58a6ff)',
    email: 'var(--agent-loki, #d29922)',
    cron: 'var(--success, #3fb950)',
    manual: 'var(--text-muted, #8b949e)',
  };

  const STATUS_COLOR = {
    pending:  'var(--text-muted, #8b949e)',
    spawned:  'var(--success, #3fb950)',
    blocked:  'var(--warning, #d29922)',
    failed:   'var(--error,   #f85149)',
  };

  function timeOf(ts) {
    if (!ts) return '';
    return new Date(ts * 1000).toLocaleTimeString([], {
      hour: '2-digit', minute: '2-digit',
    });
  }

  function firstLine(text) {
    if (!text) return '';
    const line = String(text).split('\n')[0];
    return line.length > 80 ? line.slice(0, 80) + '…' : line;
  }

  function openSession(sid) {
    if (sid) activeSessionId.set(sid);
  }
</script>

<section class="triggers-panel">
  <header class="flex items-center justify-between mb-2">
    <h3 class="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
      Inbound triggers
    </h3>
    <span class="text-[10px] text-[var(--text-muted)]">
      {triggers.length}
    </span>
  </header>

  {#if error}
    <div class="text-[10px] text-[var(--error,#f85149)] mb-2" role="alert">{error}</div>
  {/if}

  {#if triggers.length === 0}
    <div class="text-[11px] text-[var(--text-muted)] italic">
      No inbound triggers yet.
    </div>
  {:else}
    <ul class="flex flex-col gap-1">
      {#each triggers as t (t.id)}
        <li
          class="trigger-row flex items-center gap-2 text-[11px] px-2 py-1
                 rounded border border-[var(--border,#30363d)]
                 bg-[var(--bg-primary,#0d1117)]
                 hover:border-[var(--accent,#58a6ff)] transition-colors
                 {t.session_id ? 'cursor-pointer' : ''}"
          onclick={() => openSession(t.session_id)}
          role={t.session_id ? 'button' : null}
          tabindex={t.session_id ? 0 : -1}
        >
          <span
            class="source-chip text-[9px] font-mono uppercase tracking-wider
                   px-1.5 py-[1px] rounded-full border"
            style="color: {SOURCE_COLOR[t.source] || 'var(--text-muted)'};
                   border-color: {SOURCE_COLOR[t.source] || 'var(--border)'}80"
          >{t.source}</span>
          <span class="flex-1 truncate">
            {t.subject || firstLine(t.prompt)}
          </span>
          <span class="text-[9px] font-mono uppercase tracking-wider shrink-0"
                style="color: {STATUS_COLOR[t.status] || 'var(--text-muted)'}">
            {t.status}
          </span>
          <span class="text-[10px] text-[var(--text-muted)] tabular-nums shrink-0">
            {timeOf(t.received_at)}
          </span>
        </li>
      {/each}
    </ul>
  {/if}
</section>

<style>
  .triggers-panel {
    padding: 10px 12px;
    border: 1px solid var(--border, #30363d);
    border-radius: 6px;
    background: var(--bg-secondary, #161b22);
  }
</style>
