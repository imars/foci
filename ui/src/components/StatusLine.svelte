<!--
  StatusLine — compact live indicator for the active session.

  Reads exclusively from the `statusLine` derived store (see lib/stores.js),
  which projects from existing SSE-populated state. No new endpoint, no
  agent-code changes. Visible in both View and Dash modes because it mounts
  in the top-level header, above the panel split.
-->
<script>
  import { statusLine } from '../lib/stores.js';
  import { activePin, unpinLike } from '../lib/likes.js';

  async function undoPin() {
    const p = $activePin;
    if (!p) return;
    const n = parseInt((p.base_version || '').replace(/^v/, ''), 10);
    if (!n) return;
    try {
      await unpinLike(p.slug, n, p.sub_project || null);
    } catch (err) {
      console.warn('[likes] undo failed:', err);
    }
  }

  const phaseColors = {
    orchestrate: 'var(--agent-loki, #d29922)',
    plan: '#58a6ff',
    research: '#bc8cff',
    architect: '#f78166',
    build: '#3fb950',
    verify: '#f85149',
    execute: '#f0883e',
    analyse: '#79c0ff',
    learn: '#79c0ff',
    system: 'var(--text-muted, #8b949e)',
    input: 'var(--text-muted, #8b949e)',
  };

  let elapsed = $state('');
  let timer = null;

  // focus_019 inc.3 — format tokens as compact k/M + context-window fill.
  function formatTokens(n) {
    if (!n || n < 0) return '';
    if (n < 1000) return `${n}`;
    if (n < 1_000_000) return `${(n / 1000).toFixed(1)}k`;
    return `${(n / 1_000_000).toFixed(2)}M`;
  }

  function budgetColor(fill) {
    if (fill == null) return 'var(--text-muted)';
    if (fill > 0.85) return 'var(--error, #f85149)';
    if (fill > 0.50) return 'var(--warning, #d29922)';
    return 'var(--success, #3fb950)';
  }

  function formatElapsed(sec) {
    if (sec < 60) return `${Math.floor(sec)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}m${s.toString().padStart(2, '0')}s`;
  }

  $effect(() => {
    const s = $statusLine;
    if (timer) clearInterval(timer);
    if (s.isRunning && s.lastEventAt) {
      const tick = () => {
        elapsed = formatElapsed(Math.max(0, Date.now() / 1000 - s.lastEventAt));
      };
      tick();
      timer = setInterval(tick, 500);
    } else {
      elapsed = '';
    }
    return () => { if (timer) clearInterval(timer); };
  });
</script>

{#if $activePin}
  <!-- Per design §2.5: always-visible pin indicator. No dialog, no
       confirm — one-click undo via the × affordance (§2.0). -->
  <div class="pin-line flex items-center gap-2 text-[10px] font-mono whitespace-nowrap select-none">
    <span class="pin-heart" aria-label="pinned">♥</span>
    <span class="text-[var(--text-secondary)]">base: {$activePin.slug}{#if $activePin.sub_project}/{$activePin.sub_project}{/if} @ {$activePin.base_version}</span>
    {#if $activePin.reason}
      <span class="text-[var(--text-muted)]" title={$activePin.reason}>— because "{$activePin.reason.length > 60 ? $activePin.reason.slice(0, 60) + '…' : $activePin.reason}"</span>
    {/if}
    <button
      class="undo-btn text-[var(--text-muted)] hover:text-[var(--text-primary)] px-1"
      title="Undo — unpin and let the next fix turn use v_latest"
      onclick={undoPin}
    >× undo</button>
  </div>
{/if}
{#if $statusLine.agent || $statusLine.isRunning}
  <div
    class="status-line flex items-center gap-2 text-[10px] font-mono whitespace-nowrap select-none"
    title={$statusLine.lastContent || ''}
  >
    {#if $statusLine.isRunning}
      <span
        class="pulse-dot"
        style="background: {phaseColors[$statusLine.phase] || 'var(--text-muted)'}"
        aria-label="running"
      ></span>
    {:else}
      <span
        class="idle-dot"
        style="background: var(--text-muted, #8b949e)"
        aria-label="idle"
      ></span>
    {/if}

    {#if $statusLine.agent}
      <span
        class="font-semibold"
        style="color: {phaseColors[$statusLine.phase] || 'var(--text-secondary)'}"
      >{$statusLine.agent}</span>
    {:else}
      <span class="text-[var(--text-muted)]">idle</span>
    {/if}

    {#if $statusLine.phase && $statusLine.phase !== $statusLine.agent}
      <span class="text-[var(--text-muted)]">· {$statusLine.phase}</span>
    {/if}

    {#if $statusLine.provider}
      <span class="text-[var(--text-muted)]">· {$statusLine.provider}</span>
    {/if}

    {#if $statusLine.model}
      <span class="text-[var(--text-muted)]">/{$statusLine.model}</span>
    {/if}

    {#if $statusLine.retries > 0}
      <span style="color: var(--warning, #d29922)">· retry×{$statusLine.retries}</span>
    {/if}

    {#if elapsed}
      <span class="text-[var(--text-muted)]">· {elapsed}</span>
    {/if}

    {#if $statusLine.tokensCumulative > 0}
      {@const fill = $statusLine.contextWindow
        ? $statusLine.tokensCumulative / $statusLine.contextWindow
        : null}
      <span
        class="text-[var(--text-muted)]"
        title="cumulative tokens{$statusLine.contextWindow
          ? ` · ${(fill * 100).toFixed(1)}% of ${formatTokens($statusLine.contextWindow)}`
          : ''}"
      >· </span>
      <span style="color: {budgetColor(fill)}">
        {formatTokens($statusLine.tokensCumulative)}{#if fill != null}&nbsp;·&nbsp;{(fill * 100).toFixed(0)}%{/if}
      </span>
    {/if}
  </div>
{/if}

<style>
  .pulse-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    animation: pulse 1.4s ease-in-out infinite;
  }
  .idle-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    opacity: 0.5;
  }
  @keyframes pulse {
    0%, 100% { opacity: 0.45; transform: scale(0.9); }
    50%      { opacity: 1;    transform: scale(1.15); }
  }
  .pin-heart { color: #e06c75; }
  .pin-line { padding: 2px 0; }
  .undo-btn {
    border: none;
    background: transparent;
    cursor: pointer;
    font: inherit;
  }
</style>
