<script>
  /** @type {{ agent: { name: string, key: string, role: string, color: string, status: string, tasks: number, failed: number, avg_duration_s: number, signals: number, critical_signals: number }, currentAction: string|null, isActiveAgent: boolean }} */
  let { agent, currentAction = null, isActiveAgent = false } = $props();

  const statusColors = { idle: 'var(--success)', busy: 'var(--warning)', error: 'var(--error)' };

  // Track previous active state for complete-flash
  let wasActive = $state(false);
  let showCompleteFlash = $state(false);

  $effect(() => {
    if (wasActive && !isActiveAgent) {
      showCompleteFlash = true;
      const timer = setTimeout(() => { showCompleteFlash = false; }, 600);
      return () => clearTimeout(timer);
    }
    wasActive = isActiveAgent;
  });

  let cardState = $derived(
    agent.status === 'error' ? 'error' :
    isActiveAgent ? 'active' :
    'idle'
  );
</script>

<div
  class="rounded-lg p-3 flex flex-col gap-1 transition-all duration-400
    {cardState === 'error' ? 'agent-error' : ''}
    {showCompleteFlash ? 'agent-complete-flash' : ''}"
  style="
    background: {cardState === 'active'
      ? `color-mix(in srgb, ${agent.color} 8%, var(--bg-primary))`
      : cardState === 'error'
      ? 'color-mix(in srgb, var(--error) 8%, var(--bg-primary))'
      : 'var(--bg-primary)'};
    border: 1px solid {cardState === 'active'
      ? `color-mix(in srgb, ${agent.color} 50%, transparent)`
      : cardState === 'error'
      ? 'var(--error)'
      : 'var(--border)'};
    box-shadow: {cardState === 'active'
      ? `0 0 12px color-mix(in srgb, ${agent.color} 20%, transparent)`
      : 'none'};
  "
>
  <div class="flex items-center justify-between">
    <span
      class="text-xs font-semibold transition-opacity duration-400"
      style="color: {agent.color}; opacity: {cardState === 'idle' ? 0.5 : 1}"
    >{agent.name}</span>
    <div class="flex items-center gap-1.5">
      {#if agent.critical_signals > 0}
        <span class="w-2 h-2 rounded-full bg-[#f85149]" title="{agent.critical_signals} critical signals"></span>
      {/if}
      <span
        class="w-2 h-2 rounded-full {isActiveAgent ? 'dash-pulse' : ''}"
        style="
          background: {statusColors[agent.status] || 'var(--text-muted)'};
          box-shadow: {isActiveAgent ? `0 0 6px ${agent.color}60` : 'none'};
        "
      ></span>
    </div>
  </div>
  <div class="text-[10px] text-[var(--text-muted)]">{agent.role}</div>

  {#if isActiveAgent && currentAction}
    <div class="text-[9px] text-[var(--text-secondary)] italic truncate max-w-full" title={currentAction}>
      {currentAction.length > 60 ? currentAction.slice(0, 60) + '...' : currentAction}
    </div>
  {/if}

  <div class="text-[10px] text-[var(--accent)]">{agent.tasks} tasks &middot; {agent.failed} failed</div>
  <div class="text-[9px] text-[var(--text-muted)]">
    avg {agent.avg_duration_s}s &middot; {agent.signals} signals
  </div>
</div>
