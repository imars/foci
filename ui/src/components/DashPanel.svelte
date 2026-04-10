<script>
  import { onMount } from 'svelte';
  import { fetchAgentStatus, fetchMemoryStats, fetchTaskHistory } from '../lib/dashApi.js';

  /** @type {{ thumbnail: boolean }} */
  let { thumbnail = false } = $props();

  let agents = $state([]);
  let memory = $state({ conversations: 0, loki_notes: 0, vector_entries: 0, last_result: null });
  let tasks = $state([]);

  // Status dot color mapping
  const statusColors = { idle: 'var(--success)', busy: 'var(--warning)', error: 'var(--error)' };

  async function refreshAgents() {
    try { agents = (await fetchAgentStatus()).agents || []; } catch { /* silent */ }
  }
  async function refreshMemory() {
    try { memory = await fetchMemoryStats(); } catch { /* silent */ }
  }
  async function refreshTasks() {
    try { tasks = (await fetchTaskHistory()).tasks || []; } catch { /* silent */ }
  }

  onMount(() => {
    refreshAgents();
    refreshMemory();
    refreshTasks();
    const i1 = setInterval(refreshAgents, 3000);
    const i2 = setInterval(refreshMemory, 10000);
    const i3 = setInterval(refreshTasks, 5000);
    return () => { clearInterval(i1); clearInterval(i2); clearInterval(i3); };
  });

  // Agent initial letter for thumbnails
  function initial(name) { return name?.[0]?.toUpperCase() || '?'; }

  // Running tasks for thumbnail view
  const runningTasks = $derived(tasks.filter(t => t.status === 'running'));
</script>

{#if thumbnail}
  <!-- Compact thumbnail view: agent dots + active tasks -->
  <div class="flex flex-col gap-3 p-2 h-full overflow-y-auto" style="scrollbar-width: none;">
    <!-- Agent status grid: 2x3 -->
    <div class="grid grid-cols-2 gap-1.5">
      {#each agents as agent}
        <div
          class="flex items-center gap-1 px-1 py-0.5 rounded bg-[var(--bg-primary)] border border-[var(--border)]"
          title="{agent.name} — {agent.status}"
        >
          <span
            class="w-2 h-2 rounded-full shrink-0 {agent.status === 'busy' ? 'dash-pulse' : ''}"
            style="background: {statusColors[agent.status] || 'var(--text-muted)'}"
          ></span>
          <span class="text-[8px] font-bold truncate" style="color: {agent.color}">{initial(agent.name)}</span>
        </div>
      {/each}
    </div>

    <!-- Active tasks -->
    {#if runningTasks.length > 0}
      <div class="flex flex-col gap-1">
        {#each runningTasks as task}
          <div class="px-1.5 py-1 rounded bg-[var(--bg-primary)] border border-[var(--border)]">
            <div class="text-[7px] text-[var(--warning)] font-bold uppercase">Running</div>
            <div class="text-[8px] text-[var(--text-secondary)] truncate">{task.prompt}</div>
          </div>
        {/each}
      </div>
    {:else}
      <div class="text-[8px] text-[var(--text-muted)] text-center opacity-50">No active tasks</div>
    {/if}
  </div>

{:else}
  <!-- Full dashboard view -->
  <div class="flex flex-col gap-4 p-4 h-full overflow-y-auto">

    <!-- Agent Status -->
    <section>
      <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2">Agent Status</div>
      <div class="grid grid-cols-2 gap-2">
        {#each agents as agent}
          <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 flex flex-col gap-1 hover:border-[var(--accent)] transition-colors">
            <div class="flex items-center justify-between">
              <span class="text-xs font-semibold" style="color: {agent.color}">{agent.name}</span>
              <span
                class="w-2 h-2 rounded-full {agent.status === 'busy' ? 'dash-pulse' : ''}"
                style="background: {statusColors[agent.status] || 'var(--text-muted)'}; box-shadow: 0 0 6px {statusColors[agent.status] || 'transparent'}60"
              ></span>
            </div>
            <div class="text-[10px] text-[var(--text-muted)]">{agent.role}</div>
            <div class="text-[10px] text-[var(--accent)]">{agent.tasks} tasks &middot; {agent.lastActive}</div>
          </div>
        {/each}
        {#if agents.length === 0}
          <div class="col-span-2 text-xs text-[var(--text-muted)] text-center py-4 opacity-50">Waiting for agent data...</div>
        {/if}
      </div>
    </section>

    <!-- Memory Inspector -->
    <section>
      <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2">Memory</div>
      <div class="grid grid-cols-3 gap-2">
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
          <div class="text-xl font-bold text-[var(--accent)]">{memory.conversations}</div>
          <div class="text-[9px] text-[var(--text-muted)] mt-1">Conversations</div>
        </div>
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
          <div class="text-xl font-bold text-[var(--accent)]">{memory.loki_notes}</div>
          <div class="text-[9px] text-[var(--text-muted)] mt-1">Loki Notes</div>
        </div>
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
          <div class="text-xl font-bold text-[var(--accent)]">{memory.vector_entries}</div>
          <div class="text-[9px] text-[var(--text-muted)] mt-1">Vectors</div>
        </div>
      </div>
      {#if memory.last_result}
        <div class="mt-2 bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-[11px] text-[var(--text-muted)] font-[var(--font-mono)] leading-relaxed">
          <span class="text-[var(--text-primary)] font-bold">Last Result:</span><br>
          {memory.last_result}
        </div>
      {/if}
    </section>

    <!-- Task History -->
    <section class="flex-1 min-h-0">
      <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2">Task History</div>
      <div class="overflow-y-auto border border-[var(--border)] rounded-lg">
        <table class="w-full text-[11px] border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)]">
              <th class="text-left px-2 py-1.5 text-[9px] uppercase tracking-wider text-[var(--text-muted)] font-medium">ID</th>
              <th class="text-left px-2 py-1.5 text-[9px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Prompt</th>
              <th class="text-left px-2 py-1.5 text-[9px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Status</th>
              <th class="text-left px-2 py-1.5 text-[9px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Time</th>
            </tr>
          </thead>
          <tbody>
            {#each tasks as task}
              <tr class="border-b border-[var(--border-light)] hover:bg-[var(--bg-tertiary)] transition-colors">
                <td class="px-2 py-1.5 text-[var(--accent)] font-[var(--font-mono)] text-[10px] whitespace-nowrap">{task.id}</td>
                <td class="px-2 py-1.5 text-[var(--text-secondary)] max-w-[200px] truncate">{task.prompt}</td>
                <td class="px-2 py-1.5">
                  <span class="inline-block px-1.5 py-0.5 rounded-full text-[9px] font-semibold
                    {task.status === 'complete' ? 'bg-[#3fb95020] text-[var(--success)]' :
                     task.status === 'running' ? 'bg-[#d2992220] text-[var(--warning)]' :
                     'bg-[#f8514920] text-[var(--error)]'}"
                  >{task.status}</span>
                </td>
                <td class="px-2 py-1.5 text-[var(--text-muted)] font-[var(--font-mono)] text-[10px] whitespace-nowrap">{task.time}</td>
              </tr>
            {/each}
            {#if tasks.length === 0}
              <tr>
                <td colspan="4" class="px-2 py-6 text-center text-[var(--text-muted)] opacity-50">No tasks yet</td>
              </tr>
            {/if}
          </tbody>
        </table>
      </div>
    </section>
  </div>
{/if}
