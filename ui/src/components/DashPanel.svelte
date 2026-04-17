<script>
  import { onMount } from 'svelte';
  import { proactivityLevel, events, isRunning } from '../lib/stores.js';
  import { fetchAgentStatus, fetchMemoryStats, fetchTaskHistory, fetchSignals, fetchSystemHealth, fetchAgentDetail, runAnalystReport } from '../lib/dashApi.js';
  import { buildSpans, computeEta, currentAgentState } from '../lib/pipelineSpans.js';
  import PipelineGantt from './PipelineGantt.svelte';
  import AgentCard from './AgentCard.svelte';
  import TaskDrilldown from './TaskDrilldown.svelte';
  import TodoPanel from './TodoPanel.svelte';
  import ChipTray from './ChipTray.svelte';
  import TriggersPanel from './TriggersPanel.svelte';

  /** @type {{ thumbnail: boolean }} */
  let { thumbnail = false } = $props();

  let agents = $state([]);
  let memory = $state({ conversations: 0, loki_notes: 0, vector_entries: 0, last_result: null });
  let tasks = $state([]);
  let signals = $state({ signals: [], summary: { total: 0, systemic: 0, by_severity: {}, by_type: {}, by_agent: {} } });
  let health = $state(null);
  let agentDetail = $state([]);
  let isRoot = $derived($proactivityLevel >= 3);

  // Analyst state
  let analystScope = $state('full');
  let analystRunning = $state(false);
  let analystReport = $state(null);  // { report, timestamp, scope }

  // Pipeline span computation from SSE events
  let allEvents = $state([]);
  $effect(() => {
    const unsub = events.subscribe(v => { allEvents = v; });
    return unsub;
  });
  let pipelineActive = $state(false);
  $effect(() => {
    const unsub = isRunning.subscribe(v => { pipelineActive = v; });
    return unsub;
  });

  let spans = $derived(buildSpans(allEvents));
  let pipelineStart = $derived(spans.length > 0 ? spans[0].startTime : null);
  let activeState = $derived(currentAgentState(spans));
  let agentDetailMap = $derived(
    Object.fromEntries(agentDetail.map(a => [a.key, a]))
  );
  let eta = $derived(computeEta(spans, agentDetailMap));

  // Task drill-down state
  let expandedTaskId = $state(null);

  // Derived live metrics from polled data
  const failedTasks = $derived(tasks.filter(t => t.status === 'failed').length);
  const totalTasks = $derived(tasks.length);
  const failureRate = $derived(totalTasks > 0 ? Math.round((failedTasks / totalTasks) * 100) : 0);

  async function handleRunAnalyst() {
    analystRunning = true;
    try {
      analystReport = await runAnalystReport(analystScope);
    } catch (e) {
      analystReport = { report: `Error: ${e.message}`, timestamp: Date.now() / 1000, scope: analystScope };
    } finally {
      analystRunning = false;
    }
  }

  // Status dot color mapping
  const statusColors = { idle: 'var(--success)', busy: 'var(--warning)', error: 'var(--error)' };
  const severityColors = { critical: '#f85149', high: '#f0883e', medium: '#d29922', low: '#8b949e' };

  async function refreshAgents() {
    try { agents = (await fetchAgentStatus()).agents || []; } catch { /* silent */ }
  }
  async function refreshMemory() {
    try { memory = await fetchMemoryStats(); } catch { /* silent */ }
  }
  async function refreshTasks() {
    try { tasks = (await fetchTaskHistory()).tasks || []; } catch { /* silent */ }
  }
  async function refreshSignals() {
    try { signals = await fetchSignals(); } catch { /* silent */ }
  }
  async function refreshHealth() {
    try { health = await fetchSystemHealth(); } catch { /* silent */ }
  }
  async function refreshAgentDetail() {
    try { agentDetail = (await fetchAgentDetail()).agents || []; } catch { /* silent */ }
  }

  onMount(() => {
    // All data polled in every mode
    refreshAgents();
    refreshMemory();
    refreshTasks();
    refreshSignals();
    refreshHealth();
    refreshAgentDetail();

    const i1 = setInterval(refreshAgents, 3000);
    const i2 = setInterval(refreshMemory, 10000);
    const i3 = setInterval(refreshTasks, 5000);
    const i4 = setInterval(refreshSignals, 5000);
    const i5 = setInterval(refreshHealth, 8000);
    const i6 = setInterval(refreshAgentDetail, 5000);

    return () => {
      clearInterval(i1); clearInterval(i2); clearInterval(i3);
      clearInterval(i4); clearInterval(i5); clearInterval(i6);
    };
  });

  // Agent initial letter for thumbnails
  function initial(name) { return name?.[0]?.toUpperCase() || '?'; }

  // Running tasks for thumbnail view
  const runningTasks = $derived(tasks.filter(t => t.status === 'running'));

  function formatTimestamp(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }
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

    <!-- Mini health + signal indicators -->
    <div class="flex items-center gap-1.5 px-1">
      {#if isRoot}
        <span class="text-[7px] font-bold uppercase text-[#f97583]">ROOT</span>
      {/if}
      {#if signals.summary.total > 0}
        <span class="text-[7px] text-[var(--text-muted)]">{signals.summary.total} sig</span>
      {/if}
      {#if health?.cpu}
        <span class="text-[7px] text-[var(--text-muted)]">{health.cpu.utilization_pct}%</span>
      {/if}
    </div>

    <!-- Mini pipeline progress -->
    {#if pipelineActive && activeState}
      <div class="px-1">
        <div class="flex items-center gap-1 mb-0.5">
          <span class="w-1.5 h-1.5 rounded-full dash-pulse" style="background: var(--agent-{activeState.agent})"></span>
          <span class="text-[7px] font-bold capitalize" style="color: var(--agent-{activeState.agent})">{activeState.agent}</span>
        </div>
        <div class="h-1 bg-[var(--bg-primary)] rounded-full overflow-hidden border border-[var(--border-light)]">
          {#each spans as span}
            {@const totalDur = (Date.now() / 1000) - (pipelineStart || Date.now() / 1000)}
            {@const spanDur = ((span.endTime || Date.now() / 1000) - span.startTime)}
            {@const widthPct = totalDur > 0 ? (spanDur / totalDur) * 100 : 0}
            <div
              class="h-full inline-block {span.endTime === null ? 'gantt-active' : ''}"
              style="width: {widthPct}%; background: var(--agent-{span.agent}); opacity: {span.endTime === null ? 1 : 0.6};"
            ></div>
          {/each}
        </div>
      </div>
    {/if}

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

    <!-- Root mode banner (root only) -->
    {#if isRoot}
      <div class="flex items-center gap-2 px-3 py-2 rounded-lg bg-[#f9758310] border border-[#f9758340]">
        <span class="text-xs font-bold text-[#f97583] uppercase tracking-wider">Root Mode</span>
        <span class="text-[10px] text-[var(--text-muted)]">Full observability active</span>
      </div>
    {/if}

    <!-- System Health -->
    {#if health}
      <section>
        <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2">System Health</div>
        <div class="grid grid-cols-3 gap-2">
          <!-- CPU -->
          <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
            {#if health.cpu}
              {@const pct = health.cpu.utilization_pct}
              <div class="text-xl font-bold" style="color: {pct > 80 ? '#f85149' : pct > 50 ? '#d29922' : 'var(--success)'}">{pct}%</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">CPU ({health.cpu.cores} cores)</div>
            {:else}
              <div class="text-sm text-[var(--text-muted)]">--</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">CPU</div>
            {/if}
          </div>
          <!-- Memory -->
          <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
            {#if health.memory}
              {@const pct = health.memory.used_pct}
              <div class="text-xl font-bold" style="color: {pct > 80 ? '#f85149' : pct > 60 ? '#d29922' : 'var(--success)'}">{pct}%</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">Memory ({health.memory.available_gb}GB free)</div>
            {:else}
              <div class="text-sm text-[var(--text-muted)]">--</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">Memory</div>
            {/if}
          </div>
          <!-- Disk -->
          <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 text-center">
            {#if health.disk}
              {@const pct = health.disk.used_pct}
              <div class="text-xl font-bold" style="color: {pct > 90 ? '#f85149' : pct > 75 ? '#d29922' : 'var(--success)'}">{pct}%</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">Disk ({health.disk.free_gb}GB free)</div>
            {:else}
              <div class="text-sm text-[var(--text-muted)]">--</div>
              <div class="text-[9px] text-[var(--text-muted)] mt-1">Disk</div>
            {/if}
          </div>
        </div>
        <!-- Spawner -->
        {#if health.spawner}
          <div class="mt-2 bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-2 flex items-center gap-3">
            <span class="text-[10px] text-[var(--text-muted)]">Spawner:</span>
            <span class="text-[10px] text-[var(--accent)]">{health.spawner.active} active</span>
            <span class="text-[10px] text-[var(--text-muted)]">/ {health.spawner.max_in_process} in-proc, {health.spawner.max_subprocess} subprocess</span>
          </div>
        {/if}
      </section>
    {/if}

    <!-- Pipeline Gantt Chart -->
    <PipelineGantt
      {spans}
      etaSeconds={eta?.etaSeconds ?? null}
      {pipelineStart}
      isActive={pipelineActive}
      onSelectTask={(id) => { if (id) expandedTaskId = id; }}
    />

    <!-- Per-session todos (focus_011 increment 2) -->
    <TodoPanel />

    <!-- Spawn-task chips (focus_014 increment 2) -->
    <ChipTray />

    <!-- Remote triggers (focus_021 increment 3) -->
    <TriggersPanel />

    <!-- Agent Detail (always shown when data available) -->
    {#if agentDetail.length > 0}
      <section>
        <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2">Agent Detail</div>
        <div class="grid grid-cols-2 gap-2">
          {#each agentDetail as agent}
            <AgentCard
              {agent}
              currentAction={activeState?.agent === agent.key ? activeState.content : null}
              isActiveAgent={activeState?.agent === agent.key}
            />
          {/each}
        </div>
      </section>
    {:else}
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
    {/if}

    <!-- Signal Feed -->
    <section>
      <div class="flex items-center justify-between mb-2">
        <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">Signal Feed</div>
        {#if signals.summary.total > 0}
          <div class="flex items-center gap-2">
            {#each Object.entries(signals.summary.by_severity) as [sev, count]}
              <span class="text-[9px] font-semibold px-1.5 py-0.5 rounded-full"
                style="background: {severityColors[sev] || '#8b949e'}20; color: {severityColors[sev] || '#8b949e'}"
              >{sev}: {count}</span>
            {/each}
          </div>
        {/if}
      </div>
      {#if signals.signals.length > 0}
        <div class="overflow-y-auto max-h-48 border border-[var(--border)] rounded-lg">
          {#each signals.signals as sig}
            <div class="flex items-start gap-2 px-2 py-1.5 border-b border-[var(--border-light)] hover:bg-[var(--bg-tertiary)]">
              <span class="w-2 h-2 rounded-full mt-1 shrink-0"
                style="background: {severityColors[sig.severity] || '#8b949e'}"
              ></span>
              <div class="flex-1 min-w-0">
                <div class="text-[10px] text-[var(--text-primary)] truncate">{sig.title}</div>
                <div class="text-[9px] text-[var(--text-muted)]">
                  {sig.source_agent} &middot; {sig.signal_type} &middot; {formatTimestamp(sig.timestamp)}
                </div>
              </div>
              <span class="text-[8px] font-bold uppercase shrink-0"
                style="color: {severityColors[sig.severity] || '#8b949e'}"
              >{sig.severity}</span>
            </div>
          {/each}
        </div>
      {:else}
        <div class="text-xs text-[var(--text-muted)] text-center py-4 opacity-50 border border-[var(--border)] rounded-lg">No signals</div>
      {/if}
    </section>

    <!-- Analyst -->
    <section>
      <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-2" style="color: var(--agent-analyst)">Analyst</div>

      <!-- Live metrics strip -->
      <div class="grid grid-cols-4 gap-2 mb-3">
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-2 text-center">
          <div class="text-lg font-bold" style="color: {signals.summary.total > 0 ? '#d29922' : 'var(--success)'}">{signals.summary.total}</div>
          <div class="text-[8px] text-[var(--text-muted)]">Signals</div>
        </div>
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-2 text-center">
          <div class="text-lg font-bold" style="color: {signals.summary.systemic > 0 ? '#f85149' : 'var(--success)'}">{signals.summary.systemic}</div>
          <div class="text-[8px] text-[var(--text-muted)]">Systemic</div>
        </div>
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-2 text-center">
          <div class="text-lg font-bold" style="color: {failureRate > 20 ? '#f85149' : failureRate > 5 ? '#d29922' : 'var(--success)'}">{failureRate}%</div>
          <div class="text-[8px] text-[var(--text-muted)]">Fail Rate</div>
        </div>
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-2 text-center">
          <div class="text-lg font-bold" style="color: {(health?.reflections || 0) > 0 ? '#d29922' : 'var(--success)'}">{health?.reflections || 0}</div>
          <div class="text-[8px] text-[var(--text-muted)]">Patterns</div>
        </div>
      </div>

      <!-- Scope selector + run button -->
      <div class="flex items-center gap-1.5 mb-2">
        {#each ['full', 'signals', 'tasks', 'system', 'reflections'] as scope}
          <button
            onclick={() => analystScope = scope}
            class="px-2 py-1 text-[9px] rounded-md border transition-colors cursor-pointer"
            style="
              background: {analystScope === scope ? 'var(--agent-analyst)' + '20' : 'var(--bg-primary)'};
              border-color: {analystScope === scope ? 'var(--agent-analyst)' : 'var(--border)'};
              color: {analystScope === scope ? 'var(--agent-analyst)' : 'var(--text-muted)'}
            "
          >{scope}</button>
        {/each}
        <button
          onclick={handleRunAnalyst}
          disabled={analystRunning}
          class="ml-auto px-3 py-1 text-[9px] font-bold rounded-md border cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          style="background: var(--agent-analyst)20; border-color: var(--agent-analyst); color: var(--agent-analyst)"
        >
          {#if analystRunning}
            <span class="inline-block w-3 h-3 border-2 border-[var(--agent-analyst)] border-t-transparent rounded-full animate-spin"></span>
          {:else}
            Run
          {/if}
        </button>
      </div>

      <!-- Report display -->
      {#if analystReport}
        <div class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg p-3 overflow-y-auto max-h-64">
          <div class="flex items-center justify-between mb-2">
            <span class="text-[9px] font-semibold uppercase" style="color: var(--agent-analyst)">{analystReport.scope} report</span>
            <span class="text-[8px] text-[var(--text-muted)]">{formatTimestamp(analystReport.timestamp)}</span>
          </div>
          <pre class="text-[10px] text-[var(--text-secondary)] whitespace-pre-wrap font-[var(--font-mono)] leading-relaxed m-0">{analystReport.report}</pre>
        </div>
      {/if}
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
              <tr
                class="border-b border-[var(--border-light)] hover:bg-[var(--bg-tertiary)] transition-colors cursor-pointer"
                onclick={() => expandedTaskId = expandedTaskId === task.id ? null : task.id}
              >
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
              {#if expandedTaskId === task.id}
                <tr>
                  <td colspan="4" class="p-0">
                    <TaskDrilldown
                      {task}
                      {spans}
                      taskEvents={allEvents.filter(e => e.metadata?.task_id?.startsWith(task.id) || false)}
                      signals={signals.signals.filter(s => {
                        const taskSpans = spans.filter(sp => sp.metadata?.task_id?.startsWith(task.id));
                        if (taskSpans.length === 0) return false;
                        const start = taskSpans[0].startTime;
                        const end = taskSpans[taskSpans.length - 1]?.endTime || Date.now() / 1000;
                        return s.timestamp >= start && s.timestamp <= end;
                      })}
                      onclose={() => expandedTaskId = null}
                    />
                  </td>
                </tr>
              {/if}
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
