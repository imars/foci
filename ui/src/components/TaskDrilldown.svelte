<script>
  import GanttBar from './GanttBar.svelte';
  import { formatDuration } from '../lib/pipelineSpans.js';

  /** @type {{ task: { id: string, prompt: string, status: string, agents: string, time: string }, spans: Array, taskEvents: Array, signals: Array, onclose: () => void }} */
  let { task, spans = [], taskEvents = [], signals = [], onclose } = $props();

  const agentColors = {
    planner: 'var(--agent-planner)',
    researcher: 'var(--agent-researcher)',
    architect: 'var(--agent-architect)',
    coder: 'var(--agent-coder)',
    tester: 'var(--agent-tester)',
    executor: 'var(--agent-executor)',
    learner: 'var(--agent-learner)',
    loki: 'var(--agent-loki)',
    learner: 'var(--agent-learner)',
  };

  const severityColors = { critical: '#f85149', high: '#f0883e', medium: '#d29922', low: '#8b949e' };

  // Build steps from architect events
  let buildSteps = $derived(() => {
    const architectMsg = taskEvents.find(e => e.event_type === 'agent_message' && e.agent === 'architect');
    const stepCount = architectMsg?.metadata?.build_steps || 0;
    if (stepCount === 0) return [];

    // Find max completed step index from coder events
    let maxCompleted = -1;
    for (const evt of taskEvents) {
      if (evt.event_type === 'agent_start' && evt.agent === 'coder' && evt.metadata?.step_index !== undefined) {
        // A step is "complete" if there's a subsequent output_written or next coder step
        maxCompleted = Math.max(maxCompleted, evt.metadata.step_index);
      }
    }

    // Check if pipeline is complete
    const isComplete = taskEvents.some(e => e.event_type === 'task_complete');
    const currentStepIdx = isComplete ? stepCount : maxCompleted;

    return Array.from({ length: stepCount }, (_, i) => ({
      index: i,
      status: i < currentStepIdx ? 'complete' : i === currentStepIdx ? 'active' : 'pending',
    }));
  });

  // Output artifacts
  let outputs = $derived(
    taskEvents
      .filter(e => e.event_type === 'output_written')
      .map(e => ({
        filename: e.metadata?.filename || 'unknown',
        version: e.metadata?.version || 1,
        artifactType: e.metadata?.artifact_type || 'file',
        agent: e.agent,
        timestamp: e.timestamp,
      }))
  );

  // Mini timeline: compute total duration for proportional bars
  let timelineStart = $derived(spans.length > 0 ? spans[0].startTime : 0);
  let timelineEnd = $derived(
    spans.length > 0
      ? Math.max(...spans.map(s => s.endTime || Date.now() / 1000))
      : 0
  );
  let timelineDuration = $derived(Math.max(timelineEnd - timelineStart, 1));

  function formatTimestamp(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }
</script>

<div class="bg-[var(--bg-tertiary)] border border-[var(--border)] rounded-lg p-3 mt-1 mb-2">
  <!-- Header -->
  <div class="flex items-center justify-between mb-3">
    <div class="flex items-center gap-2">
      <span class="text-[10px] font-mono text-[var(--accent)]">{task.id}</span>
      <span class="inline-block px-1.5 py-0.5 rounded-full text-[8px] font-semibold
        {task.status === 'complete' ? 'bg-[#3fb95020] text-[var(--success)]' :
         task.status === 'running' ? 'bg-[#d2992220] text-[var(--warning)]' :
         'bg-[#f8514920] text-[var(--error)]'}"
      >{task.status}</span>
      <span class="text-[9px] text-[var(--text-muted)] font-mono">{task.time}</span>
    </div>
    <button
      onclick={onclose}
      class="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer text-sm leading-none px-1"
      title="Close"
    >&times;</button>
  </div>

  <!-- Full prompt -->
  <div class="mb-3 pl-2 border-l-2 border-[var(--accent)] text-[11px] text-[var(--text-secondary)] leading-relaxed whitespace-pre-wrap">
    {task.prompt}
  </div>

  <!-- Build steps checklist -->
  {#if buildSteps().length > 0}
    <div class="mb-3">
      <div class="text-[9px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1">Build Steps</div>
      <div class="flex flex-col gap-0.5">
        {#each buildSteps() as step}
          <div class="flex items-center gap-1.5 text-[10px]">
            {#if step.status === 'complete'}
              <span class="text-[var(--success)]">&#10003;</span>
            {:else if step.status === 'active'}
              <span class="text-[var(--warning)] dash-pulse">&#9679;</span>
            {:else}
              <span class="text-[var(--text-muted)]">&#9675;</span>
            {/if}
            <span class="{step.status === 'complete' ? 'text-[var(--text-secondary)]' : step.status === 'active' ? 'text-[var(--warning)]' : 'text-[var(--text-muted)]'}">
              Step {step.index + 1}
            </span>
          </div>
        {/each}
      </div>
    </div>
  {/if}

  <!-- Mini agent timeline -->
  {#if spans.length > 0}
    <div class="mb-3">
      <div class="text-[9px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1">Agent Timeline</div>
      <div class="relative h-4 bg-[var(--bg-primary)] rounded overflow-hidden border border-[var(--border-light)]">
        {#each spans as span}
          {@const left = ((span.startTime - timelineStart) / timelineDuration) * 100}
          {@const width = (((span.endTime || Date.now() / 1000) - span.startTime) / timelineDuration) * 100}
          <div
            class="absolute top-0 h-full rounded-sm {span.endTime === null ? 'gantt-active' : ''}"
            style="
              left: {left}%;
              width: {Math.max(width, 1)}%;
              background: {agentColors[span.agent] || 'var(--accent)'};
              opacity: {span.endTime === null ? 1 : 0.7};
            "
            title="{span.agent} — {formatDuration((span.endTime || Date.now() / 1000) - span.startTime)}"
          ></div>
        {/each}
      </div>
      <div class="flex items-center gap-2 mt-1">
        {#each spans as span}
          <span class="text-[7px] font-semibold capitalize" style="color: {agentColors[span.agent] || 'var(--text-muted)'}">
            {span.agent} {formatDuration((span.endTime || Date.now() / 1000) - span.startTime)}
          </span>
        {/each}
      </div>
    </div>
  {/if}

  <!-- Signals -->
  {#if signals.length > 0}
    <div class="mb-3">
      <div class="text-[9px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1">Signals</div>
      <div class="flex flex-col gap-0.5">
        {#each signals as sig}
          <div class="flex items-center gap-1.5 text-[10px]">
            <span class="w-1.5 h-1.5 rounded-full shrink-0" style="background: {severityColors[sig.severity] || '#8b949e'}"></span>
            <span class="text-[var(--text-secondary)] truncate">{sig.title}</span>
            <span class="text-[8px] font-bold uppercase shrink-0" style="color: {severityColors[sig.severity]}">{sig.severity}</span>
          </div>
        {/each}
      </div>
    </div>
  {/if}

  <!-- Output artifacts -->
  {#if outputs.length > 0}
    <div>
      <div class="text-[9px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1">Outputs</div>
      <div class="flex flex-wrap gap-1.5">
        {#each outputs as out}
          <div class="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[var(--bg-primary)] border border-[var(--border-light)] text-[9px]">
            <span style="color: {agentColors[out.agent] || 'var(--accent)'}">&#9632;</span>
            <span class="text-[var(--text-secondary)] font-mono">{out.filename}</span>
            <span class="text-[var(--text-muted)]">v{out.version}</span>
            <span class="text-[var(--text-muted)]">{out.artifactType}</span>
          </div>
        {/each}
      </div>
    </div>
  {/if}
</div>
