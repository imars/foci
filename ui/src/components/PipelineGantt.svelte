<script>
  import { onMount } from 'svelte';
  import GanttBar from './GanttBar.svelte';
  import { PIPELINE_AGENTS, formatDuration } from '../lib/pipelineSpans.js';

  /** @type {{ spans: Array, etaSeconds: number|null, pipelineStart: number|null, isActive: boolean, onSelectTask: ((taskId: string) => void)|undefined }} */
  let { spans = [], etaSeconds = null, pipelineStart = null, isActive = false, onSelectTask } = $props();

  const ROW_HEIGHT = 20;
  const LABEL_WIDTH = 64;
  const PADDING_RIGHT = 40;

  const agentColors = {
    planner: 'var(--agent-planner)',
    researcher: 'var(--agent-researcher)',
    architect: 'var(--agent-architect)',
    coder: 'var(--agent-coder)',
    tester: 'var(--agent-tester)',
    executor: 'var(--agent-executor)',
    learner: 'var(--agent-learner)',
  };

  let containerEl = $state(null);
  let containerWidth = $state(400);
  let nowTime = $state(Date.now() / 1000);
  let rafId = $state(null);

  // Tick the "now" cursor
  function tick() {
    nowTime = Date.now() / 1000;
    if (isActive) {
      rafId = requestAnimationFrame(tick);
    }
  }

  $effect(() => {
    if (isActive) {
      rafId = requestAnimationFrame(tick);
    }
    return () => { if (rafId) cancelAnimationFrame(rafId); };
  });

  // Observe container width
  onMount(() => {
    if (!containerEl) return;
    const ro = new ResizeObserver(entries => {
      for (const entry of entries) {
        containerWidth = entry.contentRect.width;
      }
    });
    ro.observe(containerEl);
    return () => ro.disconnect();
  });

  // Compute timeline extents
  let totalDuration = $derived(() => {
    if (!pipelineStart) return 60;
    const elapsed = nowTime - pipelineStart;
    const projected = etaSeconds ? elapsed + etaSeconds : elapsed;
    return Math.max(projected, elapsed, 10);
  });

  let chartWidth = $derived(containerWidth - LABEL_WIDTH - 16);

  let pxPerSecond = $derived(() => {
    const dur = totalDuration();
    return dur > 0 ? Math.max(chartWidth / (dur + 5), 1) : 2;
  });

  // Time axis ticks
  let ticks = $derived(() => {
    const dur = totalDuration();
    const pps = pxPerSecond();
    // Choose tick interval: aim for ~5-8 ticks
    const intervals = [5, 10, 15, 30, 60, 120, 300, 600];
    let interval = intervals.find(i => dur / i <= 10) || 600;
    const result = [];
    for (let t = 0; t <= dur + interval; t += interval) {
      result.push({ seconds: t, x: t * pps });
    }
    return result;
  });

  // Now cursor position
  let nowX = $derived(() => {
    if (!pipelineStart) return 0;
    return (nowTime - pipelineStart) * pxPerSecond();
  });

  // ETA projection position
  let etaX = $derived(() => {
    if (!pipelineStart || !etaSeconds) return null;
    return ((nowTime - pipelineStart) + etaSeconds) * pxPerSecond();
  });

  // Auto-scroll to keep now cursor visible
  $effect(() => {
    if (!isActive || !containerEl) return;
    const scrollEl = containerEl.querySelector('.gantt-scroll');
    if (!scrollEl) return;
    const nx = nowX();
    if (nx > scrollEl.scrollLeft + chartWidth * 0.8) {
      scrollEl.scrollLeft = nx - chartWidth * 0.6;
    }
  });

  function barLabel(span) {
    if (span.stepIndex !== null && span.stepTotal !== null) {
      return `Step ${span.stepIndex + 1}/${span.stepTotal}`;
    }
    if (span.metadata?.attempt) {
      return `Attempt ${span.metadata.attempt}`;
    }
    return '';
  }
</script>

<section>
  <div class="flex items-center justify-between mb-2">
    <div class="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">Pipeline</div>
    {#if isActive && etaSeconds !== null && etaSeconds > 0}
      <div class="text-[9px] text-[var(--accent)] font-mono">
        ~{formatDuration(etaSeconds)} remaining
      </div>
    {:else if !isActive && spans.length > 0}
      <div class="text-[9px] text-[var(--text-muted)] font-mono">
        {formatDuration((spans[spans.length - 1]?.endTime || nowTime) - (pipelineStart || nowTime))} total
      </div>
    {/if}
  </div>

  <div
    bind:this={containerEl}
    class="bg-[var(--bg-primary)] border border-[var(--border)] rounded-lg overflow-hidden"
  >
    {#if spans.length === 0}
      <div class="text-xs text-[var(--text-muted)] text-center py-6 opacity-50">No active pipeline</div>
    {:else}
      <!-- Time axis -->
      <div class="flex" style="padding-left: {LABEL_WIDTH}px">
        <div class="gantt-scroll relative overflow-x-auto" style="height: {PIPELINE_AGENTS.length * ROW_HEIGHT + 24}px; width: {chartWidth}px;">
          <!-- Tick marks -->
          <div class="absolute top-0 left-0 right-0 h-4 border-b border-[var(--border-light)]">
            {#each ticks() as tick}
              <span
                class="absolute text-[7px] text-[var(--text-muted)] font-mono"
                style="left: {tick.x}px; top: 1px;"
              >{formatDuration(tick.seconds)}</span>
            {/each}
          </div>

          <!-- Swimlane rows -->
          <div class="absolute top-4 left-0 right-0" style="height: {PIPELINE_AGENTS.length * ROW_HEIGHT}px">
            {#each PIPELINE_AGENTS as agent, rowIdx}
              <div
                class="absolute left-0 right-0 border-b border-[var(--border-light)]"
                style="top: {rowIdx * ROW_HEIGHT}px; height: {ROW_HEIGHT}px;"
              >
                <!-- Bars for this agent -->
                {#each spans.filter(s => s.agent === agent) as span}
                  {@const start = (span.startTime - pipelineStart) * pxPerSecond()}
                  {@const end = span.endTime ? (span.endTime - pipelineStart) * pxPerSecond() : nowX()}
                  {@const w = Math.max(end - start, 3)}
                  <div class="absolute" style="top: 3px; height: {ROW_HEIGHT - 6}px; left: 0; right: 0;">
                    <GanttBar
                      agent={span.agent}
                      startOffset={start}
                      width={w}
                      status={span.status}
                      label={barLabel(span)}
                      isActive={span.endTime === null}
                      color={agentColors[span.agent] || 'var(--accent)'}
                      onclick={() => onSelectTask?.($state.snapshot(span).metadata?.task_id)}
                    />
                  </div>
                {/each}
              </div>
            {/each}

            <!-- Now cursor -->
            {#if isActive && pipelineStart}
              <div
                class="gantt-now-cursor absolute top-0 w-px"
                style="left: {nowX()}px; height: {PIPELINE_AGENTS.length * ROW_HEIGHT}px; border-left: 1px dashed var(--accent);"
              ></div>
            {/if}

            <!-- ETA projection zone -->
            {#if isActive && etaX() !== null && nowX() < etaX()}
              <div
                class="absolute top-0"
                style="
                  left: {nowX()}px;
                  width: {etaX() - nowX()}px;
                  height: {PIPELINE_AGENTS.length * ROW_HEIGHT}px;
                  background: color-mix(in srgb, var(--accent) 6%, transparent);
                  border-right: 1px dashed color-mix(in srgb, var(--accent) 30%, transparent);
                "
              ></div>
            {/if}
          </div>
        </div>
      </div>

      <!-- Agent labels (overlaid on left) -->
      <div class="absolute top-4 left-0" style="width: {LABEL_WIDTH}px; pointer-events: none;">
        <!-- Re-rendered via a separate absolute container so labels don't scroll -->
      </div>
    {/if}
  </div>

  <!-- Agent labels row (below the chart, always visible) -->
  {#if spans.length > 0}
    <div class="flex items-center gap-3 mt-1.5 px-1 flex-wrap">
      {#each PIPELINE_AGENTS as agent}
        {@const hasSpan = spans.some(s => s.agent === agent)}
        {@const isAgentActive = spans.some(s => s.agent === agent && s.endTime === null)}
        <div class="flex items-center gap-1" style="opacity: {hasSpan ? 1 : 0.3}">
          <span
            class="w-2 h-2 rounded-sm {isAgentActive ? 'dash-pulse' : ''}"
            style="background: {agentColors[agent] || 'var(--accent)'}"
          ></span>
          <span class="text-[8px] font-semibold capitalize {isAgentActive ? '' : 'text-[var(--text-muted)]'}"
            style="{isAgentActive ? `color: ${agentColors[agent]}` : ''}"
          >{agent}</span>
        </div>
      {/each}
    </div>
  {/if}
</section>
