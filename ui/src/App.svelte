<script>
  import PipelineLog from './components/PipelineLog.svelte';
  import InputBar from './components/InputBar.svelte';
  import OutputPreview from './components/OutputPreview.svelte';
  import DetailSlider from './components/DetailSlider.svelte';
  import { submitTask, streamEvents, cancelTask } from './lib/api.js';
  import { events, currentTaskId, isRunning, latestOutput, sidebarOpen, proactivityLevel } from './lib/stores.js';

  const proactivityLabels = ['reactive', 'suggestive', 'active'];
  const proactivityColors = ['var(--text-muted)', 'var(--warning)', 'var(--agent-loki)'];

  async function cycleProactivity() {
    const next = ($proactivityLevel + 1) % 3;
    proactivityLevel.set(next);
    try {
      await fetch('/api/settings/proactivity', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ level: next }),
      });
    } catch (e) { /* silent */ }
  }

  let sseController = $state(null);

  async function handleSubmit(prompt) {
    // Keep conversation history — don't clear events between turns
    isRunning.set(true);

    // Show user's message in the chat
    events.update((prev) => [...prev, {
      event_type: 'agent_message',
      agent: 'user',
      content: prompt,
      timestamp: Date.now() / 1000,
      metadata: {},
    }]);

    try {
      const taskId = await submitTask(prompt);
      currentTaskId.set(taskId);

      sseController = streamEvents(taskId, (event) => {
        events.update((prev) => [...prev, event]);

        if (event.event_type === 'output_written' && event.metadata) {
          latestOutput.set({
            slug: event.metadata.task_slug,
            filename: event.metadata.filename,
            version: event.metadata.version,
          });
          sidebarOpen.set(true);
        }

        // Sync proactivity if Loki changed it
        if (event.metadata?.proactivity !== undefined) {
          proactivityLevel.set(event.metadata.proactivity);
        }

        if (event.event_type === 'task_complete' || event.event_type === 'error') {
          isRunning.set(false);
          sseController = null;
        }
      });
    } catch (err) {
      events.update((prev) => [
        ...prev,
        {
          event_type: 'error',
          agent: 'system',
          content: `Failed to submit task: ${err.message}`,
          timestamp: Date.now() / 1000,
          metadata: {},
        },
      ]);
      isRunning.set(false);
    }
  }

  async function handleStop() {
    // Tell the server to cancel the pipeline
    const taskId = sseController ? null : null;
    let currentId;
    currentTaskId.subscribe((v) => currentId = v)();
    if (currentId) {
      await cancelTask(currentId).catch(() => {});
    }
    // Close the SSE stream
    if (sseController) {
      sseController.close();
      sseController = null;
    }
    isRunning.set(false);
  }
</script>

<div class="flex h-screen w-screen overflow-hidden relative">
  <!-- Main panel -->
  <div class="flex-1 flex flex-col min-w-0">
    <!-- Header -->
    <header class="flex items-center justify-between px-4 py-2 border-b border-[var(--border)] bg-[var(--bg-secondary)] shrink-0">
      <div class="flex items-center gap-2">
        <button
          onclick={cycleProactivity}
          class="text-base font-bold transition-colors cursor-pointer hover:opacity-80"
          style="color: {proactivityColors[$proactivityLevel]}"
          title="{proactivityLabels[$proactivityLevel]} — click to cycle"
        >Loki</button>
        <span class="text-xs text-[var(--text-muted)]">— your foci agent</span>
      </div>
      <div class="flex items-center gap-3">
        <a
          href="/dashboard"
          target="_blank"
          class="text-[10px] text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors uppercase tracking-wider"
        >Dashboard</a>
        <DetailSlider />
        {#if !$sidebarOpen}
          <button
            onclick={() => sidebarOpen.set(true)}
            class="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
          >
            Preview
          </button>
        {/if}
      </div>
    </header>

    <!-- Pipeline log -->
    <PipelineLog />

    <!-- Input bar -->
    <InputBar onsubmit={handleSubmit} onstop={handleStop} />
  </div>

  <!-- Preview sidebar -->
  <OutputPreview />
</div>
