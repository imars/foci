<script>
  import PipelineLog from './components/PipelineLog.svelte';
  import InputBar from './components/InputBar.svelte';
  import OutputPreview from './components/OutputPreview.svelte';
  import DetailSlider from './components/DetailSlider.svelte';
  import { submitTask, streamEvents, cancelTask } from './lib/api.js';
  import { events, currentTaskId, isRunning, latestOutput, sidebarOpen } from './lib/stores.js';

  let sseController = $state(null);

  async function handleSubmit(prompt) {
    events.set([]);
    latestOutput.set(null);
    isRunning.set(true);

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
        <span class="text-base font-bold text-[var(--text-primary)]">Loki</span>
        <span class="text-xs text-[var(--text-muted)]">— your foci agent</span>
      </div>
      <div class="flex items-center gap-3">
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
