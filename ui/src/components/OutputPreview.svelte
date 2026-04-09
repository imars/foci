<script>
  import { untrack } from 'svelte';
  import { events, latestOutput, sidebarOpen, proactivityLevel } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';

  const proactivityColors = ['var(--text-muted)', 'var(--warning)', 'var(--agent-loki)'];

  let iframeKey = $state(0);
  let prevVersion = null;
  let galleryEl = $state(null);
  let isDragging = $state(false);
  let dragStartY = 0;
  let scrollStartY = 0;

  function reload() {
    iframeKey++;
  }

  function toggle() {
    sidebarOpen.update((v) => !v);
  }

  function selectOutput(output) {
    latestOutput.set(output);
    sidebarOpen.set(true);
  }

  // Drag-to-scroll handlers
  let pendingDrag = false;

  function startDrag(e) {
    pendingDrag = true;
    isDragging = false;
    dragStartY = e.clientY;
    scrollStartY = galleryEl?.scrollTop ?? 0;
  }

  function onDrag(e) {
    if (!pendingDrag || !galleryEl) return;
    const dy = dragStartY - e.clientY;
    if (!isDragging && Math.abs(dy) > 3) {
      isDragging = true;
      galleryEl.setPointerCapture(e.pointerId);
    }
    if (isDragging) {
      galleryEl.scrollTop = scrollStartY + dy;
    }
  }

  function endDrag(e) {
    pendingDrag = false;
    if (isDragging) {
      galleryEl?.releasePointerCapture(e.pointerId);
    }
    isDragging = false;
  }

  // Auto-reload when version changes
  $effect(() => {
    const v = $latestOutput?.version;
    if (v && v !== prevVersion) {
      prevVersion = v;
      untrack(() => iframeKey++);
    }
  });

  // Derive all previewable outputs (latest version per slug)
  // Skip validation and inline artifacts — only show files that can be previewed
  const allOutputs = $derived.by(() => {
    const bySlug = {};
    for (const e of $events) {
      if (e.event_type === 'output_written' && e.metadata) {
        const artType = e.metadata.artifact_type || 'file';
        if (artType === 'validation') continue;  // Skip tester validation cards
        const key = `${e.metadata.task_slug}-${e.agent || 'coder'}`;
        bySlug[key] = {
          slug: e.metadata.task_slug,
          filename: e.metadata.filename,
          version: e.metadata.version,
          artifactType: artType,
          artifactContent: e.metadata.artifact_content || null,
          agent: e.agent || 'coder',
        };
      }
    }
    return Object.values(bySlug);
  });

  const previewUrl = $derived(
    $latestOutput
      ? getOutputUrl(`${$latestOutput.slug}/${$latestOutput.filename}`) + `?v=${iframeKey}`
      : null
  );
</script>

<div class="flex flex-col shrink-0 border-l border-[var(--border)] relative">
  <!-- Header tab — always visible, aligns with main header -->
  <button
    onclick={toggle}
    class="flex items-center gap-2 px-4 py-2 border-b border-[var(--border)] bg-[var(--bg-secondary)] shrink-0 cursor-pointer transition-colors text-left hover:opacity-80 box-border"
    style="color: {$sidebarOpen ? proactivityColors[$proactivityLevel] : 'var(--text-muted)'}; opacity: {$sidebarOpen ? 0.5 : 1}"
  >
    <span class="text-base font-bold whitespace-nowrap leading-none">Preview</span>
    {#if $sidebarOpen && $latestOutput}
      <a
        href={previewUrl}
        target="_blank"
        class="inline-flex items-center px-1.5 rounded text-[10px] font-bold bg-[var(--accent-dim)] text-[var(--accent)] leading-none hover:underline"
        title="Open in new tab"
        onclick={(e) => e.stopPropagation()}
      >
        v{$latestOutput.version} &#8599;
      </a>
      <div class="flex-1"></div>
      <button
        onclick={(e) => { e.stopPropagation(); reload(); }}
        class="text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors leading-none"
        title="Reload preview"
      >
        &#8635;
      </button>
    {/if}
  </button>

  <!-- Thumbnail gallery — visible when panel is closed -->
  {#if allOutputs.length > 0}
    <div
      bind:this={galleryEl}
      class="absolute top-[41px] left-0 right-0 bottom-0 overflow-y-auto flex flex-col gap-2 p-2 cursor-grab"
      class:cursor-grabbing={isDragging}
      style="opacity: {$sidebarOpen ? 0 : 1}; pointer-events: {$sidebarOpen ? 'none' : 'auto'}; transition: opacity 0.2s ease; scrollbar-width: none;"
      onpointerdown={startDrag}
      onpointermove={onDrag}
      onpointerup={endDrag}
    >
      {#each allOutputs as output}
        <button
          onclick={() => selectOutput(output)}
          class="w-full text-left shrink-0 rounded border border-[var(--border)] overflow-hidden hover:border-[var(--accent)] transition-colors bg-[var(--bg-primary)] opacity-50 hover:opacity-100"
        >
          <div class="w-full aspect-video overflow-hidden relative">
            {#if output.artifactType === 'yaml'}
              <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                <div class="text-center">
                  <div class="text-3xl opacity-40">📋</div>
                  <div class="text-[9px] text-[var(--text-muted)] mt-1">{output.agent}</div>
                </div>
              </div>
            {:else if output.filename?.endsWith('.pdf')}
              <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                <div class="text-center">
                  <div class="text-3xl opacity-40">📄</div>
                  <div class="text-[9px] text-[var(--text-muted)] mt-1">PDF</div>
                </div>
              </div>
            {:else}
              <iframe
                src={getOutputUrl(`${output.slug}/${output.filename}`) + `?v=${output.version}`}
                class="absolute top-0 left-0 w-[400%] h-[400%] border-0 bg-white pointer-events-none"
                style="transform: scale(0.25); transform-origin: top left;"
                sandbox="allow-scripts"
                title="Preview thumbnail: {output.slug}"
                tabindex="-1"
              ></iframe>
            {/if}
          </div>
          <div class="px-2 py-1 text-[10px] text-[var(--text-muted)] truncate">
            {output.slug} <span class="text-[var(--accent)]">v{output.version}</span>
          </div>
        </button>
      {/each}
    </div>
  {/if}

  <!-- Sliding panel body -->
  <div
    class="flex-1 overflow-hidden transition-[width] duration-300 ease-in-out"
    style="width: {$sidebarOpen ? 400 : 0}px"
  >
    <div class="w-[400px] h-full">
      {#if $latestOutput?.artifactType === 'yaml' && $latestOutput?.artifactContent}
        <div class="w-full h-full overflow-auto p-4 bg-[var(--bg-primary)]">
          <div class="flex items-center gap-2 mb-3">
            <span class="text-lg">📋</span>
            <span class="text-sm font-bold text-[var(--text-primary)]">{$latestOutput.filename}</span>
            <span class="text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-dim)] text-[var(--accent)] font-bold">{$latestOutput.agent}</span>
          </div>
          <pre class="text-[12px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)]">{$latestOutput.artifactContent}</pre>
        </div>
      {:else if previewUrl}
        {#key iframeKey}
          {#if $latestOutput?.filename?.endsWith('.pdf')}
            <embed
              src={previewUrl}
              type="application/pdf"
              class="w-full h-full border-0"
              title="PDF preview"
            />
          {:else}
            <iframe
              src={previewUrl}
              class="w-full h-full border-0 bg-white"
              sandbox="allow-scripts"
              title="Latest output preview"
            ></iframe>
          {/if}
        {/key}
      {:else}
        <div class="flex items-center justify-center h-full text-[var(--text-muted)] text-sm">
          <div class="text-center space-y-2">
            <div class="text-2xl opacity-30">&#9114;</div>
            <p>No output yet</p>
          </div>
        </div>
      {/if}
    </div>
  </div>
</div>

<style>
  /* Hide scrollbar for gallery */
  .cursor-grab::-webkit-scrollbar {
    display: none;
  }
</style>
