<script>
  import { untrack } from 'svelte';
  import { latestOutput, sidebarOpen } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';

  let iframeKey = $state(0);
  let prevVersion = null;

  function reload() {
    iframeKey++;
  }

  // Auto-reload when version changes
  $effect(() => {
    const v = $latestOutput?.version;
    if (v && v !== prevVersion) {
      prevVersion = v;
      untrack(() => iframeKey++);
    }
  });

  const previewUrl = $derived(
    $latestOutput
      ? getOutputUrl(`${$latestOutput.slug}/${$latestOutput.filename}`) + `?v=${iframeKey}`
      : null
  );
</script>

{#if $sidebarOpen}
  <aside class="w-[400px] min-w-[320px] border-l border-[var(--border)] bg-[var(--bg-secondary)] flex flex-col shrink-0">
    <!-- Header -->
    <div class="flex items-center justify-between px-3 py-2 border-b border-[var(--border)]">
      <div class="flex items-center gap-2">
        <span class="text-sm font-bold text-[var(--text-secondary)]">Preview</span>
        {#if $latestOutput}
          <span class="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-bold bg-[var(--accent-dim)] text-[var(--accent)]">
            v{$latestOutput.version}
          </span>
        {/if}
      </div>
      <div class="flex items-center gap-1">
        {#if $latestOutput}
          <button
            onclick={reload}
            class="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
            title="Reload preview"
          >
            &#8635;
          </button>
        {/if}
        <button
          onclick={() => sidebarOpen.set(false)}
          class="p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
          title="Close preview"
        >
          &#10005;
        </button>
      </div>
    </div>

    <!-- Content -->
    <div class="flex-1 overflow-hidden">
      {#if previewUrl}
        {#key iframeKey}
          <iframe
            src={previewUrl}
            class="w-full h-full border-0 bg-white"
            sandbox="allow-scripts"
            title="Latest output preview"
          ></iframe>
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
  </aside>
{:else}
  <button
    onclick={() => sidebarOpen.set(true)}
    class="absolute top-3 right-3 px-2 py-1 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] border border-[var(--border)] rounded bg-[var(--bg-secondary)] transition-colors z-10"
    title="Show preview"
  >
    Preview &#9654;
  </button>
{/if}
