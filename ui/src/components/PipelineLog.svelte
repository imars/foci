<script>
  import { events } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';
  import AgentBadge from './AgentBadge.svelte';
  import { tick } from 'svelte';
  import { slide } from 'svelte/transition';

  let scrollContainer = $state(null);
  let expanded = $state(new Set());
  // Track which version is displayed per output group (keyed by slug)
  let outputViewVersion = $state({});

  function toggle(key) {
    if (expanded.has(key)) {
      expanded.delete(key);
    } else {
      expanded.add(key);
    }
    expanded = new Set(expanded);
  }

  function isExpanded(key) {
    return expanded.has(key);
  }

  function truncate(text, max = 80) {
    if (!text) return '';
    const first = text.split('\n')[0];
    return first.length > max ? first.slice(0, max) + '…' : first;
  }

  /**
   * Process flat events into display items.
   * Groups consecutive output_written events by slug into a single entry
   * with a versions array.
   */
  function buildDisplayItems(eventList) {
    const items = [];
    // Track output groups by slug — each slug gets one card
    const outputGroups = {};

    for (let i = 0; i < eventList.length; i++) {
      const event = eventList[i];
      if (event.event_type === 'output_written') {
        const slug = event.metadata?.task_slug || 'unknown';
        if (!outputGroups[slug]) {
          // First version for this slug — create a group entry
          const group = {
            type: 'output_group',
            slug,
            filename: event.metadata?.filename || event.content,
            versions: [event],
            key: `output-${slug}`,
          };
          outputGroups[slug] = group;
          items.push(group);
        } else {
          // Additional version — append to existing group
          outputGroups[slug].versions.push(event);
        }
      } else {
        items.push({ type: 'event', event, key: `event-${i}` });
      }
    }
    return items;
  }

  const displayItems = $derived(buildDisplayItems($events));

  function getViewVersion(slug, versions) {
    if (slug in outputViewVersion) {
      return Math.min(outputViewVersion[slug], versions.length - 1);
    }
    return versions.length - 1; // default to latest
  }

  function stepVersion(slug, versions, delta) {
    const current = getViewVersion(slug, versions);
    const next = Math.max(0, Math.min(versions.length - 1, current + delta));
    outputViewVersion = { ...outputViewVersion, [slug]: next };
  }

  // Auto-scroll to bottom on new events
  $effect(() => {
    const len = $events.length;
    if (len > 0 && scrollContainer) {
      tick().then(() => {
        scrollContainer.scrollTop = scrollContainer.scrollHeight;
      });
    }
  });

  // Auto-advance output view to latest version when new versions arrive
  $effect(() => {
    for (const item of displayItems) {
      if (item.type === 'output_group') {
        outputViewVersion = { ...outputViewVersion, [item.slug]: item.versions.length - 1 };
      }
    }
  });

  function formatTime(ts) {
    return new Date(ts * 1000).toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }
</script>

<div
  bind:this={scrollContainer}
  class="flex-1 overflow-y-auto px-4 py-3 space-y-1"
>
  {#if $events.length === 0}
    <div class="flex items-center justify-center h-full text-[var(--text-muted)]">
      <div class="text-center space-y-3">
        <div class="text-4xl opacity-30">&#9670;</div>
        <p class="text-sm">Submit a task to begin</p>
      </div>
    </div>
  {:else}
    {#each displayItems as item (item.key)}
      {#if item.type === 'output_group'}
        <!-- Grouped output card with version navigation -->
        {@const versions = item.versions}
        {@const viewIdx = getViewVersion(item.slug, versions)}
        {@const viewEvent = versions[viewIdx]}
        {@const isHtml = (item.filename || '').endsWith('.html')}
        <div class="my-3 rounded-lg border border-[var(--border)] bg-[var(--bg-secondary)] overflow-hidden">
          <button
            class="w-full flex items-center justify-between px-3 py-2 cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
            class:border-b={isExpanded(item.key)}
            class:border-[var(--border-light)]={isExpanded(item.key)}
            onclick={() => toggle(item.key)}
          >
            <div class="flex items-center gap-2">
              <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
              <AgentBadge agent="coder" />
              <span class="text-sm text-[var(--text-secondary)]">
                {item.filename}
              </span>
            </div>
            <div class="flex items-center gap-1">
              {#if versions.length > 1}
                <span class="text-[10px] text-[var(--text-muted)]">{versions.length} versions</span>
              {/if}
              <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold bg-[var(--accent-dim)] text-[var(--accent)]">
                v{viewEvent.metadata?.version || '?'}
              </span>
            </div>
          </button>
          {#if isExpanded(item.key)}
            <div transition:slide={{ duration: 200 }}>
              {#if versions.length > 1}
                <!-- Version navigation -->
                <div class="flex items-center justify-center gap-3 px-3 py-1.5 border-b border-[var(--border-light)] bg-[var(--bg-primary)]">
                  <button
                    class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                    disabled={viewIdx === 0}
                    onclick={(e) => { e.stopPropagation(); stepVersion(item.slug, versions, -1); }}
                    title="Previous version"
                  >&#9650;</button>
                  <span class="text-xs text-[var(--text-secondary)] tabular-nums">
                    v{viewEvent.metadata?.version} of {versions.length}
                  </span>
                  <button
                    class="px-1.5 py-0.5 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] disabled:opacity-20 transition-colors"
                    disabled={viewIdx === versions.length - 1}
                    onclick={(e) => { e.stopPropagation(); stepVersion(item.slug, versions, 1); }}
                    title="Next version"
                  >&#9660;</button>
                </div>
              {/if}
              {#if isHtml}
                {#key viewIdx}
                  <iframe
                    src={getOutputUrl(`${viewEvent.metadata?.task_slug}/v${viewEvent.metadata?.version}/${item.filename}`)}
                    class="w-full h-64 border-0 bg-white"
                    sandbox="allow-scripts"
                    title="Output v{viewEvent.metadata?.version}"
                  ></iframe>
                {/key}
              {:else}
                <div class="px-3 py-2 text-sm text-[var(--text-secondary)]">
                  Output written: {item.filename} ({viewEvent.metadata?.version || '?'})
                </div>
              {/if}
            </div>
          {/if}
        </div>

      {:else if item.event.event_type === 'agent_start'}
        <!-- Agent transition separator — foldable -->
        <button
          class="w-full text-left flex items-center gap-3 pt-3 pb-1 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          <AgentBadge agent={item.event.agent} />
          <div class="flex-1 h-px bg-[var(--border-light)]"></div>
          <span class="text-xs text-[var(--text-muted)] tabular-nums">
            {formatTime(item.event.timestamp)}
          </span>
        </button>
        {#if isExpanded(item.key) && item.event.content}
          <div class="pl-6 text-sm text-[var(--text-secondary)]" transition:slide={{ duration: 150 }}>
            {item.event.content}
          </div>
        {/if}

      {:else if item.event.event_type === 'agent_message'}
        <!-- Agent output — foldable -->
        <button
          class="w-full text-left pl-1 py-1 flex items-start gap-2 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-xs text-[var(--text-muted)] mt-0.5 shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          {#if isExpanded(item.key)}
            <pre class="text-sm text-[var(--text-primary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] flex-1">{item.event.content}</pre>
          {:else}
            <span class="text-sm text-[var(--text-secondary)] font-[var(--font-mono)] truncate flex-1">
              {truncate(item.event.content)}
            </span>
          {/if}
        </button>

      {:else if item.event.event_type === 'task_complete'}
        <!-- Task completion — foldable -->
        <button
          class="w-full text-left cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <div class="flex items-center gap-3 pt-4 pb-2">
            <div class="flex-1 h-px bg-[var(--border)]"></div>
            {#if item.event.metadata?.success}
              <span class="text-xs font-bold text-[var(--success)] uppercase tracking-wider">
                &#10003; Task Complete
              </span>
            {:else}
              <span class="text-xs font-bold text-[var(--error)] uppercase tracking-wider">
                &#10007; Task Failed
              </span>
            {/if}
            <div class="flex-1 h-px bg-[var(--border)]"></div>
          </div>
        </button>
        {#if isExpanded(item.key) && item.event.content}
          <div class="text-sm text-[var(--text-secondary)] text-center pb-2" transition:slide={{ duration: 150 }}>
            {item.event.content}
          </div>
        {/if}

      {:else if item.event.event_type === 'error'}
        <!-- Error — foldable -->
        <button
          class="w-full text-left pl-1 py-1 flex items-start gap-2 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors"
          onclick={() => toggle(item.key)}
        >
          <span class="text-xs text-[var(--text-muted)] mt-0.5 shrink-0 w-3 chevron" class:rotate-90={isExpanded(item.key)}>&#9654;</span>
          {#if isExpanded(item.key)}
            <pre class="text-sm text-[var(--error)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] flex-1">{item.event.content}</pre>
          {:else}
            <span class="text-sm text-[var(--error)] font-[var(--font-mono)] truncate flex-1">
              {truncate(item.event.content)}
            </span>
          {/if}
        </button>
      {/if}
    {/each}
  {/if}
</div>

<style>
  .chevron {
    transition: transform 0.15s ease;
  }
  .rotate-90 {
    transform: rotate(90deg);
  }
</style>
