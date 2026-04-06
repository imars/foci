<script>
  import { events } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';
  import AgentBadge from './AgentBadge.svelte';
  import { tick } from 'svelte';
  import { slide } from 'svelte/transition';

  let scrollContainer = $state(null);
  let expanded = $state(new Set());

  function toggle(index) {
    if (expanded.has(index)) {
      expanded.delete(index);
    } else {
      expanded.add(index);
    }
    expanded = new Set(expanded); // trigger reactivity
  }

  function isExpanded(index) {
    return expanded.has(index);
  }

  function truncate(text, max = 80) {
    if (!text) return '';
    const first = text.split('\n')[0];
    return first.length > max ? first.slice(0, max) + '…' : first;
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
    {#each $events as event, i (i)}
      {#if event.event_type === 'agent_start'}
        <!-- Agent transition separator — always visible -->
        <div class="flex items-center gap-3 pt-3 pb-1">
          <AgentBadge agent={event.agent} />
          <div class="flex-1 h-px bg-[var(--border-light)]"></div>
          <span class="text-xs text-[var(--text-muted)] tabular-nums">
            {formatTime(event.timestamp)}
          </span>
        </div>
        {#if event.content}
          <div class="pl-1 text-sm text-[var(--text-secondary)]">
            {event.content}
          </div>
        {/if}

      {:else if event.event_type === 'agent_message'}
        <!-- Agent output — collapsible -->
        <button
          class="w-full text-left pl-1 py-1 flex items-start gap-2 cursor-pointer hover:bg-[var(--bg-tertiary)] rounded transition-colors group"
          onclick={() => toggle(i)}
        >
          <span class="text-xs text-[var(--text-muted)] mt-0.5 shrink-0 w-3 transition-transform {isExpanded(i) ? 'rotate-90' : ''}">&#9654;</span>
          {#if isExpanded(i)}
            <pre class="text-sm text-[var(--text-primary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)] flex-1">{event.content}</pre>
          {:else}
            <span class="text-sm text-[var(--text-secondary)] font-[var(--font-mono)] truncate flex-1">
              {truncate(event.content)}
            </span>
          {/if}
        </button>

      {:else if event.event_type === 'output_written'}
        <!-- Inline output preview — collapsible -->
        <div class="my-3 rounded-lg border border-[var(--border)] bg-[var(--bg-secondary)] overflow-hidden">
          <button
            class="w-full flex items-center justify-between px-3 py-2 cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
            class:border-b={isExpanded(i)}
            class:border-[var(--border-light)]={isExpanded(i)}
            onclick={() => toggle(i)}
          >
            <div class="flex items-center gap-2">
              <span class="text-xs text-[var(--text-muted)] shrink-0 w-3 transition-transform {isExpanded(i) ? 'rotate-90' : ''}">&#9654;</span>
              <AgentBadge agent="coder" />
              <span class="text-sm text-[var(--text-secondary)]">
                {event.metadata?.filename || event.content}
              </span>
            </div>
            <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold bg-[var(--accent-dim)] text-[var(--accent)]">
              v{event.metadata?.version || '?'}
            </span>
          </button>
          {#if isExpanded(i)}
            <div transition:slide={{ duration: 200 }}>
              {#if (event.metadata?.filename || event.content || '').endsWith('.html')}
                <iframe
                  src={getOutputUrl(`${event.metadata?.task_slug}/v${event.metadata?.version}/${event.metadata?.filename || event.content}`)}
                  class="w-full h-64 border-0 bg-white"
                  sandbox="allow-scripts"
                  title="Output v{event.metadata?.version}"
                ></iframe>
              {:else}
                <div class="px-3 py-2 text-sm text-[var(--text-secondary)]">
                  Output written: {event.metadata?.filename || event.content}
                </div>
              {/if}
            </div>
          {/if}
        </div>

      {:else if event.event_type === 'task_complete'}
        <!-- Task completion — always visible -->
        <div class="flex items-center gap-3 pt-4 pb-2">
          <div class="flex-1 h-px bg-[var(--border)]"></div>
          {#if event.metadata?.success}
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
        {#if event.content}
          <div class="text-sm text-[var(--text-secondary)] text-center pb-2">
            {event.content}
          </div>
        {/if}

      {:else if event.event_type === 'error'}
        <!-- Error — always visible -->
        <div class="pl-1 py-1 text-sm text-[var(--error)]">
          {event.content}
        </div>
      {/if}
    {/each}
  {/if}
</div>

<style>
  .rotate-90 {
    transform: rotate(90deg);
  }
</style>
