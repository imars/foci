<script>
  import { sessions, activeSessionId, sessionSidebarState } from '../lib/stores.js';
  import { switchSession, createSession, getGreekLetter } from '../lib/sessionManager.js';

  const widths = { closed: 0, narrow: 40, wide: 200 };
  let width = $derived(widths[$sessionSidebarState] || 0);
  let isWide = $derived($sessionSidebarState === 'wide');
</script>

<div
  class="flex flex-col shrink-0 border-r border-[var(--border)] bg-[var(--bg-secondary)] relative transition-[width] duration-300 ease-in-out overflow-hidden"
  style="width: {width}px"
>
  <div class="w-[200px] h-full flex flex-col">
    <!-- New session button -->
    <button
      onclick={() => createSession()}
      class="flex items-center gap-2 px-2 py-2.5 border-b border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--accent)] transition-colors cursor-pointer shrink-0"
      title="New session"
    >
      <span class="w-8 text-center text-base shrink-0">+</span>
      {#if isWide}
        <span class="text-xs truncate">New session</span>
      {/if}
    </button>

    <!-- Session list -->
    <div class="flex-1 overflow-y-auto">
      {#each $sessions as session (session.id)}
        {@const isActive = session.id === $activeSessionId}
        <button
          onclick={() => switchSession(session.id)}
          class="w-full flex items-center gap-2 px-2 py-2 transition-colors cursor-pointer
                 {isActive ? 'bg-[var(--bg-tertiary)] border-l-2 border-[var(--accent)]' : 'border-l-2 border-transparent hover:bg-[var(--bg-primary)]'}"
          title={session.title || `Session ${getGreekLetter(session.index)}`}
        >
          <span
            class="w-8 text-center text-lg shrink-0 select-none"
            style="font-family: 'Times New Roman', 'Georgia', serif; color: {isActive ? 'var(--accent)' : 'var(--text-secondary)'}"
          >{getGreekLetter(session.index)}</span>
          {#if isWide}
            <span class="text-xs truncate {isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)]'}">
              {session.title || 'New session'}
            </span>
          {/if}
        </button>
      {/each}
    </div>
  </div>
</div>
