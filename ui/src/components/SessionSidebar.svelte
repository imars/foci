<script>
  import { sessions, activeSessionId, sessionSidebarState, sessionStates, isRunning, pinnedSessions } from '../lib/stores.js';
  import { switchSession, createSession, deleteSession, reorderSessions, getGreekLetter, togglePin, renameSession } from '../lib/sessionManager.js';

  const widths = { closed: 0, narrow: 40, wide: 200 };
  let width = $derived(widths[$sessionSidebarState] || 0);
  let isWide = $derived($sessionSidebarState === 'wide');

  // Search filter
  let searchQuery = $state('');
  let filteredSessions = $derived(
    searchQuery.trim()
      ? $sessions.filter(s => (s.title || '').toLowerCase().includes(searchQuery.trim().toLowerCase()))
      : $sessions
  );

  // Long-press delete: armed session ID (null = none armed)
  let deleteArmedId = $state(null);
  let longPressTimer = null;
  let didLongPress = false;

  // Rename state
  let renamingId = $state(null);
  let renameValue = $state('');

  function commitRename(sessionId) {
    if (renamingId !== sessionId) return;
    const trimmed = renameValue.trim();
    renamingId = null;
    if (trimmed) renameSession(sessionId, trimmed);
  }

  // Double-tap detection for pin toggle
  let lastTapTime = 0;
  let lastTapId = null;
  const DOUBLE_TAP_MS = 350;

  // Track which zone was pressed: 'letter' or 'title'
  let pressZone = null;

  function onPointerDown(sessionId, zone = 'letter') {
    didLongPress = false;
    pressZone = zone;
    longPressTimer = setTimeout(() => {
      didLongPress = true;
      if (isWide && zone === 'title') {
        // Wide mode, title zone — enter rename
        renamingId = sessionId;
        const session = $sessions.find(s => s.id === sessionId);
        renameValue = session?.title || '';
      } else {
        // Letter zone or narrow mode — arm delete
        deleteArmedId = deleteArmedId === sessionId ? null : sessionId;
      }
    }, 500);
  }

  function onPointerUp(sessionId) {
    clearTimeout(longPressTimer);
    if (didLongPress) {
      didLongPress = false;
      return;
    }
    if (renamingId) return; // Don't switch while renaming

    // Double-tap detection
    const now = Date.now();
    if (lastTapId === sessionId && now - lastTapTime < DOUBLE_TAP_MS) {
      lastTapId = null;
      lastTapTime = 0;
      togglePin(sessionId);
      return;
    }
    lastTapId = sessionId;
    lastTapTime = now;

    // Normal click
    if (deleteArmedId === sessionId) {
      deleteArmedId = null;
      deleteSession(sessionId);
    } else {
      deleteArmedId = null;
      switchSession(sessionId);
    }
  }

  function onPointerLeave() {
    clearTimeout(longPressTimer);
  }

  // Drag-and-drop reordering
  let draggedId = $state(null);
  let dropTargetId = $state(null);

  function onDragStart(e, sessionId) {
    clearTimeout(longPressTimer);
    draggedId = sessionId;
    e.dataTransfer.effectAllowed = 'move';
  }

  function onDragOver(e, sessionId) {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    dropTargetId = sessionId;
  }

  function onDrop(e, sessionId) {
    e.preventDefault();
    if (draggedId && draggedId !== sessionId) {
      const list = $sessions;
      const fromIndex = list.findIndex(s => s.id === draggedId);
      const toIndex = list.findIndex(s => s.id === sessionId);
      if (fromIndex !== -1 && toIndex !== -1) {
        reorderSessions(fromIndex, toIndex);
      }
    }
    draggedId = null;
    dropTargetId = null;
  }

  function onDragEnd() {
    draggedId = null;
    dropTargetId = null;
  }

  /** Svelte action: auto-focus and select input on mount */
  function focusOnMount(node) {
    node.focus();
    node.select();
  }
</script>

<div
  class="flex flex-col shrink-0 border-r border-[var(--border)] bg-[var(--bg-secondary)] relative transition-[width] duration-300 ease-in-out overflow-hidden"
  style="width: {width}px"
>
  <div class="w-[200px] h-full flex flex-col">
    <!-- Top bar: + button (narrow) / search input (wide) -->
    {#if isWide}
      <div class="flex items-center px-2 py-1 border-b border-[var(--border)] shrink-0">
        <span class="w-8 text-center text-base shrink-0 text-[var(--text-muted)]">⌕</span>
        <input
          type="text"
          bind:value={searchQuery}
          placeholder="Search sessions..."
          class="flex-1 bg-transparent text-xs text-[var(--text-secondary)] placeholder-[var(--text-muted)] outline-none border-none min-w-0"
        />
      </div>
    {:else}
      <button
        onclick={() => createSession()}
        class="flex items-center gap-2 px-2 py-2 min-h-[41px] border-b border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--accent)] transition-all duration-300 ease-in-out cursor-pointer shrink-0"
        title="New session"
      >
        <span class="w-8 text-center text-base shrink-0">+</span>
      </button>
    {/if}

    <!-- Session list -->
    <div class="flex-1 overflow-y-auto">
      {#each filteredSessions as session (session.id)}
        {@const isActive = session.id === $activeSessionId}
        {@const isArmed = session.id === deleteArmedId}
        {@const isPinned = $pinnedSessions.has(session.id)}
        {@const sState = $sessionStates[session.id]}
        {@const isSessionRunning = isActive ? $isRunning : sState?.isRunning}
        {@const needsAttention = sState?.needsAttention && !isActive}
        <div
          draggable="true"
          ondragstart={(e) => onDragStart(e, session.id)}
          ondragover={(e) => onDragOver(e, session.id)}
          ondrop={(e) => onDrop(e, session.id)}
          ondragend={onDragEnd}
          onpointerup={() => onPointerUp(session.id)}
          onpointerleave={onPointerLeave}
          oncontextmenu={(e) => e.preventDefault()}
          role="button"
          tabindex="0"
          class="w-full flex items-center gap-2 px-2 {isWide ? 'py-0' : 'py-2'} transition-all duration-300 ease-in-out cursor-pointer relative
                 {draggedId === session.id ? 'opacity-30' : ''}
                 {dropTargetId === session.id && draggedId !== session.id ? 'border-t-2 !border-t-[var(--accent)]' : ''}
                 {isArmed
                   ? 'bg-red-900/30 border-l-2 border-red-500'
                   : isActive
                     ? 'bg-[var(--bg-tertiary)] border-l-2 border-[var(--accent)]'
                     : isPinned
                       ? 'border-l-2 border-[var(--pinned)] hover:bg-[var(--bg-primary)]'
                       : 'border-l-2 border-transparent hover:bg-[var(--bg-primary)]'}"
          title={isArmed ? 'Click to delete' : isPinned ? `📌 ${session.title || `Session ${getGreekLetter(session.index)}`}` : session.title || `Session ${getGreekLetter(session.index)}`}
        >
          <!-- Greek letter — long-press here = arm delete -->
          <span
            onpointerdown={() => onPointerDown(session.id, 'letter')}
            class="w-8 text-center text-lg shrink-0 select-none {isSessionRunning ? 'session-pulse' : ''} {isPinned && !isArmed ? 'pinned-glow' : ''}"
            style="font-family: 'Times New Roman', 'Georgia', serif; color: {isArmed ? '#f85149' : isPinned ? 'var(--pinned)' : isActive ? 'var(--accent)' : 'var(--text-secondary)'}"
          >{isArmed ? '×' : getGreekLetter(session.index)}</span>
          {#if needsAttention}
            <span class="attention-dot"></span>
          {/if}
          {#if isWide}
            {#if renamingId === session.id}
              <!-- Rename input -->
              <input
                type="text"
                bind:value={renameValue}
                onblur={() => commitRename(session.id)}
                onkeydown={(e) => { if (e.key === 'Enter') e.target.blur(); if (e.key === 'Escape') { renamingId = null; } }}
                class="flex-1 bg-transparent text-xs text-[var(--text-primary)] outline-none border-b border-[var(--accent)] min-w-0"
                use:focusOnMount
              />
            {:else}
              <!-- Title — long-press here = rename -->
              <span
                onpointerdown={() => onPointerDown(session.id, 'title')}
                class="flex-1 text-xs truncate {isArmed ? 'text-red-400' : isActive ? 'text-[var(--text-primary)]' : isPinned ? 'text-[var(--pinned-text)]' : 'text-[var(--text-secondary)]'}"
              >
                {isArmed ? 'Click to delete' : session.title || 'New session'}
              </span>
            {/if}
          {:else}
            <!-- Narrow mode — whole row long-press = delete -->
            <span
              onpointerdown={() => onPointerDown(session.id, 'letter')}
              class="absolute inset-0"
              style="pointer-events: auto;"
            ></span>
          {/if}
        </div>
      {/each}
    </div>
  </div>
</div>
