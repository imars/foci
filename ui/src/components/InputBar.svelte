<script>
  import { isRunning, sessions, activeSessionId, sessionSidebarState, panelMode, sidebarOpen, activeWorkspace, workspacePickerOpen } from '../lib/stores.js';
  import { createSession, getGreekLetter } from '../lib/sessionManager.js';
  import { fetchWorkspaceUpstream, fetchWorkspaceIssues, fetchWorkspacePRs } from '../lib/api.js';
  import DetailSlider from './DetailSlider.svelte';

  // Workspace tray state
  let wsUpstream = $state(null);
  let wsIssues = $state(null);
  let wsPrs = $state(null);
  let wsLoading = $state(false);
  let wsSection = $state('none'); // 'none' | 'upstream' | 'issues' | 'prs'

  async function loadWsSection(section) {
    if (wsSection === section) { wsSection = 'none'; return; }
    wsSection = section;
    if (!$activeWorkspace) return;
    wsLoading = true;
    try {
      if (section === 'upstream') {
        wsUpstream = await fetchWorkspaceUpstream($activeWorkspace.id);
      } else if (section === 'issues') {
        wsIssues = (await fetchWorkspaceIssues($activeWorkspace.id)).issues;
      } else if (section === 'prs') {
        wsPrs = (await fetchWorkspacePRs($activeWorkspace.id)).prs;
      }
    } catch (e) {
      console.warn('[workspace tray]', e);
    } finally {
      wsLoading = false;
    }
  }

  /** @type {(prompt: string) => void} */
  let { onsubmit = () => {}, onstop = () => {} } = $props();

  let inputValue = $state('');
  let textareaEl = $state(null);
  let expanded = $state(false);

  // Session button long-press logic
  let pressTimer = $state(null);
  let longPressed = $state(false);

  // Track cycle direction: after reaching wide, clicks go back down
  const cycle = ['closed', 'narrow', 'wide', 'narrow', 'closed'];
  let cycleIndex = $state(0);

  function handlePointerDown() {
    longPressed = false;
    pressTimer = setTimeout(() => {
      longPressed = true;
      createSession();
    }, 500);
  }

  function handlePointerUp() {
    clearTimeout(pressTimer);
    if (!longPressed) {
      cycleIndex = (cycleIndex + 1) % cycle.length;
      sessionSidebarState.set(cycle[cycleIndex]);
    }
  }

  function handlePointerLeave() {
    clearTimeout(pressTimer);
  }

  // View/Dash button: click toggles mode + opens thumbnail;
  // long-press toggles full/closed; double-tap toggles full/closed
  let panelPressTimer = null;
  let panelLongPressed = false;
  let panelLastTap = 0;
  const DOUBLE_TAP_MS = 300;

  function handlePanelPointerDown() {
    panelLongPressed = false;
    panelPressTimer = setTimeout(() => {
      panelLongPressed = true;
      sidebarOpen.set($sidebarOpen === 'closed' ? 'open' : 'closed');
    }, 500);
  }

  function handlePanelPointerUp() {
    clearTimeout(panelPressTimer);
    if (panelLongPressed) return;

    const now = Date.now();
    if (now - panelLastTap < DOUBLE_TAP_MS) {
      // Double-tap: toggle full/closed
      panelLastTap = 0;
      sidebarOpen.set($sidebarOpen === 'closed' ? 'open' : 'closed');
    } else {
      // Single tap — defer to detect double-tap
      panelLastTap = now;
      setTimeout(() => {
        if (panelLastTap !== now) return; // was consumed by double-tap
        panelMode.update(m => m === 'view' ? 'dash' : 'view');
        if ($sidebarOpen === 'closed') sidebarOpen.set('thumbnail');
      }, DOUBLE_TAP_MS);
    }
  }

  function handlePanelPointerLeave() {
    clearTimeout(panelPressTimer);
  }

  // Current session's Greek letter
  let currentLetter = $derived(() => {
    const list = $sessions;
    const id = $activeSessionId;
    const session = list.find(s => s.id === id);
    return session ? getGreekLetter(session.index) : 'α';
  });

  function handleSubmit() {
    const trimmed = inputValue.trim();
    if (!trimmed) return;
    onsubmit(trimmed);
    inputValue = '';
    resetHeight();
  }

  function handleKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  }

  function autoResize() {
    if (!textareaEl) return;
    textareaEl.style.height = 'auto';
    textareaEl.style.height = Math.min(textareaEl.scrollHeight, 200) + 'px';
  }

  function resetHeight() {
    if (!textareaEl) return;
    textareaEl.style.height = 'auto';
  }

  function handleDblClick() {
    expanded = !expanded;
  }
</script>

<div
  class="border-t border-[var(--border)] bg-[var(--bg-secondary)] px-4 py-3"
  ondblclick={handleDblClick}
>
  <!-- Expandable tray — slides up above input row -->
  <div
    class="overflow-hidden transition-[max-height] duration-200 ease-in-out"
    style="max-height: {expanded ? (wsSection !== 'none' ? '220px' : ($activeWorkspace ? '80px' : '41px')) : '0px'}"
  >
    <!-- Row 1: Detail slider -->
    <div class="flex items-center gap-3 pb-2">
      <DetailSlider />
    </div>

    <!-- Row 2: Workspace quick-actions (only when bound) -->
    {#if $activeWorkspace}
      <div class="flex items-center gap-2 pb-2 text-[10px] text-[var(--text-secondary)]">
        <button
          onclick={() => workspacePickerOpen.set(true)}
          class="px-1.5 py-0.5 border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] truncate max-w-[120px]"
          title={$activeWorkspace.root}
        >📂 {$activeWorkspace.name}</button>
        <span class="text-[var(--text-muted)]">·</span>
        <button
          onclick={() => loadWsSection('upstream')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'upstream' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >upstream</button>
        <button
          onclick={() => loadWsSection('issues')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'issues' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >issues</button>
        <button
          onclick={() => loadWsSection('prs')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'prs' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >PRs</button>
        <span class="text-[var(--text-muted)]">{$activeWorkspace.default_branch}</span>
      </div>

      <!-- Expanded workspace section -->
      {#if wsSection !== 'none'}
        <div class="pb-2 text-[10px] text-[var(--text-secondary)] overflow-y-auto max-h-[140px] border-t border-[var(--border)] pt-2">
          {#if wsLoading}
            <div class="text-[var(--text-muted)]">Loading...</div>
          {:else if wsSection === 'upstream' && wsUpstream?.commits}
            {#each wsUpstream.commits.slice(0, 8) as c}
              <div class="truncate py-0.5">
                <span class="text-[var(--text-muted)]">{c.short_sha}</span> {c.subject}
              </div>
            {/each}
          {:else if wsSection === 'issues' && wsIssues}
            {#if wsIssues.length === 0}
              <div class="text-[var(--text-muted)]">No open issues</div>
            {:else}
              {#each wsIssues.slice(0, 8) as i}
                <a href={i.url} target="_blank" rel="noreferrer" class="block truncate py-0.5 hover:text-[var(--accent)]">
                  #{i.number} {i.title}
                </a>
              {/each}
            {/if}
          {:else if wsSection === 'prs' && wsPrs}
            {#if wsPrs.length === 0}
              <div class="text-[var(--text-muted)]">No open PRs</div>
            {:else}
              {#each wsPrs.slice(0, 8) as p}
                <a href={p.url} target="_blank" rel="noreferrer" class="block truncate py-0.5 hover:text-[var(--accent)]">
                  #{p.number} {p.title}
                </a>
              {/each}
            {/if}
          {/if}
        </div>
      {/if}
    {/if}
  </div>

  <!-- Input row (unchanged position) -->
  <div class="flex items-end gap-3 max-w-full">
    <!-- Session button -->
    <button
      onpointerdown={handlePointerDown}
      onpointerup={handlePointerUp}
      onpointerleave={handlePointerLeave}
      class="w-9 h-9 shrink-0 flex items-center justify-center rounded-lg bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:text-[var(--accent)] transition-colors select-none cursor-pointer"
      style="font-family: 'Times New Roman', 'Georgia', serif; font-size: 1.125rem;"
      title="Sessions (hold for new)"
    >{currentLetter()}</button>

    <!-- View / Dash toggle (click: toggle mode + open thumbnail if closed; long-press: open full) -->
    <button
      onpointerdown={handlePanelPointerDown}
      onpointerup={handlePanelPointerUp}
      onpointerleave={handlePanelPointerLeave}
      class="w-9 h-9 shrink-0 flex items-center justify-center rounded-lg bg-[var(--bg-tertiary)] text-[10px] font-bold transition-colors select-none cursor-pointer"
      style="color: {$panelMode === 'dash' ? 'var(--warning)' : 'var(--text-muted)'}"
      title="{$panelMode === 'dash' ? 'Switch to View' : 'Switch to Dash'} (hold to expand)"
    >{$panelMode === 'dash' ? 'D' : 'V'}</button>

    <div class="flex-1 relative">
      <textarea
        bind:this={textareaEl}
        bind:value={inputValue}
        onkeydown={handleKeydown}
        oninput={autoResize}
        placeholder={$isRunning ? 'Message Loki while agents work...' : 'What can I help with?'}
        rows="1"
        class="w-full bg-[var(--bg-input)] text-[var(--text-primary)] border border-[var(--border)] rounded-lg px-4 py-2.5 text-sm font-[var(--font-mono)] placeholder-[var(--text-muted)] focus:outline-none focus:border-[var(--accent)] transition-colors resize-none overflow-y-auto"
        style="max-height: 200px;"
      ></textarea>
      {#if $isRunning}
        <div class="absolute right-3 top-1/2 -translate-y-1/2">
          <div class="w-4 h-4 border-2 border-[var(--accent)] border-t-transparent rounded-full animate-spin"></div>
        </div>
      {/if}
    </div>
    {#if $isRunning}
      <button
        onclick={handleSubmit}
        disabled={!inputValue.trim()}
        class="px-4 py-2.5 bg-[var(--accent-dim)] text-[var(--accent)] text-sm font-bold rounded-lg hover:bg-[var(--accent-dim)]/80 disabled:opacity-30 disabled:cursor-not-allowed transition-opacity shrink-0"
      >
        Send
      </button>
      <button
        onclick={onstop}
        class="px-4 py-2.5 bg-[var(--error)]/20 text-[var(--error)] text-sm font-bold rounded-lg hover:bg-[var(--error)]/30 transition-opacity shrink-0"
      >
        Stop
      </button>
    {:else}
      <button
        onclick={handleSubmit}
        disabled={!inputValue.trim()}
        class="px-4 py-2.5 bg-[var(--accent-dim)] text-[var(--accent)] text-sm font-bold rounded-lg hover:bg-[var(--accent-dim)]/80 disabled:opacity-30 disabled:cursor-not-allowed transition-opacity shrink-0"
      >
        Run
      </button>
    {/if}
  </div>
</div>
