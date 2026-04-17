<script>
  import { isRunning, sessions, activeSessionId, sessionSidebarState, panelMode, sidebarOpen, activeWorkspace, workspacePickerOpen, workspaceIndexStatus } from '../lib/stores.js';
  import { createSession, getRuneLetter } from '../lib/sessionManager.js';
  import { fetchWorkspaceUpstream, fetchWorkspaceIssues, fetchWorkspacePRs, fetchWorkspaceIndexStatus, reindexWorkspace, deleteWorkspaceIndex, transcribeAudio, invokeSlashCommand } from '../lib/api.js';
  import { events } from '../lib/stores.js';
  import DetailSlider from './DetailSlider.svelte';

  // Workspace tray state
  let wsUpstream = $state(null);
  let wsIssues = $state(null);
  let wsPrs = $state(null);
  let wsSection = $state('none'); // 'none' | 'upstream' | 'issues' | 'prs'
  // wsIndexStatus lives in the shared store (workspaceIndexStatus)
  // so App.svelte can read it for the header workspace name styling.

  // Fetch index status whenever workspace changes, auto-poll while indexing
  let wsIndexPollTimer = null;
  async function refreshIndexStatus() {
    if (!$activeWorkspace) { workspaceIndexStatus.set(null); return; }
    try {
      workspaceIndexStatus.set(await fetchWorkspaceIndexStatus($activeWorkspace.id));
    } catch { workspaceIndexStatus.set(null); }
    // Auto-poll every 3s while indexing/pending
    clearTimeout(wsIndexPollTimer);
    const _is = $workspaceIndexStatus;
    if (_is &&
        (_is.status === 'indexing' || _is.status === 'pending')) {
      wsIndexPollTimer = setTimeout(refreshIndexStatus, 3000);
    }
  }
  // Kick off on workspace change
  $effect(() => {
    const ws = $activeWorkspace;
    clearTimeout(wsIndexPollTimer);
    workspaceIndexStatus.set(null);
    if (ws) refreshIndexStatus();
  });

  async function handleReindex() {
    if (!$activeWorkspace) return;
    try {
      await reindexWorkspace($activeWorkspace.id);
      refreshIndexStatus();
    } catch (e) { console.warn('[workspace] reindex failed:', e); }
  }

  async function handleDeleteIndex() {
    if (!$activeWorkspace) return;
    try {
      await deleteWorkspaceIndex($activeWorkspace.id);
      workspaceIndexStatus.set(null);
    } catch (e) { console.warn('[workspace] delete index failed:', e); }
  }

  // Track which section is being fetched so the tab highlights immediately
  let wsPendingSection = $state(null);
  let wsLoadingSection = false; // guard against overlapping calls

  async function loadWsSection(section) {
    if (wsLoadingSection) return;
    if (wsSection === section && !wsPendingSection) { wsSection = 'none'; return; }
    expanded = true; // ensure tray stays open through Svelte re-renders
    if (!$activeWorkspace) { wsSection = section; return; }
    // If we already have cached data, switch immediately
    const hasData = (section === 'upstream' && wsUpstream?.commits)
      || (section === 'issues' && wsIssues)
      || (section === 'prs' && wsPrs);
    if (hasData) {
      wsSection = section;
      wsPendingSection = null;
    } else {
      // Highlight the tab but keep showing old content until data arrives
      wsPendingSection = section;
    }
    wsLoadingSection = true;
    try {
      if (section === 'upstream') {
        wsUpstream = await fetchWorkspaceUpstream($activeWorkspace.id);
      } else if (section === 'issues') {
        wsIssues = (await fetchWorkspaceIssues($activeWorkspace.id)).issues;
      } else if (section === 'prs') {
        wsPrs = (await fetchWorkspacePRs($activeWorkspace.id)).prs;
      }
      // Data arrived — now switch the visible section
      wsSection = section;
      wsPendingSection = null;
    } catch (e) {
      console.warn('[workspace tray]', e);
      wsPendingSection = null;
    } finally {
      wsLoadingSection = false;
    }
  }

  /** @type {(prompt: string) => void} */
  let { onsubmit = () => {}, onstop = () => {} } = $props();

  let inputValue = $state('');
  let textareaEl = $state(null);
  let expanded = $state(false);

  // === Voice input (streaming MediaRecorder → Whisper) ===
  // Records audio locally, sends growing blob to Whisper every ~3s
  // so text appears progressively while the user speaks.
  //   1. getUserMedia → MediaRecorder with timeslice (chunked)
  //   2. Every chunk: build full blob so far → POST /api/transcribe
  //   3. Replace input text with full transcription (avoids boundary dupes)
  //   4. On stop: one final transcription for the complete audio
  let isListening = $state(false);
  let isTranscribing = $state(false);
  let micSupported = $state(false);
  let micError = $state('');
  let mediaRecorder = null;
  let audioChunks = [];
  let micStream = null;
  // Text that was in the input BEFORE we started recording
  let preRecordText = '';
  // Guard against overlapping transcription requests
  let transcribeGeneration = 0;

  const CHUNK_INTERVAL_MS = 3000;

  // Feature-detect MediaRecorder + getUserMedia
  micSupported = typeof window !== 'undefined'
    && !!navigator.mediaDevices
    && !!navigator.mediaDevices.getUserMedia
    && typeof MediaRecorder !== 'undefined';

  async function sendTranscription(isFinal) {
    if (audioChunks.length === 0) return;
    const mime = mediaRecorder?.mimeType || 'audio/webm';
    const blob = new Blob(audioChunks, { type: mime });

    const gen = ++transcribeGeneration;
    isTranscribing = true;
    try {
      const text = await transcribeAudio(blob);
      // Only apply if this is still the latest request (discard stale)
      if (gen !== transcribeGeneration) return;
      if (text) {
        const spacer = preRecordText && !preRecordText.endsWith(' ') ? ' ' : '';
        inputValue = preRecordText + spacer + text;
        autoResize();
      }
    } catch (err) {
      if (gen !== transcribeGeneration) return;
      console.warn('[Voice] Transcription failed:', err.message);
      if (isFinal) micError = 'Transcription failed — is the server running?';
    } finally {
      if (gen === transcribeGeneration) isTranscribing = false;
    }
  }

  async function toggleListening() {
    if (isListening) {
      // Stop recording — ondataavailable fires one last time, then onstop
      mediaRecorder?.stop();
      return;
    }
    micError = '';

    // Get mic access
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      console.warn('[Voice] Mic access denied:', err.message);
      micError = err.name === 'NotAllowedError'
        ? 'Mic permission denied'
        : 'Mic unavailable: ' + err.message;
      return;
    }

    // Pick a MIME the browser supports
    const mimeOptions = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
    const mimeType = mimeOptions.find(m => MediaRecorder.isTypeSupported(m)) || '';

    audioChunks = [];
    preRecordText = inputValue;
    transcribeGeneration = 0;

    try {
      mediaRecorder = new MediaRecorder(micStream, mimeType ? { mimeType } : {});
    } catch (err) {
      console.warn('[Voice] MediaRecorder init failed:', err.message);
      micError = 'Recording failed: ' + err.message;
      micStream.getTracks().forEach(t => t.stop());
      return;
    }

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
      // Intermediate transcription while still recording
      if (mediaRecorder.state === 'recording') {
        sendTranscription(false);
      }
    };

    mediaRecorder.onstop = async () => {
      micStream.getTracks().forEach(t => t.stop());
      isListening = false;
      // Final transcription of the complete audio
      await sendTranscription(true);
      console.log('[Voice] Recording stopped, final transcription sent');
    };

    mediaRecorder.onerror = (e) => {
      console.warn('[Voice] MediaRecorder error:', e.error?.message || e);
      micError = 'Recording error';
      isListening = false;
      micStream.getTracks().forEach(t => t.stop());
    };

    // Start with timeslice — fires ondataavailable every CHUNK_INTERVAL_MS
    mediaRecorder.start(CHUNK_INTERVAL_MS);
    isListening = true;
    console.log(`[Voice] Recording started (streaming every ${CHUNK_INTERVAL_MS}ms)`);
  }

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
    return session ? getRuneLetter(session.index) : 'ᚠ';
  });

  // Slash commands (focus_014 inc.1): /research, /email, /arc-solve.
  // Single-line UX maps the remainder of the input to the command's
  // primary required arg (query / id). Multi-field commands (email)
  // surface a structured error — the dedicated palette lands in a
  // follow-up increment.
  const SLASH_PRIMARY_ARG = {
    research: 'query',
    'arc-solve': 'id',
  };

  function parseSlashCommand(line) {
    // "/research my topic" → {name:"research", rest:"my topic"}
    const m = /^\/([a-z0-9][a-z0-9-]*)\s*(.*)$/is.exec(line);
    if (!m) return null;
    return { name: m[1].toLowerCase(), rest: (m[2] || '').trim() };
  }

  async function runSlashCommand(trimmed) {
    const parsed = parseSlashCommand(trimmed);
    if (!parsed) return false;
    const { name, rest } = parsed;
    const primary = SLASH_PRIMARY_ARG[name];
    const args = primary && rest ? { [primary]: rest } : {};
    const now = Date.now() / 1000;
    events.update(evs => [...evs, {
      event_type: 'agent_message', agent: 'user',
      content: trimmed, timestamp: now, metadata: {},
    }]);
    try {
      const result = await invokeSlashCommand(name, args);
      const summary = result.summary || result.message || JSON.stringify(result);
      events.update(evs => [...evs, {
        event_type: 'agent_message', agent: 'system',
        content: `/${name} →\n${summary}`,
        timestamp: Date.now() / 1000,
        metadata: { slash: name, ok: !!result.ok },
      }]);
    } catch (err) {
      const msg = err.notFound
        ? `Unknown command: /${name}. Available: ${(err.available||[]).map(n=>'/'+n).join(', ')}`
        : `Command /${name} failed: ${err.message}`;
      events.update(evs => [...evs, {
        event_type: 'error', agent: 'system',
        content: msg, timestamp: Date.now() / 1000, metadata: {},
      }]);
    }
    return true;
  }

  function handleSubmit() {
    const trimmed = inputValue.trim();
    if (!trimmed) return;
    // Stop any active recording before submitting
    if (isListening && mediaRecorder) {
      mediaRecorder.stop();
    }
    // Slash commands bypass the LangGraph pipeline entirely.
    if (trimmed.startsWith('/')) {
      runSlashCommand(trimmed);
      inputValue = '';
      preRecordText = '';
      resetHeight();
      return;
    }
    onsubmit(trimmed);
    inputValue = '';
    preRecordText = '';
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
    if (expanded && $activeWorkspace && !$workspaceIndexStatus) refreshIndexStatus();
  }
</script>

<div
  class="absolute bottom-0 inset-x-0 z-10 border-t border-[var(--border)] bg-[var(--bg-secondary)]/70 backdrop-blur-md px-4 py-3"
  ondblclick={handleDblClick}
>
  <!-- Expandable tray — slides up above input row -->
  <div
    class="overflow-hidden transition-[max-height] duration-200 ease-in-out"
    style="max-height: {expanded ? ((wsSection !== 'none' || wsPendingSection) ? '220px' : '80px') : '0px'}"
  >
    <!-- Row 1: Detail slider -->
    <div class="flex items-center gap-3 pb-2">
      <DetailSlider />
    </div>

    <!-- Row 2: Workspace selector + actions -->
    <div class="flex items-center gap-2 pb-2 text-[10px] text-[var(--text-secondary)] flex-wrap">
      <button
        onclick={() => workspacePickerOpen.set(true)}
        class="px-1.5 py-0.5 border border-[var(--border)] rounded hover:bg-[var(--bg-primary)] truncate max-w-[160px]
               {$activeWorkspace
                 ? ($workspaceIndexStatus?.status === 'indexing' || $workspaceIndexStatus?.status === 'pending')
                   ? 'workspace-pulse'
                   : $workspaceIndexStatus?.status === 'ready' ? 'text-[var(--accent)]' : ''
                 : 'text-[var(--text-muted)]'}"
        title={$activeWorkspace ? `${$activeWorkspace.root} (click to change)` : 'Click to pick a workspace'}
      >{$activeWorkspace ? `📂 ${$activeWorkspace.name}` : '📂 pick workspace'}</button>
      {#if $activeWorkspace}
        <span class="text-[var(--text-muted)]">·</span>
        <button
          onclick={() => loadWsSection('upstream')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'upstream' || wsPendingSection === 'upstream' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >upstream</button>
        <button
          onclick={() => loadWsSection('issues')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'issues' || wsPendingSection === 'issues' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >issues</button>
        <button
          onclick={() => loadWsSection('prs')}
          class="px-1.5 py-0.5 border rounded hover:bg-[var(--bg-primary)] {wsSection === 'prs' || wsPendingSection === 'prs' ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}"
        >PRs</button>
        <span class="text-[var(--text-muted)]">{$activeWorkspace.default_branch}</span>
        <span class="text-[var(--text-muted)]">·</span>
        {#if $workspaceIndexStatus?.status === 'ready'}
          <span class="text-[10px] text-emerald-500" title="{$workspaceIndexStatus.indexed_files} files, {$workspaceIndexStatus.total_chunks} chunks indexed">✓ {$workspaceIndexStatus.indexed_files} files</span>
          <button onclick={handleReindex} class="text-[10px] text-[var(--text-muted)] hover:text-[var(--text-secondary)]" title="Re-index">↻</button>
          <button onclick={handleDeleteIndex} class="text-[10px] text-[var(--text-muted)] hover:text-red-400" title="Delete index">✕</button>
        {:else if $workspaceIndexStatus?.status === 'indexing'}
          {@const done = $workspaceIndexStatus.indexed_files || 0}
          {@const total = $workspaceIndexStatus.total_files || 0}
          {@const pct = total > 0 ? Math.round((done / total) * 100) : 0}
          <span class="text-[10px] text-[var(--warning)] flex items-center gap-1" title="Embedding source files in background">
            ⟳ {total > 0 ? `${done}/${total}` : 'indexing'}
            {#if total > 0}
              <span class="inline-block w-16 h-1.5 bg-[var(--bg-primary)] rounded-full overflow-hidden">
                <span class="block h-full bg-[var(--warning)] rounded-full transition-[width] duration-500" style="width: {pct}%"></span>
              </span>
            {/if}
          </span>
        {:else if $workspaceIndexStatus?.status === 'pending'}
          <span class="text-[10px] text-[var(--text-muted)]">⏳ pending</span>
        {:else if $workspaceIndexStatus?.status === 'failed'}
          <span class="text-[10px] text-red-400" title={$workspaceIndexStatus.error || 'Index failed'}>✕ failed</span>
          <button onclick={handleReindex} class="text-[10px] text-[var(--text-muted)] hover:text-[var(--text-secondary)]" title="Retry">↻</button>
        {:else}
          <button onclick={handleReindex} class="text-[10px] text-[var(--text-muted)] hover:text-[var(--text-secondary)]" title="Index this workspace">index</button>
        {/if}
      {/if}
    </div>

    <!-- Expanded workspace data (below the button row) -->
    {#if $activeWorkspace && wsSection !== 'none'}
      <div class="pb-2 text-[10px] text-[var(--text-secondary)] overflow-y-auto max-h-[140px] border-t border-[var(--border)] pt-2">
        {#if wsSection === 'upstream' && wsUpstream?.commits}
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

    <!-- Mic button (MediaRecorder → Whisper) — hidden if browser doesn't support it -->
    {#if micSupported}
      <div class="relative shrink-0">
        <button
          onclick={toggleListening}
          disabled={isTranscribing}
          class="mic-btn w-9 h-9 flex items-center justify-center rounded-lg transition-colors select-none cursor-pointer relative"
          class:mic-listening={isListening}
          class:mic-error={!!micError}
          title={micError || (isTranscribing ? 'Transcribing...' : isListening ? 'Stop recording' : 'Voice input')}
          style="background: {isListening ? 'var(--error)' : isTranscribing ? 'var(--accent-dim)' : micError ? 'var(--warning)' : 'var(--bg-tertiary)'}; color: {isListening || isTranscribing ? '#fff' : micError ? 'var(--bg-primary)' : 'var(--text-muted)'};"
        >
          {#if isListening}
            <span class="mic-pulse"></span>
          {/if}
          {#if isTranscribing}
            <div class="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
          {:else}
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="relative z-10">
              <rect x="9" y="1" width="6" height="12" rx="3" />
              <path d="M5 10a7 7 0 0 0 14 0" />
              <line x1="12" y1="17" x2="12" y2="21" />
              <line x1="8" y1="21" x2="16" y2="21" />
            </svg>
          {/if}
        </button>
        {#if micError}
          <div class="absolute bottom-full mb-2 left-0 bg-[var(--bg-tertiary)] border border-[var(--warning)] text-[var(--warning)] text-xs rounded-lg px-3 py-1.5 whitespace-nowrap shadow-lg z-20">
            {micError}
          </div>
        {/if}
      </div>
    {/if}

    <div class="flex-1 relative">
      <textarea
        bind:this={textareaEl}
        bind:value={inputValue}
        onkeydown={handleKeydown}
        oninput={autoResize}
        placeholder={$isRunning ? 'Message Loki while agents work...' : 'What can I help with?'}
        rows="1"
        class="w-full bg-[var(--bg-input)] text-[var(--text-primary)] border border-[var(--border)] rounded-lg px-4 py-2.5 text-sm font-[var(--font-mono)] placeholder-[var(--text-muted)] placeholder:opacity-25 focus:outline-none focus:border-[var(--accent)] transition-colors resize-none overflow-y-auto"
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

    <!-- View / Dash toggle (click: toggle mode + open thumbnail if closed; long-press: open full) -->
    <button
      onpointerdown={handlePanelPointerDown}
      onpointerup={handlePanelPointerUp}
      onpointerleave={handlePanelPointerLeave}
      class="w-8 h-8 shrink-0 flex items-center justify-center rounded-lg bg-[var(--bg-tertiary)] text-[10px] font-bold transition-colors select-none cursor-pointer"
      style="color: {$panelMode === 'dash' ? 'var(--warning)' : 'var(--text-muted)'}"
      title="{$panelMode === 'dash' ? 'Switch to View' : 'Switch to Dash'} (hold to expand)"
    >{$panelMode === 'dash' ? 'D' : 'V'}</button>
  </div>
</div>

<style>
  /* Pulsing ring behind the mic button when listening */
  .mic-pulse {
    position: absolute;
    inset: -4px;
    border-radius: 0.5rem;
    border: 2px solid var(--error);
    animation: mic-ring 1.5s ease-out infinite;
    pointer-events: none;
  }

  @keyframes mic-ring {
    0% {
      opacity: 0.7;
      transform: scale(1);
    }
    100% {
      opacity: 0;
      transform: scale(1.4);
    }
  }
</style>
