<script>
  import { onMount } from 'svelte';
  import PipelineLog from './components/PipelineLog.svelte';
  import InputBar from './components/InputBar.svelte';
  import OutputPreview from './components/OutputPreview.svelte';
  import SessionSidebar from './components/SessionSidebar.svelte';
  import WorkspacePicker from './components/WorkspacePicker.svelte';
  import StatusLine from './components/StatusLine.svelte';
  import ChapterToC from './components/ChapterToC.svelte';
  import PlanApprovalBanner from './components/PlanApprovalBanner.svelte';
  import PermissionPrompt from './components/PermissionPrompt.svelte';
  import ProactivityMigrationBanner from './components/ProactivityMigrationBanner.svelte';
  import { submitTask, streamEvents, cancelTask, sendMessage, fetchWorkspaces, fetchProactivity } from './lib/api.js';
  import { events, currentTaskId, isRunning, latestOutput, sidebarOpen, proactivityLevel, activeSessionId, sessions, sessionStates, activeWorkspace, workspaces, workspacePickerOpen, workspaceIndexStatus } from './lib/stores.js';
  import { initSessions, autoTitle, setSseCloseCallback, setSseReconnectCallback, updateSessionState, saveProactivityForSession } from './lib/sessionManager.js';

  // focus_018 inc.1 — chat-first labels replace the pre-focus_018 names.
  // Server exposes the canonical source via GET /api/settings/proactivity
  // but we keep a frontend fallback so the UI never renders 'undefined'.
  const proactivityLabels = ['silent', 'chat', 'active', 'root'];
  const proactivityColors = ['var(--text-muted)', 'var(--warning)', 'var(--agent-loki)', '#ff2222'];

  async function setProactivity(level, { exitingRoot = false } = {}) {
    // Capture session id before await — Svelte 5 $ subscriptions
    // can be stale after an async boundary.
    const sessionId = $activeSessionId;
    proactivityLevel.set(level);
    if (sessionId) saveProactivityForSession(sessionId, level);
    try {
      const payload = { level, session_id: sessionId };
      if (exitingRoot) payload.exiting_root = true;
      const res = await fetch('/api/settings/proactivity', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      // Root mode auto-binds foci workspace
      if (data.workspace_id) {
        // Add workspace to list FIRST so activeWorkspace can derive it
        if (data.workspace) {
          workspaces.update(list =>
            list.find(w => w.id === data.workspace_id)
              ? list : [...list, data.workspace]);
        }
        sessions.update(list =>
          list.map(s => s.id === sessionId
            ? { ...s, workspace_id: data.workspace_id } : s));
      }
      // Exiting root unbinds workspace
      if (data.workspace_unbound) {
        sessions.update(list =>
          list.map(s => s.id === sessionId
            ? { ...s, workspace_id: null } : s));
      }
    } catch (e) { /* silent */ }
  }

  // Click cycles 0→1→2→0 (root excluded from normal cycling)
  function cycleProactivity() {
    if ($proactivityLevel === 3) {
      // Exit root mode back to active, unbind foci workspace
      setProactivity(2, { exitingRoot: true });
    } else {
      setProactivity(($proactivityLevel + 1) % 3);
    }
  }

  // Long-press at level 2 activates root mode
  let lokiPressTimer = null;
  let lokiLongPressed = false;

  function handleLokiPointerDown() {
    lokiLongPressed = false;
    lokiPressTimer = setTimeout(() => {
      lokiLongPressed = true;
      if ($proactivityLevel === 2) {
        setProactivity(3);
      } else if ($proactivityLevel === 3) {
        setProactivity(2, { exitingRoot: true });
      }
    }, 800);
  }

  function handleLokiPointerUp() {
    clearTimeout(lokiPressTimer);
    if (!lokiLongPressed) {
      cycleProactivity();
    }
  }

  function handleLokiPointerLeave() {
    clearTimeout(lokiPressTimer);
  }

  let sseController = $state(null);

  // Register SSE close callback for session switching
  $effect(() => {
    setSseCloseCallback((opts) => {
      if (sseController) {
        sseController.close();
        sseController = null;
      }
      // When switching sessions, preserve running state (snapshot already captured it).
      // Only reset isRunning when not preserving (e.g., user explicitly stops).
      if (!opts?.preserveRunningState) {
        isRunning.set(false);
      }
    });
  });

  // Server emits user messages in the event stream for persistence,
  // but the frontend already adds them optimistically — skip duplicates.
  function isServerUserEcho(event) {
    return event.event_type === 'agent_message' && event.agent === 'user';
  }

  // Register SSE reconnect callback for session switching back to a running task
  $effect(() => {
    setSseReconnectCallback((taskId, cursor) => {
      sseController = streamEvents(taskId, (event) => {
        if (isServerUserEcho(event)) return;
        events.update((prev) => [...prev, event]);

        if (event.event_type === 'output_written' && event.metadata) {
          const artType = event.metadata.artifact_type || 'file';
          if (artType !== 'validation') {
            latestOutput.set({
              slug: event.metadata.task_slug,
              filename: event.metadata.filename,
              version: event.metadata.version,
              artifactType: artType,
              artifactContent: event.metadata.artifact_content || null,
              agent: event.agent || 'coder',
            });
            sidebarOpen.set('open');
          }
        }

        if (event.metadata?.proactivity !== undefined) {
          proactivityLevel.set(event.metadata.proactivity);
          if ($activeSessionId) saveProactivityForSession($activeSessionId, event.metadata.proactivity);
        }

        if (event.event_type === 'task_complete' || event.event_type === 'error') {
          isRunning.set(false);
          sseController = null;
        }
      }, cursor);
    });
  });

  /** Fetch with retry — handles server-restart race where first request fails. */
  async function fetchWithRetry(fn, retries = 3, delayMs = 500) {
    for (let i = 0; i < retries; i++) {
      try { return await fn(); } catch {
        if (i < retries - 1) await new Promise(r => setTimeout(r, delayMs));
      }
    }
    return null;
  }

  // Initialize sessions on mount
  onMount(async () => {
    // Restore proactivity FIRST so the UI never shows an inconsistent
    // state (e.g. workspace bound but proactivity not yet at root).
    const proData = await fetchWithRetry(fetchProactivity);
    if (proData) proactivityLevel.set(proData.proactivity);
    // Now load sessions and workspaces in parallel
    initSessions();
    fetchWorkspaces().then(list => workspaces.set(list)).catch(() => {});
  });

  async function handleSubmit(prompt) {
    // Auto-title session on first message
    autoTitle($activeSessionId, prompt);

    // Show user's message in the chat
    events.update((prev) => [...prev, {
      event_type: 'agent_message',
      agent: 'user',
      content: prompt,
      timestamp: Date.now() / 1000,
      metadata: {},
    }]);

    // If pipeline is running, send as interjection — don't start a new task
    if ($isRunning) {
      let currentId;
      currentTaskId.subscribe((v) => currentId = v)();
      if (currentId) {
        try {
          await sendMessage(currentId, prompt);
          // Reply arrives via SSE events — no need to handle here
        } catch (err) {
          events.update((prev) => [...prev, {
            event_type: 'error', agent: 'system',
            content: `Message failed: ${err.message}`,
            timestamp: Date.now() / 1000, metadata: {},
          }]);
        }
      }
      return;
    }

    // No pipeline running — start a new task
    isRunning.set(true);
    updateSessionState($activeSessionId, { isRunning: true });

    try {
      const taskId = await submitTask(prompt, $activeSessionId);
      currentTaskId.set(taskId);
      const startSessionId = $activeSessionId;

      sseController = streamEvents(taskId, (event) => {
        if (isServerUserEcho(event)) return;
        events.update((prev) => [...prev, event]);

        if (event.event_type === 'output_written' && event.metadata) {
          const artType = event.metadata.artifact_type || 'file';
          if (artType !== 'validation') {  // Don't auto-open sidebar for validation results
            latestOutput.set({
              slug: event.metadata.task_slug,
              filename: event.metadata.filename,
              version: event.metadata.version,
              artifactType: artType,
              artifactContent: event.metadata.artifact_content || null,
              agent: event.agent || 'coder',
            });
            sidebarOpen.set('open');
          }
        }

        // Sync proactivity if Loki changed it
        if (event.metadata?.proactivity !== undefined) {
          proactivityLevel.set(event.metadata.proactivity);
          if ($activeSessionId) saveProactivityForSession($activeSessionId, event.metadata.proactivity);
        }

        if (event.event_type === 'task_complete' || event.event_type === 'error') {
          isRunning.set(false);
          sseController = null;
          updateSessionState(startSessionId, { isRunning: false });
          // If user switched away, flag attention
          if ($activeSessionId !== startSessionId) {
            updateSessionState(startSessionId, { needsAttention: true });
          }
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
    updateSessionState($activeSessionId, { isRunning: false });
  }
</script>

<div class="flex h-screen w-screen overflow-hidden relative">
  <!-- Session sidebar (LEFT) -->
  <SessionSidebar />

  <!-- Main panel -->
  <div class="flex-1 flex flex-col min-w-0 relative">
    <!-- Header -->
    <header class="grid grid-cols-[1fr_auto_1fr] items-center px-4 py-1 min-h-[32px] border-b border-[var(--border)] bg-[var(--bg-secondary)] shrink-0">
      <div class="flex items-center gap-2 whitespace-nowrap overflow-hidden">
        <button
          onpointerdown={handleLokiPointerDown}
          onpointerup={handleLokiPointerUp}
          onpointerleave={handleLokiPointerLeave}
          class="text-base font-bold transition-colors cursor-pointer hover:opacity-80 select-none {$proactivityLevel === 3 ? 'root-glow' : ''}"
          style="color: {proactivityColors[$proactivityLevel]}"
          title="{proactivityLabels[$proactivityLevel]}{$proactivityLevel === 2 ? ' — hold for root' : $proactivityLevel === 3 ? ' — hold to exit root' : ' — click to cycle'}"
        >Loki</button>
        {#if $activeWorkspace}
          <span class="text-[9px] text-[var(--text-muted)]">— your foci agent on</span>
          <span
            class="text-[9px] font-medium truncate max-w-[200px] transition-colors
                   {$workspaceIndexStatus?.status === 'indexing' || $workspaceIndexStatus?.status === 'pending'
                     ? 'workspace-pulse'
                     : ''}"
            style="color: {$workspaceIndexStatus?.status === 'ready'
              ? 'var(--accent)'
              : 'var(--text-secondary)'}"
          >{$activeWorkspace.name}</span>
        {:else}
          <span class="text-[9px] text-[var(--text-muted)]">— your foci agent</span>
        {/if}
      </div>
      <div class="flex items-center gap-3 justify-center">
        <StatusLine />
      </div>
      <div></div>
    </header>

    <!-- Chapter ToC (focus_011 increment 3; empty when no chapter events) -->
    <ChapterToC />

    <!-- Plan-approval gate banner (focus_013 inc.3; silent when gate off) -->
    <PlanApprovalBanner />

    <!-- Interactive permission prompt (focus_017 inc.3; silent when matrix off) -->
    <PermissionPrompt />

    <!-- Proactivity relabel migration notice (focus_018 inc.3) -->
    <ProactivityMigrationBanner />

    <!-- Pipeline log -->
    <PipelineLog />

    <!-- Input bar -->
    <InputBar onsubmit={handleSubmit} onstop={handleStop} />
  </div>

  <!-- Preview sidebar -->
  <OutputPreview />

  <!-- Workspace picker modal (mounted at root so it overlays the whole app) -->
  <WorkspacePicker />
</div>
