<script>
  import { isRunning, sessions, activeSessionId, sessionSidebarState, panelMode, sidebarOpen } from '../lib/stores.js';
  import { createSession, getGreekLetter } from '../lib/sessionManager.js';
  import DetailSlider from './DetailSlider.svelte';

  /** @type {(prompt: string) => void} */
  let { onsubmit = () => {}, onstop = () => {} } = $props();

  let inputValue = $state('');
  let textareaEl = $state(null);
  let expanded = $state(false);

  // === Voice input (Web Speech API) ===
  let isListening = $state(false);
  let speechSupported = $state(false);
  let micError = $state('');
  // Keep recognition ref outside of $state so Svelte's reactive
  // system never touches it (avoids spurious $effect re-runs).
  let recognition = null;
  // Text committed before the current recognition session.
  let preExistingText = '';

  // Feature-detect once. Do NOT put cleanup here — $effect cleanup
  // can fire on re-render and abort a live recognition session.
  // Instead, cleanup is handled in toggleListening + handleSubmit.
  const _SR = typeof window !== 'undefined'
    ? (window.SpeechRecognition || window.webkitSpeechRecognition)
    : null;
  speechSupported = !!_SR;

  async function toggleListening() {
    if (isListening) {
      recognition?.stop();
      return;
    }
    if (!_SR) return;
    micError = '';

    // Pre-flight: request mic access so we get a clear error before
    // SpeechRecognition swallows it. Also forces the permission
    // prompt if the user hasn't granted yet.
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // Got access — release the stream immediately (SR manages its own)
      stream.getTracks().forEach(t => t.stop());
    } catch (err) {
      console.warn('[Voice] Mic access denied:', err.message);
      micError = err.name === 'NotAllowedError'
        ? 'Mic permission denied'
        : 'Mic unavailable: ' + err.message;
      return;
    }

    recognition = new _SR();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    // Snapshot whatever is already in the input so we preserve it
    preExistingText = inputValue;

    recognition.onresult = (event) => {
      let finalTranscript = '';
      let interimTranscript = '';
      for (let i = 0; i < event.results.length; i++) {
        const result = event.results[i];
        if (result.isFinal) {
          finalTranscript += result[0].transcript;
        } else {
          interimTranscript += result[0].transcript;
        }
      }
      const spacer = preExistingText && !preExistingText.endsWith(' ') ? ' ' : '';
      inputValue = preExistingText + spacer + finalTranscript + interimTranscript;
      autoResize();
    };

    recognition.onend = () => {
      console.log('[Voice] Recognition ended');
      isListening = false;
    };

    recognition.onerror = (e) => {
      console.warn('[Voice] SpeechRecognition error:', e.error);
      // User-visible error for actionable problems
      if (e.error === 'not-allowed') {
        micError = 'Mic permission denied — check browser settings';
      } else if (e.error === 'network') {
        micError = 'Network error — Chrome sends audio to Google for processing';
      } else if (e.error === 'service-not-allowed') {
        micError = 'Speech service blocked — try Chrome (not Brave/Arc)';
      } else if (e.error === 'audio-capture') {
        micError = 'No microphone detected';
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        micError = 'Voice error: ' + e.error;
      }
      isListening = false;
    };

    try {
      recognition.start();
      isListening = true;
      console.log('[Voice] Recognition started');
    } catch (err) {
      console.warn('[Voice] start() threw:', err.message);
      micError = 'Failed to start: ' + err.message;
      isListening = false;
    }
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
    return session ? getGreekLetter(session.index) : 'α';
  });

  function handleSubmit() {
    const trimmed = inputValue.trim();
    if (!trimmed) return;
    // Stop any active voice recognition before submitting
    if (isListening && recognition) {
      recognition.stop();
    }
    onsubmit(trimmed);
    inputValue = '';
    preExistingText = '';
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
    style="max-height: {expanded ? '41px' : '0px'}"
  >
    <div class="flex items-center gap-3 pb-3">
      <DetailSlider />
    </div>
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

    <!-- Mic button (Web Speech API) — hidden if browser doesn't support it -->
    {#if speechSupported}
      <div class="relative shrink-0">
        <button
          onclick={toggleListening}
          class="mic-btn w-9 h-9 flex items-center justify-center rounded-lg transition-colors select-none cursor-pointer relative"
          class:mic-listening={isListening}
          class:mic-error={!!micError}
          title={micError || (isListening ? 'Stop listening' : 'Voice input')}
          style="background: {isListening ? 'var(--error)' : micError ? 'var(--warning)' : 'var(--bg-tertiary)'}; color: {isListening ? '#fff' : micError ? 'var(--bg-primary)' : 'var(--text-muted)'};"
        >
          {#if isListening}
            <span class="mic-pulse"></span>
          {/if}
          <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="relative z-10">
            <rect x="9" y="1" width="6" height="12" rx="3" />
            <path d="M5 10a7 7 0 0 0 14 0" />
            <line x1="12" y1="17" x2="12" y2="21" />
            <line x1="8" y1="21" x2="16" y2="21" />
          </svg>
        </button>
        {#if micError}
          <div class="absolute bottom-full mb-2 right-0 bg-[var(--bg-tertiary)] border border-[var(--warning)] text-[var(--warning)] text-xs rounded-lg px-3 py-1.5 whitespace-nowrap shadow-lg z-20">
            {micError}
          </div>
        {/if}
      </div>
    {/if}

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
