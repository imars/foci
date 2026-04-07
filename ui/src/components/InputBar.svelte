<script>
  import { isRunning } from '../lib/stores.js';

  /** @type {(prompt: string) => void} */
  let { onsubmit = () => {}, onstop = () => {} } = $props();

  let inputValue = $state('');

  function handleSubmit() {
    const trimmed = inputValue.trim();
    if (!trimmed || $isRunning) return;
    onsubmit(trimmed);
    inputValue = '';
  }

  function handleKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  }
</script>

<div class="border-t border-[var(--border)] bg-[var(--bg-secondary)] px-4 py-3">
  <div class="flex items-center gap-3 max-w-full">
    <div class="flex-1 relative">
      <input
        type="text"
        bind:value={inputValue}
        onkeydown={handleKeydown}
        disabled={$isRunning}
        placeholder={$isRunning ? 'Pipeline running...' : 'Describe what to build...'}
        class="w-full bg-[var(--bg-input)] text-[var(--text-primary)] border border-[var(--border)] rounded-lg px-4 py-2.5 text-sm font-[var(--font-mono)] placeholder-[var(--text-muted)] focus:outline-none focus:border-[var(--accent)] disabled:opacity-50 transition-colors"
      />
      {#if $isRunning}
        <div class="absolute right-3 top-1/2 -translate-y-1/2">
          <div class="w-4 h-4 border-2 border-[var(--accent)] border-t-transparent rounded-full animate-spin"></div>
        </div>
      {/if}
    </div>
    {#if $isRunning}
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
