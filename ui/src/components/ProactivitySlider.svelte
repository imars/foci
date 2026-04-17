<script>
  import { proactivityLevel } from '../lib/stores.js';

  // focus_018 inc.1 — chat-first labels.
  const labels = ['Silent', 'Chat', 'Active', 'Root'];
  const dotCount = 3; // Only 0-2 clickable; root (3) via long-press on Loki

  async function syncToBackend(level) {
    // Don't allow slider to set root mode — only long-press can
    if (level > 2) return;
    proactivityLevel.set(level);
    try {
      await fetch('/api/settings/proactivity', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ level }),
      });
    } catch (e) {
      // Silent fail — backend will use its own default
    }
  }

  const displayLevel = $derived(Math.min($proactivityLevel, 2));
  const isRoot = $derived($proactivityLevel >= 3);
</script>

<div class="flex items-center gap-2 select-none">
  <span
    class="text-[10px] uppercase tracking-wider w-16 text-right {isRoot ? 'root-glow' : ''}"
    style="color: {isRoot ? '#ff2222' : 'var(--text-muted)'}"
  >
    {labels[$proactivityLevel]}
  </span>
  <div class="relative flex items-center">
    <div class="slider-track">
      <div
        class="slider-fill"
        style="width: {(displayLevel / (dotCount - 1)) * 100}%; background: {isRoot ? '#ff2222' : 'var(--agent-loki)'}"
      ></div>
    </div>
    <div class="slider-dots">
      {#each { length: dotCount } as _, i}
        <button
          class="slider-dot"
          class:active={i <= displayLevel}
          class:root={isRoot}
          onclick={() => syncToBackend(i)}
          title={labels[i]}
        ></button>
      {/each}
    </div>
    <input
      type="range"
      min="0"
      max="2"
      step="1"
      value={displayLevel}
      oninput={(e) => syncToBackend(parseInt(e.target.value))}
      class="slider-input"
    />
  </div>
</div>

<style>
  .slider-track {
    position: absolute;
    left: 4px;
    right: 4px;
    height: 2px;
    background: var(--border);
    border-radius: 1px;
  }
  .slider-fill {
    height: 100%;
    background: var(--agent-loki);
    border-radius: 1px;
    transition: width 0.2s ease, background 0.2s ease;
  }
  .slider-dots {
    position: relative;
    display: flex;
    justify-content: space-between;
    width: 44px;
    z-index: 1;
  }
  .slider-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--border);
    border: 1.5px solid var(--bg-secondary);
    cursor: pointer;
    transition: background 0.2s ease, transform 0.15s ease, box-shadow 0.2s ease;
    padding: 0;
  }
  .slider-dot.active {
    background: var(--agent-loki);
  }
  .slider-dot.root {
    background: #ff2222;
    box-shadow: 0 0 6px #ff222288;
  }
  .slider-dot:hover {
    transform: scale(1.3);
  }
  .slider-input {
    position: absolute;
    left: 0;
    width: 44px;
    height: 20px;
    opacity: 0;
    cursor: pointer;
    z-index: 2;
    margin: 0;
  }
</style>
