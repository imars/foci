<script>
  import { proactivityLevel } from '../lib/stores.js';

  const labels = ['Reactive', 'Suggestive', 'Active', 'Root'];
  const dotCount = 4;

  async function syncToBackend(level) {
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
</script>

<div class="flex items-center gap-2 select-none">
  <span class="text-[10px] text-[var(--text-muted)] uppercase tracking-wider w-16 text-right">
    {labels[$proactivityLevel]}
  </span>
  <div class="relative flex items-center">
    <div class="slider-track">
      <div
        class="slider-fill"
        style="width: {($proactivityLevel / (dotCount - 1)) * 100}%; background: {$proactivityLevel >= 3 ? '#f97583' : 'var(--agent-loki)'}"
      ></div>
    </div>
    <div class="slider-dots">
      {#each { length: dotCount } as _, i}
        <button
          class="slider-dot"
          class:active={i <= $proactivityLevel}
          class:root={i <= $proactivityLevel && $proactivityLevel >= 3}
          onclick={() => syncToBackend(i)}
          title={labels[i]}
        ></button>
      {/each}
    </div>
    <input
      type="range"
      min="0"
      max="3"
      step="1"
      value={$proactivityLevel}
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
    width: 60px;
    z-index: 1;
  }
  .slider-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--border);
    border: 1.5px solid var(--bg-secondary);
    cursor: pointer;
    transition: background 0.2s ease, transform 0.15s ease;
    padding: 0;
  }
  .slider-dot.active {
    background: var(--agent-loki);
  }
  .slider-dot.root {
    background: #f97583;
  }
  .slider-dot:hover {
    transform: scale(1.3);
  }
  .slider-input {
    position: absolute;
    left: 0;
    width: 60px;
    height: 20px;
    opacity: 0;
    cursor: pointer;
    z-index: 2;
    margin: 0;
  }
</style>
