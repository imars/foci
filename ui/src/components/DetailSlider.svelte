<script>
  import { detailLevel } from '../lib/stores.js';

  const labels = ['', 'Critical', 'Summary', 'Normal', 'Verbose'];
  const dotCount = 4;
</script>

<div class="flex items-center gap-2 select-none">
  <span class="text-[10px] text-[var(--text-muted)] uppercase tracking-wider w-12 text-right">
    {labels[$detailLevel]}
  </span>
  <div class="relative flex items-center">
    <!-- Track -->
    <div class="slider-track">
      <!-- Filled portion -->
      <div
        class="slider-fill"
        style="width: {(($detailLevel - 1) / (dotCount - 1)) * 100}%"
      ></div>
    </div>
    <!-- Dots -->
    <div class="slider-dots">
      {#each { length: dotCount } as _, i}
        {@const level = i + 1}
        <button
          class="slider-dot"
          class:active={level <= $detailLevel}
          onclick={() => detailLevel.set(level)}
          title={labels[level]}
        ></button>
      {/each}
    </div>
    <!-- Range input (invisible, handles drag) -->
    <input
      type="range"
      min="1"
      max="4"
      step="1"
      value={$detailLevel}
      oninput={(e) => detailLevel.set(parseInt(e.target.value))}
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
    background: var(--accent);
    border-radius: 1px;
    transition: width 0.2s ease;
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
    background: var(--accent);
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
