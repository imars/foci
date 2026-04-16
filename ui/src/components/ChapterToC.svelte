<!--
  ChapterToC — horizontal table-of-contents for pipeline chapters.

  Reads from the `chapters` derived store (see lib/stores.js), which filters
  'chapter' events out of the existing event stream. Zero render when no
  chapters are present, so pre-increment sessions render unchanged.
  Clicking a chapter scrolls the pipeline log to the matching event.
-->
<script>
  import { chapters } from '../lib/stores.js';

  const PHASE_COLORS = {
    plan: '#58a6ff',
    build: '#3fb950',
    verify: '#f85149',
    refine: '#d29922',
  };

  function scrollToEventIndex(index) {
    // Each item rendered by PipelineLog carries a data-event-index attribute
    // when present. Fall back to a no-op if not found — the ToC remains
    // non-blocking.
    const el = document.querySelector(`[data-event-index="${index}"]`);
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }
</script>

{#if $chapters.length > 0}
  <nav
    class="chapter-toc flex items-center gap-1 px-3 py-1 overflow-x-auto
           border-b border-[var(--border,#30363d)] bg-[var(--bg-secondary,#161b22)]"
    aria-label="Pipeline chapters"
  >
    <span class="text-[9px] uppercase tracking-wider text-[var(--text-muted)] shrink-0 mr-1">
      Chapters
    </span>
    {#each $chapters as chapter, i (chapter.index)}
      <button
        type="button"
        onclick={() => scrollToEventIndex(chapter.index)}
        class="chapter-chip text-[10px] font-mono px-2 py-0.5 rounded-full
               border border-transparent whitespace-nowrap shrink-0
               hover:bg-[var(--bg-primary,#0d1117)] transition-colors"
        style="color: {PHASE_COLORS[chapter.phase] || 'var(--text-secondary)'};
               border-color: {PHASE_COLORS[chapter.phase] || 'var(--border)'}40"
        title="{chapter.agent} · {new Date(chapter.timestamp * 1000).toLocaleTimeString()}"
      >
        <span class="opacity-60">{i + 1}.</span> {chapter.title}
      </button>
    {/each}
  </nav>
{/if}

<style>
  .chapter-toc::-webkit-scrollbar { height: 0; }
  .chapter-toc { scrollbar-width: none; }
</style>
