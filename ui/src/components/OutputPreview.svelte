<script>
  import { untrack } from 'svelte';
  import { events, latestOutput, sidebarOpen, panelMode } from '../lib/stores.js';
  import { getOutputUrl } from '../lib/api.js';
  import DashPanel from './DashPanel.svelte';
  import LatexDocumentView from './LatexDocumentView.svelte';

  let iframeKey = $state(0);
  let prevVersion = null;

  // LaTeX viewer state
  let viewMode = $state('preview'); // 'preview' | 'source' | 'document'
  let texSource = $state('');
  let texLoading = $state(false);
  let docRenderError = $state(null);

  // Resize state
  let panelWidth = $state(400);
  let isResizing = $state(false);
  const MIN_WIDTH = 400;

  // Drag-to-scroll state for thumbnail gallery
  let galleryEl = $state(null);
  let isDragging = $state(false);
  let pendingDrag = false;
  let dragStartY = 0;
  let scrollStartY = 0;

  // Three-state cycle: closed → thumbnail → open → closed
  function toggle() {
    sidebarOpen.update((v) => {
      if (v === 'closed') return 'thumbnail';
      if (v === 'thumbnail') return 'open';
      return 'closed';
    });
  }

  // Badge long-press: toggle View/Dash mode
  let badgePressTimer = null;
  let badgeLongPressed = false;

  function handleBadgePointerDown() {
    badgeLongPressed = false;
    badgePressTimer = setTimeout(() => {
      badgeLongPressed = true;
      panelMode.update(m => m === 'view' ? 'dash' : 'view');
    }, 500);
  }

  function handleBadgePointerUp() {
    clearTimeout(badgePressTimer);
    if (!badgeLongPressed) toggle();
  }

  function handleBadgePointerLeave() {
    clearTimeout(badgePressTimer);
  }

  function reload() {
    iframeKey++;
  }

  function selectOutput(output) {
    latestOutput.set(output);
    sidebarOpen.set('open');
  }

  // Badge opacity per state
  const badgeOpacity = $derived(
    $sidebarOpen === 'closed' ? 0.3
    : $sidebarOpen === 'thumbnail' ? 0.6
    : 0.9
  );

  // Panel width per state
  const currentWidth = $derived(
    $sidebarOpen === 'closed' ? 0
    : $sidebarOpen === 'thumbnail' ? 100
    : panelWidth
  );

  // Drag-to-scroll handlers
  function startDrag(e) {
    pendingDrag = true;
    isDragging = false;
    dragStartY = e.clientY;
    scrollStartY = galleryEl?.scrollTop ?? 0;
  }

  function onDrag(e) {
    if (!pendingDrag || !galleryEl) return;
    const dy = dragStartY - e.clientY;
    if (!isDragging && Math.abs(dy) > 3) {
      isDragging = true;
      galleryEl.setPointerCapture(e.pointerId);
    }
    if (isDragging) {
      galleryEl.scrollTop = scrollStartY + dy;
    }
  }

  function endDrag(e) {
    pendingDrag = false;
    if (isDragging) {
      galleryEl?.releasePointerCapture(e.pointerId);
    }
    isDragging = false;
  }

  // Resize handlers
  function startResize(e) {
    isResizing = true;
    e.preventDefault();
    const startX = e.clientX;
    const startW = panelWidth;

    function onMove(ev) {
      // Dragging left increases width (panel is on the right)
      panelWidth = Math.max(MIN_WIDTH, startW + (startX - ev.clientX));
    }
    function onUp() {
      isResizing = false;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    }
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }

  // Auto-reload when version changes
  $effect(() => {
    const v = $latestOutput?.version;
    if (v && v !== prevVersion) {
      prevVersion = v;
      untrack(() => iframeKey++);
    }
  });

  // Derive all previewable outputs (latest version per slug)
  const allOutputs = $derived.by(() => {
    const bySlug = {};
    for (const e of $events) {
      if (e.event_type === 'output_written' && e.metadata) {
        const artType = e.metadata.artifact_type || 'file';
        if (artType === 'validation') continue;
        const key = `${e.metadata.task_slug}-${e.agent || 'coder'}`;
        bySlug[key] = {
          slug: e.metadata.task_slug,
          filename: e.metadata.filename,
          version: e.metadata.version,
          artifactType: artType,
          artifactContent: e.metadata.artifact_content || null,
          sourceFilename: e.metadata.source_filename || null,
          sourceCode: e.metadata.source_code || null,
          agent: e.agent || 'coder',
        };
      }
    }
    return Object.values(bySlug);
  });

  // Auto-select latest output when panel shows empty but outputs exist
  $effect(() => {
    if (!$latestOutput && allOutputs.length > 0) {
      untrack(() => latestOutput.set(allOutputs[allOutputs.length - 1]));
    }
  });

  // Current index in allOutputs for swipe navigation
  const currentIndex = $derived(
    $latestOutput
      ? allOutputs.findIndex(o => o.slug === $latestOutput.slug && o.agent === $latestOutput.agent)
      : -1
  );

  function navigateOutput(delta) {
    if (allOutputs.length === 0) return;
    let idx = currentIndex + delta;
    if (idx < 0) idx = allOutputs.length - 1;
    if (idx >= allOutputs.length) idx = 0;
    latestOutput.set(allOutputs[idx]);
  }

  // Wheel handler for open view mode — swipe between artifacts
  function handleWheel(e) {
    if ($sidebarOpen !== 'open' || $panelMode !== 'view') return;
    if (allOutputs.length <= 1) return;
    e.preventDefault();
    if (e.deltaY > 30) navigateOutput(1);
    else if (e.deltaY < -30) navigateOutput(-1);
  }

  const previewUrl = $derived(
    $latestOutput
      ? getOutputUrl(
          $latestOutput.version
            ? `${$latestOutput.slug}/v${$latestOutput.version}/${$latestOutput.filename}`
            : `${$latestOutput.slug}/${$latestOutput.filename}`
        ) + `?v=${iframeKey}`
      : null
  );

  // Whether current output has LaTeX source (.tex compiled to .pdf)
  const hasTexSource = $derived(
    !!$latestOutput?.sourceFilename?.endsWith('.tex')
    || $latestOutput?.filename?.endsWith('.tex')
  );

  // URL for the .tex source file
  const texSourceUrl = $derived(
    $latestOutput && hasTexSource
      ? getOutputUrl(
          $latestOutput.version
            ? `${$latestOutput.slug}/v${$latestOutput.version}/${$latestOutput.sourceFilename || $latestOutput.filename}`
            : `${$latestOutput.slug}/${$latestOutput.sourceFilename || $latestOutput.filename}`
        )
      : null
  );

  // Fetch full .tex source when switching to source view or when .tex is primary
  $effect(() => {
    const needsSource = ((viewMode === 'source' || viewMode === 'document') && texSourceUrl)
      || ($latestOutput?.filename?.endsWith('.tex') && previewUrl);
    const url = texSourceUrl || (previewUrl?.replace(/\?v=\d+$/, ''));
    if (needsSource && url) {
      texLoading = true;
      fetch(url)
        .then(r => r.text())
        .then(text => { texSource = text; texLoading = false; })
        .catch(() => { texSource = $latestOutput?.sourceCode || ''; texLoading = false; });
    }
  });

  // Reset view mode when output changes
  $effect(() => {
    if ($latestOutput) {
      untrack(() => { viewMode = 'preview'; texSource = ''; });
    }
  });

  /** LaTeX syntax highlighting — returns HTML with line numbers */
  function highlightLatex(src) {
    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    let r = esc(src);
    // Neutralise \\\\ so \\% is recognised as comment start
    const BP = '\u0000BP\u0000';
    r = r.replace(/\\\\/g, BP);
    // Comments (% to end of line, but not \%)
    r = r.replace(/((?:^|[^\\]))(%.*$)/gm, '$1<span class="tex-comment">$2</span>');
    r = r.replaceAll(BP, '\\\\');
    // Math: $$...$$, $...$, \[...\], \(...\)
    r = r.replace(/(\$\$[\s\S]*?\$\$)/g, '<span class="tex-math">$1</span>');
    r = r.replace(/(\$[^$\n]+?\$)/g, '<span class="tex-math">$1</span>');
    r = r.replace(/(\\[\[\]])/g, '<span class="tex-math">$1</span>');
    r = r.replace(/(\\[()])/g, '<span class="tex-math">$1</span>');
    // Environment names (BEFORE braces so {name} is still intact)
    r = r.replace(/(\\(?:begin|end))\{([^}]+)\}/g,
      '$1{<span class="tex-env">$2</span>}');
    // Commands: \word
    r = r.replace(/(\\[a-zA-Z@]+\*?)/g, '<span class="tex-cmd">$1</span>');
    // Braces (last — doesn't interfere with env names)
    r = r.replace(/([{}])/g, '<span class="tex-brace">$1</span>');
    // Wrap lines for line-number gutter
    r = r.split('\n').map(l => `<span class="tex-line">${l}</span>`).join('\n');
    return r;
  }
</script>

<!-- Floating badge — stationary at top-right -->
<button
  onpointerdown={handleBadgePointerDown}
  onpointerup={handleBadgePointerUp}
  onpointerleave={handleBadgePointerLeave}
  class="fixed top-0 right-0 z-10 flex items-center min-h-[41px] px-4 py-2 bg-[var(--bg-secondary)] border-b border-[var(--border)] cursor-pointer transition-opacity duration-200 hover:opacity-100 box-border"
  style="color: var(--text-muted); opacity: {badgeOpacity}"
  title="{$sidebarOpen === 'closed' ? 'Show thumbnails' : $sidebarOpen === 'thumbnail' ? 'Expand panel' : 'Close panel'} (hold to switch mode)"
>
  {#if $sidebarOpen === 'open' && $panelMode === 'view' && $latestOutput}
    <a
      href={previewUrl}
      target="_blank"
      class="mr-2 inline-flex items-center px-1.5 rounded text-[10px] font-bold bg-[var(--accent-dim)] text-[var(--accent)] leading-none hover:underline"
      title="Open in new tab"
      onclick={(e) => e.stopPropagation()}
    >
      v{$latestOutput.version} &#8599;
    </a>
  {/if}
  <span class="text-base font-bold whitespace-nowrap leading-none">{$panelMode === 'dash' ? 'Dash' : 'View'}</span>
  {#if $sidebarOpen === 'open' && $panelMode === 'view' && $latestOutput}
    {#if hasTexSource}
      <div class="ml-2 inline-flex items-center rounded overflow-hidden border border-[var(--border)]"
        onpointerdown={(e) => e.stopPropagation()}
        onpointerup={(e) => e.stopPropagation()}
      >
        <button
          onclick={(e) => { e.stopPropagation(); viewMode = 'source'; }}
          class="px-1.5 py-0.5 text-[10px] font-bold transition-colors leading-none"
          class:bg-[var(--accent-dim)]={viewMode === 'source'}
          class:text-[var(--accent)]={viewMode === 'source'}
          class:text-[var(--text-muted)]={viewMode !== 'source'}
          title="LaTeX source code"
        >SRC</button>
        <button
          onclick={(e) => { e.stopPropagation(); viewMode = 'document'; docRenderError = null; }}
          class="px-1.5 py-0.5 text-[10px] font-bold transition-colors leading-none border-x border-[var(--border)]"
          class:bg-[var(--accent-dim)]={viewMode === 'document'}
          class:text-[var(--accent)]={viewMode === 'document'}
          class:text-[var(--text-muted)]={viewMode !== 'document'}
          title="Rendered document view"
        >DOC</button>
        {#if $latestOutput?.filename?.endsWith('.pdf')}
          <button
            onclick={(e) => { e.stopPropagation(); viewMode = 'preview'; }}
            class="px-1.5 py-0.5 text-[10px] font-bold transition-colors leading-none"
            class:bg-[var(--accent-dim)]={viewMode === 'preview'}
            class:text-[var(--accent)]={viewMode === 'preview'}
            class:text-[var(--text-muted)]={viewMode !== 'preview'}
            title="PDF preview"
          >PDF</button>
        {/if}
      </div>
    {/if}
    <div class="flex-1"></div>
    <button
      onclick={(e) => { e.stopPropagation(); reload(); }}
      class="ml-2 text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors leading-none"
      title="Reload preview"
    >
      &#8635;
    </button>
  {/if}
</button>

<!-- Panel body -->
<div
  class="flex flex-col shrink-0 relative transition-[width] duration-300 ease-in-out overflow-hidden"
  class:border-l={$sidebarOpen !== 'closed'}
  style="width: {currentWidth}px; border-color: var(--border)"
>
  <!-- Header spacer to align with 41px header row -->
  <div class="min-h-[41px] shrink-0 border-b border-[var(--border)] bg-[var(--bg-secondary)]"></div>

  <!-- Resize handle (open state only) -->
  {#if $sidebarOpen === 'open'}
    <div
      class="absolute top-0 left-0 w-1 h-full cursor-col-resize z-20 hover:bg-[var(--accent)] transition-colors"
      style="opacity: {isResizing ? 0.5 : 0}"
      onpointerdown={startResize}
    ></div>
  {/if}

  <!-- Thumbnail state -->
  {#if $sidebarOpen === 'thumbnail'}
    {#if $panelMode === 'dash'}
      <DashPanel thumbnail={true} />
    {:else if allOutputs.length > 0}
      <div
        bind:this={galleryEl}
        class="flex-1 overflow-y-auto flex flex-col gap-2 p-2 cursor-grab"
        class:cursor-grabbing={isDragging}
        style="scrollbar-width: none;"
        onpointerdown={startDrag}
        onpointermove={onDrag}
        onpointerup={endDrag}
      >
        {#each allOutputs as output}
          <button
            onclick={() => selectOutput(output)}
            class="w-full text-left shrink-0 rounded border border-[var(--border)] overflow-hidden hover:border-[var(--accent)] transition-colors bg-[var(--bg-primary)] opacity-50 hover:opacity-100"
          >
            <div class="w-full aspect-video overflow-hidden relative">
              {#if output.artifactType === 'yaml'}
                <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                  <div class="text-center">
                    <div class="text-3xl opacity-40">📋</div>
                    <div class="text-[9px] text-[var(--text-muted)] mt-1">{output.agent}</div>
                  </div>
                </div>
              {:else if output.filename?.endsWith('.pdf') && output.sourceFilename?.endsWith('.tex')}
                <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                  <div class="text-center">
                    <div class="text-2xl opacity-50 font-bold font-serif" style="color: var(--accent)">TeX</div>
                    <div class="text-[9px] text-[var(--text-muted)] mt-1">PDF</div>
                  </div>
                </div>
              {:else if output.filename?.endsWith('.tex')}
                <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                  <div class="text-center">
                    <div class="text-2xl opacity-50 font-bold font-serif" style="color: var(--accent)">TeX</div>
                    <div class="text-[9px] text-[var(--text-muted)] mt-1">Source</div>
                  </div>
                </div>
              {:else if output.filename?.endsWith('.pdf')}
                <div class="absolute inset-0 flex items-center justify-center bg-[var(--bg-primary)]">
                  <div class="text-center">
                    <div class="text-3xl opacity-40">📄</div>
                    <div class="text-[9px] text-[var(--text-muted)] mt-1">PDF</div>
                  </div>
                </div>
              {:else}
                <iframe
                  src={getOutputUrl(`${output.slug}/${output.filename}`) + `?v=${output.version}`}
                  class="absolute top-0 left-0 w-[400%] h-[400%] border-0 bg-white pointer-events-none"
                  style="transform: scale(0.25); transform-origin: top left;"
                  sandbox="allow-scripts"
                  title="Preview thumbnail: {output.slug}"
                  tabindex="-1"
                ></iframe>
              {/if}
            </div>
            <div class="px-2 py-1 text-[10px] text-[var(--text-muted)] truncate">
              {output.slug} <span class="text-[var(--accent)]">v{output.version}</span>
            </div>
          </button>
        {/each}
      </div>
    {/if}
  {/if}

  <!-- Full panel (open state) -->
  {#if $sidebarOpen === 'open'}
    {#if $panelMode === 'dash'}
      <div class="flex-1 overflow-hidden" style="width: {panelWidth}px">
        <DashPanel thumbnail={false} />
      </div>
    {:else}
      <div class="flex-1 overflow-hidden relative" style="width: {panelWidth}px" onwheel={handleWheel}>
        <!-- Navigation indicator -->
        {#if allOutputs.length > 1}
          <div class="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 flex items-center gap-2 px-3 py-1.5 rounded-full bg-[var(--bg-secondary)]cc border border-[var(--border)]">
            <button onclick={() => navigateOutput(-1)} class="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer text-sm leading-none">&larr;</button>
            <span class="text-[9px] text-[var(--text-muted)] font-[var(--font-mono)]">{currentIndex + 1} / {allOutputs.length}</span>
            <button onclick={() => navigateOutput(1)} class="text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer text-sm leading-none">&rarr;</button>
          </div>
        {/if}
        {#if $latestOutput?.artifactType === 'yaml' && $latestOutput?.artifactContent}
          <div class="w-full h-full overflow-auto p-4 bg-[var(--bg-primary)]">
            <div class="flex items-center gap-2 mb-3">
              <span class="text-lg">📋</span>
              <span class="text-sm font-bold text-[var(--text-primary)]">{$latestOutput.filename}</span>
              <span class="text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-dim)] text-[var(--accent)] font-bold">{$latestOutput.agent}</span>
            </div>
            <pre class="text-[12px] text-[var(--text-secondary)] whitespace-pre-wrap break-words m-0 font-[var(--font-mono)]">{$latestOutput.artifactContent}</pre>
          </div>
        {:else if viewMode === 'source' && hasTexSource}
          <div class="w-full h-full overflow-auto bg-[var(--bg-primary)]">
            <div class="flex items-center gap-2 px-4 py-2 border-b border-[var(--border)] bg-[var(--bg-secondary)]">
              <span class="text-sm font-bold text-[var(--text-primary)] font-[var(--font-mono)]">{$latestOutput.sourceFilename || $latestOutput.filename}</span>
              {#if texSourceUrl}
                <a
                  href={texSourceUrl}
                  target="_blank"
                  class="text-[10px] text-[var(--accent)] hover:underline"
                  title="Open .tex file"
                >raw</a>
              {/if}
            </div>
            {#if texLoading}
              <div class="flex items-center justify-center h-32 text-[var(--text-muted)] text-sm">Loading source...</div>
            {:else}
              <div class="tex-source-view">
                <pre class="tex-source"><code>{@html highlightLatex(texSource)}</code></pre>
              </div>
            {/if}
          </div>
        {:else if viewMode === 'document' && hasTexSource}
          <div class="w-full h-full overflow-hidden bg-[var(--bg-primary)]">
            <div class="flex items-center gap-2 px-4 py-2 border-b border-[var(--border)] bg-[var(--bg-secondary)]">
              <span class="text-sm font-bold text-[var(--text-primary)] font-[var(--font-mono)]">
                {$latestOutput.sourceFilename || $latestOutput.filename}
              </span>
              <span class="text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-dim)] text-[var(--accent)] font-bold">rendered</span>
            </div>
            {#if texLoading}
              <div class="flex items-center justify-center h-32 text-[var(--text-muted)] text-sm">Loading source...</div>
            {:else if texSource}
              <div class="flex-1 overflow-auto" style="height: calc(100% - 41px)">
                <LatexDocumentView
                  source={texSource}
                  onerror={(msg) => { docRenderError = msg; }}
                />
              </div>
              {#if docRenderError}
                <button
                  onclick={() => { viewMode = 'source'; docRenderError = null; }}
                  class="absolute bottom-12 left-1/2 -translate-x-1/2 px-3 py-1 rounded bg-red-600 text-white text-[11px] font-bold z-10"
                >Render failed — view source</button>
              {/if}
            {/if}
          </div>
        {:else if previewUrl}
          {#key iframeKey}
            {#if $latestOutput?.filename?.endsWith('.pdf')}
              <embed
                src={previewUrl}
                type="application/pdf"
                class="w-full h-full border-0"
                title="PDF preview"
              />
            {:else if $latestOutput?.filename?.endsWith('.tex')}
              <!-- .tex as primary output (no compiled PDF) — show source with highlighting -->
              {#if texSource}
                <div class="w-full h-full overflow-auto bg-[var(--bg-primary)]">
                  <div class="flex items-center gap-2 px-4 py-2 border-b border-[var(--border)] bg-[var(--bg-secondary)]">
                    <span class="text-sm font-bold text-[var(--text-primary)] font-[var(--font-mono)]">{$latestOutput.filename}</span>
                    <a href={previewUrl} target="_blank" class="text-[10px] text-[var(--accent)] hover:underline" title="Open raw">raw</a>
                  </div>
                  <div class="tex-source-view">
                    <pre class="tex-source"><code>{@html highlightLatex(texSource)}</code></pre>
                  </div>
                </div>
              {:else}
                <div class="flex items-center justify-center h-32 text-[var(--text-muted)] text-sm">Loading source...</div>
              {/if}
            {:else}
              <iframe
                src={previewUrl}
                class="w-full h-full border-0 bg-white"
                sandbox="allow-scripts"
                title="Latest output preview"
              ></iframe>
            {/if}
          {/key}
        {:else}
          <div class="flex items-center justify-center h-full text-[var(--text-muted)] text-sm">
            <div class="text-center space-y-2">
              <div class="text-2xl opacity-30">&#9114;</div>
              <p>No output yet</p>
            </div>
          </div>
        {/if}
      </div>
    {/if}
  {/if}
</div>

<style>
  .cursor-grab::-webkit-scrollbar {
    display: none;
  }

  /* LaTeX source viewer */
  .tex-source-view {
    padding: 0;
    overflow: auto;
    height: 100%;
  }
  .tex-source {
    margin: 0;
    padding: 1rem;
    font-size: 12px;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    counter-reset: line;
  }
  .tex-source code {
    font-family: inherit;
  }
  :global(.tex-line) {
    display: block;
    counter-increment: line;
  }
  :global(.tex-line)::before {
    content: counter(line);
    display: inline-block;
    width: 3em;
    margin-right: 1em;
    text-align: right;
    color: var(--text-muted);
    user-select: none;
    font-size: 11px;
    opacity: 0.5;
  }

  /* Syntax tokens */
  :global(.tex-cmd) { color: #7c3aed; font-weight: 600; }
  :global(.tex-comment) { color: #6b7280; font-style: italic; }
  :global(.tex-math) { color: #d97706; }
  :global(.tex-brace) { color: #059669; font-weight: 700; }
  :global(.tex-env) { color: #2563eb; font-weight: 600; }

  /* Dark mode adjustments */
  @media (prefers-color-scheme: dark) {
    :global(.tex-cmd) { color: #a78bfa; }
    :global(.tex-comment) { color: #9ca3af; }
    :global(.tex-math) { color: #fbbf24; }
    :global(.tex-brace) { color: #34d399; }
    :global(.tex-env) { color: #60a5fa; }
  }
</style>
