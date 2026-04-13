<script>
  /** @type {{ source: string, onerror?: (msg: string) => void }} */
  let { source, onerror } = $props();

  let containerEl = $state(null);
  let rendering = $state(false);
  let renderError = $state(null);
  let latexModule = null;

  async function getLatexModule() {
    if (!latexModule) {
      latexModule = await import('latex.js');
    }
    return latexModule;
  }

  $effect(() => {
    const src = source;
    const el = containerEl;
    if (!src || !el) return;

    rendering = true;
    renderError = null;

    getLatexModule().then(({ parse, HtmlGenerator }) => {
      // Clear previous render
      el.replaceChildren();

      // Strip \usepackage lines for packages latex.js can't load in browser
      // (they use require() which isn't available in ESM bundles)
      const cleaned = src.replace(/^\\usepackage(?:\[.*?\])?\{.*?\}.*$/gm, '');

      const generator = new HtmlGenerator({ hyphenate: false });
      const doc = parse(cleaned, { generator });

      // Add LaTeX.js styles
      const styles = doc.stylesAndScripts();
      if (styles) el.appendChild(styles);

      // Add rendered content
      const content = doc.domFragment();
      if (content) el.appendChild(content);

      rendering = false;
    }).catch(err => {
      rendering = false;
      renderError = err.message || 'Failed to render LaTeX';
      onerror?.(renderError);
    });
  });
</script>

<div class="latex-doc-wrapper">
  <div class="latex-doc-container" bind:this={containerEl}>
    {#if rendering}
      <div class="flex items-center justify-center h-32 text-[var(--text-muted)] text-sm">Rendering document...</div>
    {/if}
  </div>
  {#if renderError}
    <div class="error-banner">
      <span>Render error: {renderError}</span>
    </div>
  {/if}
</div>

<style>
  .latex-doc-wrapper {
    width: 100%;
    height: 100%;
    overflow: auto;
    position: relative;
  }

  .latex-doc-container {
    padding: 2rem;
    background: white;
    color: black;
    min-height: 100%;
    font-family: 'Computer Modern Serif', 'Latin Modern Roman', 'Times New Roman', serif;
  }

  /* Override LaTeX.js generated styles for dark mode */
  @media (prefers-color-scheme: dark) {
    .latex-doc-container {
      background: var(--bg-primary);
      color: var(--text-primary);
    }
    .latex-doc-container :global(p),
    .latex-doc-container :global(h1),
    .latex-doc-container :global(h2),
    .latex-doc-container :global(h3),
    .latex-doc-container :global(h4),
    .latex-doc-container :global(li),
    .latex-doc-container :global(td),
    .latex-doc-container :global(th),
    .latex-doc-container :global(span),
    .latex-doc-container :global(div),
    .latex-doc-container :global(.titlepage),
    .latex-doc-container :global(.abstract) {
      color: inherit;
    }
    .latex-doc-container :global(table) {
      border-color: var(--border);
    }
    .latex-doc-container :global(hr) {
      border-color: var(--border);
    }
  }

  .error-banner {
    position: sticky;
    bottom: 0;
    padding: 0.5rem 1rem;
    background: #dc2626;
    color: white;
    font-size: 12px;
    font-family: var(--font-mono);
  }
</style>
