<script>
  /** @type {{ source: string, onerror?: (msg: string) => void }} */
  let { source, onerror } = $props();

  import { parse, HtmlGenerator } from 'latex.js';

  let containerEl = $state(null);
  let rendering = $state(false);
  let renderError = $state(null);

  $effect(() => {
    const src = source;
    const el = containerEl;
    if (!src || !el) return;

    rendering = true;
    renderError = null;

    try {
      // Clear previous render
      el.replaceChildren();

      // latex.js only supports a subset of LaTeX. Strip unsupported preamble
      // commands that cause parse failures before \begin{document}.
      let cleaned = src;
      // Remove \usepackage lines (latex.js can't load packages via require())
      cleaned = cleaned.replace(/^\\usepackage(?:\[.*?\])?\{.*?\}.*$/gm, '');
      // Remove unsupported preamble commands that crash the parser
      const unsupported = [
        /^\\usetikzlibrary\{.*?\}.*$/gm,
        /^\\geometry\{.*?\}.*$/gm,
        /^\\definecolor\{.*?\}\{.*?\}\{.*?\}.*$/gm,
        /^\\pagecolor\{.*?\}.*$/gm,
        /^\\backgroundsetup\{[\s\S]*?\}$/gm,
        /^\\setlength\{.*?\}\{.*?\}.*$/gm,
        /^\\pagestyle\{.*?\}.*$/gm,
        /^\\fancyhf.*$/gm,
        /^\\renewcommand\{.*?\}.*$/gm,
        /^\\newcommand\{.*?\}.*$/gm,
      ];
      for (const re of unsupported) {
        cleaned = cleaned.replace(re, '');
      }
      // Replace unsupported inline commands with their content
      cleaned = cleaned.replace(/\\textquotesingle\b\s*/g, "'");
      cleaned = cleaned.replace(/\\textquotedblleft\b\s*/g, '\u201C');
      cleaned = cleaned.replace(/\\textquotedblright\b\s*/g, '\u201D');
      cleaned = cleaned.replace(/\\scalebox\{[^}]*\}\{/g, '{');
      cleaned = cleaned.replace(/\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont\s*/g, '');
      cleaned = cleaned.replace(/\\pagebreak\b/g, '');
      cleaned = cleaned.replace(/\\vspace\*?\{[^}]*\}/g, '');

      const generator = new HtmlGenerator({ hyphenate: false });
      const doc = parse(cleaned, { generator });

      // Add LaTeX.js styles
      const styles = doc.stylesAndScripts();
      if (styles) el.appendChild(styles);

      // Add rendered content
      const content = doc.domFragment();
      if (content) el.appendChild(content);

      rendering = false;
    } catch (err) {
      rendering = false;
      renderError = err.message || 'Failed to render LaTeX';
      onerror?.(renderError);
    }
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
